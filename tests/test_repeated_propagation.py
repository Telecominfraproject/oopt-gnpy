# -*- coding: utf-8 -*-

# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Telecom Infra Project and GNPy contributors
# see AUTHORS.rst for a list of contributors

from pathlib import Path
from unittest.mock import Mock

import pytest

from gnpy.core.elements import Edfa, Multiband_amplifier
from gnpy.core.info import create_input_spectral_information
from gnpy.core.network import design_network
from gnpy.core.utils import dbm2watt
from gnpy.tools.cli_utils import (capture_propagation, generate_final_json, prepare_detailed_path,
                                   save_json_path_and_trans)
from gnpy.tools.default_edfa_config import DEFAULT_EXTRA_CONFIG
from gnpy.tools.json_io import _equipment_from_json, load_equipment, load_json, load_network, network_from_json, save_gnpy_json
from gnpy.tools.worker_utils import designed_network, planning, transmission_simulation


def two_span_network():
    """Build the topology and equipment from the issue #575 reproducer."""
    eqpt_path = Path(__file__).resolve().parents[1] / 'gnpy' / 'example-data'
    data = load_json(eqpt_path / 'eqpt_config.json')
    data['Transceiver'].append({
        'type_variety': 'TestTrx',
        'frequency': {'min': 191.35e12, 'max': 196.1e12},
        'mode': [
            {'format': 'A', 'baud_rate': 66e9, 'OSNR': 40, 'bit_rate': 400e9, 'roll_off': 0.15,
             'tx_osnr': 40, 'min_spacing': 75e9, 'equalization_offset_db': 7, 'cost': 1},
            {'format': 'B', 'baud_rate': 32e9, 'OSNR': 12, 'bit_rate': 100e9, 'roll_off': 0.15,
             'tx_osnr': 40, 'min_spacing': 37.5e9, 'equalization_offset_db': 0, 'cost': 1},
        ],
    })
    equipment = _equipment_from_json(data, DEFAULT_EXTRA_CONFIG)

    def node(uid, kind, **settings):
        return {'uid': uid, 'type': kind, **settings}

    nodes = []
    for end in ('A', 'B'):
        nodes.extend([node(f'trx {end}', 'Transceiver'), node(f'roadm {end}', 'Roadm')])
    connections = []
    for source, target in [('A', 'B'), ('B', 'A')]:
        fibers = [f'fiber {source}{target} {i}' for i in (1, 2)]
        for fiber in fibers:
            nodes.append(node(fiber, 'Fiber', type_variety='SSMF', params={
                'length': 80, 'length_units': 'km', 'loss_coef': 0.2, 'con_in': 0.5, 'con_out': 0.5,
            }))
        chain = [f'trx {source}', f'roadm {source}', *fibers, f'roadm {target}', f'trx {target}']
        connections.extend({'from_node': a, 'to_node': b} for a, b in zip(chain, chain[1:]))
    return equipment, network_from_json({'elements': nodes, 'connections': connections}, equipment)


def service(name, mode, *, bidir=False, power=None):
    return {'request-id': name, 'source': 'trx A', 'destination': 'trx B', 'src-tp-id': 'trx A',
            'dst-tp-id': 'trx B', 'bidirectional': bidir, 'path-constraints': {'te-bandwidth': {
                'technology': 'flexi-grid', 'trx_type': 'TestTrx', 'trx_mode': mode,
                'effective-freq-slot': [{'N': None, 'M': None}], 'spacing': 75e9,
                'max-nb-of-channel': None, 'output-power': power, 'path_bandwidth': 100e9,
            }}}


def test_mode_after_saturation_matches_forced_mode(monkeypatch):
    equipment, network = two_span_network()
    designed_network(equipment, network)
    saturated = []
    interpolate = Edfa.interpol_params

    def track_saturation(amp, spectrum):
        interpolate(amp, spectrum)
        if amp.applied_gain < amp.effective_gain:
            saturated.append(amp.uid)

    monkeypatch.setattr(Edfa, 'interpol_params', track_saturation)
    _, automatic, _, requests, _, _ = planning(network, equipment, {'path-request': [service('auto', None)]})
    assert requests[0].tsp_mode == 'B'
    assert saturated
    _, forced, _, _, _, _ = planning(network, equipment, {'path-request': [service('fixed', 'B')]})
    for left, right in zip(automatic[0], forced[0]):
        if isinstance(left, Edfa):
            assert left.applied_gain == pytest.approx(right.applied_gain)
            assert left.pout_db == pytest.approx(right.pout_db)
    assert automatic[0][-1].snr_01nm == pytest.approx(forced[0][-1].snr_01nm)
    assert automatic[0][-1].osnr_ase_01nm == pytest.approx(forced[0][-1].osnr_ase_01nm)


def test_gain_mode_redesign_uses_target_after_saturation():
    def setup():
        equipment, network = two_span_network()
        equipment['Span']['default'].power_mode = False
        _, _, reference = designed_network(equipment, network)
        return equipment, network, reference

    equipment, network, reference = setup()
    control_equipment, control_network, control_reference = setup()
    amp = next(node for node in network if isinstance(node, Edfa))
    spectrum = create_input_spectral_information(
        f_min=191.35e12, f_max=196.1e12, roll_off=0.15, baud_rate=32e9,
        spacing=50e9, tx_osnr=40, tx_power=dbm2watt(5))
    amp(spectrum)
    assert amp.applied_gain < amp.effective_gain

    design_network(reference, network, equipment, verbose=False)
    design_network(control_reference, control_network, control_equipment, verbose=False)

    def settings(network):
        return {amp.uid: (amp.effective_gain, amp.params.type_variety, amp.out_voa)
                for amp in network if isinstance(amp, Edfa)}

    assert settings(network) == settings(control_network)


def test_multiband_redesign_and_idle_band_after_saturation():
    data = Path(__file__).parent / 'data'

    def setup():
        equipment = load_equipment(data / 'eqpt_config_multiband.json', DEFAULT_EXTRA_CONFIG)
        equipment['Span']['default'].power_mode = False
        network = load_network(data / 'testTopology_C+L.json', equipment)
        _, _, reference = designed_network(equipment, network, no_insert_edfas=True)
        return equipment, network, reference

    equipment, network, reference = setup()
    control_equipment, control_network, control_reference = setup()
    multiband = next(node for node in network if isinstance(node, Multiband_amplifier)
                     and len(node.amplifiers) > 1)
    first, second = list(multiband.amplifiers.values())[:2]

    def propagate_band(amp, power_dbm):
        band = amp.params.bands[0]
        start = (band['f_min'] + band['f_max']) / 2
        si = create_input_spectral_information(f_min=start, f_max=start + 100e9, roll_off=0.15,
                                               baud_rate=32e9, spacing=50e9, tx_osnr=40,
                                               tx_power=dbm2watt(power_dbm))
        multiband(si)

    propagate_band(first, 22)
    assert first.applied_gain < first.effective_gain
    propagate_band(second, -20)
    assert first.applied_gain is None and first.pout_db is None
    assert second.applied_gain == pytest.approx(second.effective_gain)

    design_network(reference, network, equipment, verbose=False)
    design_network(control_reference, control_network, control_equipment, verbose=False)

    def settings(network):
        return {(node.uid, band): (amp.effective_gain, amp.params.type_variety, amp.out_voa)
                for node in network if isinstance(node, Multiband_amplifier)
                for band, amp in node.amplifiers.items()}

    assert settings(network) == settings(control_network)


@pytest.mark.parametrize('redesign', [False, True])
def test_service_results_survive_reuse_and_redesign(redesign):
    data = {'path-request': [service('auto', None, bidir=True), service('fixed', 'B', power=0.0007)]}

    def run(capture=None):
        equipment, network = two_span_network()
        designed_network(equipment, network)
        return planning(network, equipment, data, redesign=redesign, capture=capture)

    _, legacy, _, legacy_requests, _, legacy_results = run()
    seen = []

    def capture(path, req):
        seen.append(tuple(path))
        return capture_propagation(path, req, detailed=True)

    _, paths, _, requests, _, results = run(capture)
    assert len(seen) == 3
    assert all(first is second for first, second in zip(seen[0], seen[2]))
    assert legacy[0][-1] is not legacy[1][-1]
    assert [r.json for r in results] == [r.json for r in legacy_results]
    assert prepare_detailed_path(paths, requests) == prepare_detailed_path(legacy, legacy_requests)


def test_power_sweep_results_survive_redesign(tmp_path):
    def run(capture=None):
        equipment, network = two_span_network()
        equipment['SI']['default'].power_range_db = [-2, 2, 2]
        _, req, reference = designed_network(equipment, network, 'trx A', 'trx B')
        _, paths, powers, _ = transmission_simulation(equipment, network, req, reference, capture=capture)
        return equipment, req, paths, powers

    _, legacy_req, legacy, powers = run()
    seen = []

    def capture(path, req, index, count):
        seen.append(tuple(path))
        return capture_propagation(path, req, detailed=True, transmission=True, console_elements=path)

    equipment, req, captured, captured_powers = run(capture)
    assert captured_powers == powers == [-2, 0, 2]
    assert len(seen) == 3
    assert all(all(a is b for a, b in zip(seen[0], path)) for path in seen[1:])
    assert len({id(path[-1]) for path in legacy}) == 3
    for original, compact in zip(legacy, captured):
        assert tuple(map(str, original)) == compact.console
        assert generate_final_json([req], [compact]) == generate_final_json([legacy_req], [original])
        assert prepare_detailed_path([compact], [req]) == prepare_detailed_path([original], [legacy_req])
    output = tmp_path / 'sweep.json'
    save_json_path_and_trans(output, captured, [req], equipment, 'Trans', None, None)
    expected = tmp_path / 'expected.json'
    save_gnpy_json(generate_final_json([req], legacy), expected)
    assert load_json(output) == load_json(expected)
    assert output.with_suffix('.xlsx').is_file()


def test_power_mode_redesign_uses_current_target():
    equipment, network = two_span_network()
    _, _, reference = designed_network(equipment, network)
    record = []

    def capture(path, req):
        record.append(tuple((amp.effective_gain, amp.applied_gain, amp.pin_db, amp.params.p_max)
                            for amp in path if isinstance(amp, Edfa)))
        return capture_propagation(path, req, detailed=True)

    for name, power in [('low first', 0.0007), ('high', 0.003), ('low again', 0.0007)]:
        reference.power = power
        design_network(reference, network, equipment, verbose=False)
        planning(network, equipment, {'path-request': [service(name, 'B', power=power)]}, capture=capture)

    assert record[0] == record[2]
    assert record[1] != record[0]
    for propagation in record:
        for target, applied, pin, maximum in propagation:
            assert applied == pytest.approx(min(target, maximum - pin))


def test_sweep_reuses_preparation_but_recomputes_design(monkeypatch):
    from gnpy.core import network as network_module
    from gnpy.tools import worker_utils

    prepare = Mock(wraps=network_module._design_spectra)
    raman_calls = []
    raman = network_module.RamanSolver.calculate_stimulated_raman_scattering

    def track_raman(spectrum, fiber):
        raman_calls.append(fiber.uid)
        return raman(spectrum, fiber)

    def simulate():
        equipment, network = two_span_network()
        equipment['SI']['default'].power_range_db = [-2, 2, 2]
        _, req, reference = designed_network(equipment, network, 'trx A', 'trx B')
        prepare.reset_mock()
        raman_calls.clear()
        _, paths, powers, _ = transmission_simulation(equipment, network, req, reference)
        return paths, powers

    monkeypatch.setattr(network_module, '_design_spectra', prepare)
    monkeypatch.setattr(network_module.RamanSolver, 'calculate_stimulated_raman_scattering',
                        staticmethod(track_raman))
    prepared, powers = simulate()
    assert prepare.call_count == 1
    prepared_raman_calls = raman_calls.copy()

    with monkeypatch.context() as context:
        context.setattr(worker_utils, 'DesignPreparation', lambda network: None)
        baseline, baseline_powers = simulate()
    assert prepare.call_count > 1
    assert raman_calls == prepared_raman_calls
    assert powers == baseline_powers
    for actual, expected in zip(prepared, baseline):
        assert actual[-1].snr_01nm == pytest.approx(expected[-1].snr_01nm)
        for amp, control in zip(actual, expected):
            if isinstance(amp, Edfa):
                assert amp.to_json == control.to_json
                assert amp.applied_gain == pytest.approx(control.applied_gain)


@pytest.mark.usefixtures('set_sim_params')
def test_preparation_preserves_raman_for_multiple_bands(monkeypatch):
    from gnpy.core import network as network_module
    from gnpy.core.elements import Fiber
    from gnpy.core.parameters import SimParams

    SimParams.set_params({'raman_params': {'flag': True, 'solver_spatial_resolution': 10e3,
                                          'result_spatial_resolution': 10e3}})
    equipment, network = two_span_network()
    last = next(node for node in network if isinstance(node, Fiber))
    preparation = network_module.DesignPreparation(network)
    bands = {'C': {'f_min': 193e12, 'f_max': 193.1e12}, 'L': {'f_min': 189e12, 'f_max': 189.1e12}}
    powers_a = {'C': 1e-3, 'L': 0.8e-3}
    powers_b = {'C': 1.8e-3, 'L': 1.2e-3}
    changed_bands = {**bands, 'L': {'f_min': 189e12, 'f_max': 189.2e12}}
    cases = [(bands, powers_a), (bands, powers_b), (changed_bands, powers_b), (bands, powers_a)]
    expected = [network_module.estimate_srs_power_deviation(network, last, equipment, grid, powers)
                for grid, powers in cases]
    prepare = Mock(wraps=network_module._design_spectra)
    monkeypatch.setattr(network_module, '_design_spectra', prepare)
    for (grid, powers), result in zip(cases, expected):
        actual = network_module.estimate_srs_power_deviation(network, last, equipment, grid, powers,
                                                            preparation=preparation)
        for actual_band, expected_band in zip(actual, result):
            assert actual_band == pytest.approx(expected_band)
    assert prepare.call_count == 2


def _run_sweep(start):
    equipment, network = two_span_network()
    equipment['SI']['default'].power_range_db = [start, start + 2, 1]
    _, req, reference = designed_network(equipment, network, 'trx A', 'trx B')
    _, paths, _, _ = transmission_simulation(equipment, network, req, reference)
    return [path[-1].snr_01nm.tolist() for path in paths]


def test_sweep_results_independent_of_previous_simulations():
    first = _run_sweep(-2)
    assert _run_sweep(0) != first
    assert _run_sweep(-2) == first
