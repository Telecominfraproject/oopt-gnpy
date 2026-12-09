# -*- coding: utf-8 -*-

# SPDX-License-Identifier: BSD-3-Clause
# gnpy.topology.request: path computation functionality
# Copyright (C) 2025 Telecom Infra Project and GNPy contributors
# see AUTHORS.rst for a list of contributors

"""
gnpy.topology.request
=====================

This module contains path request functionality.

This functionality allows the user to provide a JSON request
file in accordance with a Yang model for requesting path
computations and returns path results in terms of path
and feasibility

See: draft-ietf-teas-yang-path-computation-01.txt
"""

from collections import OrderedDict
from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Union, Dict
from logging import getLogger
from copy import deepcopy
from csv import DictWriter
from math import ceil, isinf
from networkx import (dijkstra_path, NetworkXNoPath,
                      all_simple_paths, shortest_simple_paths)
from networkx.utils import pairwise
from numpy import mean, argmin, full, asarray, isclose

from gnpy.core import elements
from gnpy.core.utils import lin2db, unique_ordered, find_common_range, watt2dbm, per_label_list, \
    array_contains_negative_value, dbm2watt
from gnpy.core.info import create_input_spectral_information, demuxed_spectral_information, \
    muxed_spectral_information, carriers_to_spectral_information, SpectralInformation
from gnpy.core import network as network_module
from gnpy.core.exceptions import ServiceError, DisjunctionError
from gnpy.topology.topology_parameters import RequestParams, DisjunctionParams
from gnpy.core.parameters import TransceiverRole

LOGGER = getLogger(__name__)


# string definitions for the import/export of values from json and printings
PDL_PENALTY_STRING = 'PDL_penalty'
PMD_PENALTY_STRING = 'PMD_penalty'
CD_PENALTY_STRING = 'CD_penalty'
RX_PENALTY_STRING = 'rx_power_penalty'
LOWER_SNR_STRING = 'lowest_SNR-0.1nm'
UPPER_SNR_STRING = 'biggest_SNR-0.1nm'
SNR_BW_STRING = 'SNR-bandwidth'
SNR_01NM_STRING = 'SNR-0.1nm'
OSNR_BW_STRING = 'OSNR-bandwidth'
OSNR_01NM_STRING = 'OSNR-0.1nm'
REF_POWER_STRING = 'reference_power'
PATH_BW_STRING = 'path_bandwidth'

# string definitions for the import/export of values from json and printings
PDL_PENALTY_STRING = 'PDL_penalty'
PMD_PENALTY_STRING = 'PMD_penalty'
CD_PENALTY_STRING = 'CD_penalty'
LOWER_SNR_STRING = 'lowest_SNR-0.1nm'
SNR_BW_STRING = 'SNR-bandwidth'
SNR_01NM_STRING = 'SNR-0.1nm'
OSNR_BW_STRING = 'OSNR-bandwidth'
OSNR_01NM_STRING = 'OSNR-0.1nm'
REF_POWER_STRING = 'reference_power'
PATH_BW_STRING = 'path_bandwidth'


class PathRequest:
    """the class that contains all attributes related to a request"""
    def __init__(self, **params):
        params = RequestParams(**params)
        self.request_id = params.request_id
        self.source = params.source
        self.destination = params.destination
        self.bidir = params.bidir
        self.tsp = params.trx_type
        self.tsp_mode = params.trx_mode
        self.baud_rate = params.baud_rate
        self.nodes_list = params.nodes_list
        self.loose_list = params.loose_list
        self.spacing = params.spacing
        self.power = params.power
        self.nb_channel = params.nb_channel
        self.f_min = params.f_min
        self.f_max = params.f_max
        self.format = params.format
        self.required_osnr_db_01nm = params.OSNR
        self.penalties = params.penalties
        self.detailed_rx = params.detailed_rx
        self.bit_rate = params.bit_rate
        self.roll_off = params.roll_off
        self.tx_osnr = params.tx_osnr
        self.tx_power = params.tx_power
        self.min_spacing = params.min_spacing
        self.cost = params.cost
        self.path_bandwidth = params.path_bandwidth
        if params.effective_freq_slot is not None:
            self.N = [s['N'] for s in params.effective_freq_slot]
            self.M = [s['M'] for s in params.effective_freq_slot]
        self.blocking_reason = params.blocking_reason
        self.initial_spectrum = None
        self.offset_db = params.equalization_offset_db
        self.tx_channel_power_min_dbm = params.tx_channel_power_min_dbm
        self.tx_channel_power_max_dbm = params.tx_channel_power_max_dbm
        self.rx_channel_power_min_dbm = params.rx_channel_power_min_dbm
        self.rx_channel_power_max_dbm = params.rx_channel_power_max_dbm

    def __str__(self):
        return '\n\t'.join([f'{type(self).__name__} {self.request_id}',
                            f'source:       {self.source}',
                            f'destination:  {self.destination}'])

    def __repr__(self):
        temp3 = round(watt2dbm(self.tx_power), 2) if self.tx_power is not None else None
        if self.baud_rate is not None and self.bit_rate is not None:
            temp = self.baud_rate * 1e-9
            temp2 = self.bit_rate * 1e-9
        else:
            temp = self.baud_rate
            temp2 = self.bit_rate

        return '\n\t'.join([f'{type(self).__name__} {self.request_id}',
                            f'source: \t{self.source}',
                            f'destination:\t{self.destination}',
                            f'trx type:\t{self.tsp}',
                            f'trx mode:\t{self.tsp_mode}',
                            f'baud_rate:\t{temp} Gbaud',
                            f'bit_rate:\t{temp2} Gb/s',
                            f'spacing:\t{self.spacing * 1e-9} GHz',
                            f'power:  \t{round(lin2db(self.power) + 30, 2)} dBm',
                            f'tx_power_dbm:  \t{temp3} dBm',
                            f'nb channels: \t{self.nb_channel}',
                            f'path_bandwidth: \t{round(self.path_bandwidth * 1e-9, 2)} Gbit/s',
                            f'nodes-list:\t{self.nodes_list}',
                            f'loose-list:\t{self.loose_list}'
                            '\n'])


class Disjunction:
    """the class that contains all attributes related to disjunction constraints"""

    def __init__(self, **params):
        params = DisjunctionParams(**params)
        self.disjunction_id = params.disjunction_id
        self.relaxable = params.relaxable
        self.link_diverse = params.link_diverse
        self.node_diverse = params.node_diverse
        self.disjunctions_req = params.disjunctions_req

    def __str__(self):
        return '\n\t'.join([f'relaxable:     {self.relaxable}',
                            f'link-diverse:  {self.link_diverse}',
                            f'node-diverse:  {self.node_diverse}',
                            f'request-id-numbers: {self.disjunctions_req}'])

    def __repr__(self):
        return '\n\t'.join([f'{type(self).__name__} {self.disjunction_id}',
                            f'relaxable:    {self.relaxable}',
                            f'link-diverse: {self.link_diverse}',
                            f'node-diverse: {self.node_diverse}',
                            f'request-id-numbers: {self.disjunctions_req}'
                            '\n'])


BLOCKING_NOPATH = ['NO_PATH', 'NO_PATH_WITH_CONSTRAINT',
                   'NO_FEASIBLE_BAUDRATE_WITH_SPACING',
                   'NO_COMPUTED_SNR']
BLOCKING_NOMODE = ['NO_FEASIBLE_MODE', 'MODE_NOT_FEASIBLE']
BLOCKING_NOSPECTRUM = ['NO_SPECTRUM', 'NOT_ENOUGH_RESERVED_SPECTRUM']


@dataclass(frozen=True)
class PropagationResult:
    """Reporting values captured before the topology nodes are reused."""

    hops: tuple
    receiver: SimpleNamespace | None
    details: tuple = ()
    console: tuple = ()
    transmission_hops: tuple = ()
    transmission_metrics: tuple = ()


def propagation_receiver(path):
    """Return the receiver values from a captured result or a legacy path."""
    return path.receiver if isinstance(path, PropagationResult) else path[-1]


class ResultElement:
    def __init__(self, path_request, computed_path, reversed_computed_path=None):
        self.path_id = path_request.request_id
        self.path_request = path_request
        self.computed_path = computed_path
        # starting implementing reversed properties in case of bidir demand
        if reversed_computed_path is not None:
            self.reversed_computed_path = reversed_computed_path

    uid = property(lambda self: repr(self))

    @property
    def detailed_path_json(self):
        """a function that builds path object for normal and blocking cases"""
        index = 0
        pro_list = []
        path = self.computed_path
        hops = path.hops if isinstance(path, PropagationResult) else (
            (element.uid, isinstance(element, elements.Transceiver)) for element in path)
        for uid, is_transceiver in hops:
            temp = {
                'path-route-object': {
                    'index': index,
                    'num-unnum-hop': {
                        'node-id': uid,
                        'link-tp-id': uid
                    }
                }
            }
            pro_list.append(temp)
            index += 1
            if self.path_request.blocking_reason is None:
                # M and N values should not be None at this point
                if self.path_request.M is None or self.path_request.N is None:
                    raise ServiceError('request {self.path_id} should have positive non null n and m values.')

                temp = {
                    'path-route-object': {
                        'index': index,
                        "label-hop": [{
                            "N": n,
                            "M": m
                        } for n, m in zip(self.path_request.N, self.path_request.M)],
                    }
                }
                pro_list.append(temp)
                index += 1
            else:
                # if the path is blocked, no label object is created, but
                # the json response includes a detailed path for user information.
                # M and N values should be None at this point
                if self.path_request.M is not None or self.path_request.N is not None:
                    raise ServiceError('request {self.path_id} should not have label M and N values at this point.')

            if is_transceiver:
                temp = {
                    'path-route-object': {
                        'index': index,
                        'transponder': {
                            'transponder-type': self.path_request.tsp,
                            'transponder-mode': self.path_request.tsp_mode
                        }
                    }
                }
                pro_list.append(temp)
                index += 1
        return pro_list

    @property
    def path_properties(self):
        """a function that returns the path properties (metrics, crossed elements) into a dict"""
        def path_metric(pth, req):
            """creates the metrics dictionary"""
            receiver = propagation_receiver(pth)
            return [
                {
                    'metric-type': SNR_BW_STRING,
                    'accumulative-value': round(mean(receiver.snr), 2)
                },
                {
                    'metric-type': SNR_01NM_STRING,
                    'accumulative-value': round(mean(receiver.snr_01nm), 2)
                },
                {
                    'metric-type': OSNR_BW_STRING,
                    'accumulative-value': round(mean(receiver.osnr_ase), 2)
                },
                {
                    'metric-type': OSNR_01NM_STRING,
                    'accumulative-value': round(mean(receiver.osnr_ase_01nm), 2)
                },
                {
                    'metric-type': LOWER_SNR_STRING,
                    'accumulative-value': round(min(receiver.snr_01nm), 2)
                },
                {
                    'metric-type': UPPER_SNR_STRING,
                    'accumulative-value': round(max(receiver.snr_01nm), 2)
                },
                {
                    'metric-type': PDL_PENALTY_STRING,
                    'accumulative-value': get_penalty_from_receiver(receiver, 'pdl')
                },
                {
                    'metric-type': CD_PENALTY_STRING,
                    'accumulative-value': get_penalty_from_receiver(receiver, 'chromatic_dispersion')
                },
                {
                    'metric-type': PMD_PENALTY_STRING,
                    'accumulative-value': get_penalty_from_receiver(receiver, 'pmd')
                },
                {
                    'metric-type': REF_POWER_STRING,
                    'accumulative-value': req.power
                },
                {
                    'metric-type': PATH_BW_STRING,
                    'accumulative-value': req.path_bandwidth
                }]
        if self.path_request.bidir:
            path_properties = {
                'path-metric': path_metric(self.computed_path, self.path_request),
                'z-a-path-metric': path_metric(self.reversed_computed_path, self.path_request),
                'path-route-objects': self.detailed_path_json
            }
        else:
            path_properties = {
                'path-metric': path_metric(self.computed_path, self.path_request),
                'path-route-objects': self.detailed_path_json
            }
        return path_properties

    @property
    def pathresult(self):
        """create the result dictionnary (response for a request)"""
        if self.path_request.blocking_reason is not None:
            if self.path_request.blocking_reason in BLOCKING_NOPATH:
                response = {
                    'response-id': self.path_id,
                    'no-path': {
                        'no-path': self.path_request.blocking_reason
                    }
                }
                return response
            response = {
                'response-id': self.path_id,
                'no-path': {
                    'no-path': self.path_request.blocking_reason,
                    'path-properties': self.path_properties
                }
            }
            return response

        response = {
            'response-id': self.path_id,
            'path-properties': self.path_properties
        }
        return response

    @property
    def json(self):
        return self.pathresult


def compute_constrained_path(network, req):
    # nodes_list contains at least the destination
    if req.nodes_list[-1] != req.destination:
        # only arrive here if there is a bug in the program because route lists have
        # been corrected and harmonized before
        msg = (f'Request {req.request_id} malformed list of nodes: last node should '
               'be destination trx')
        raise ValueError()

    trx = [n for n in network if isinstance(n, elements.Transceiver)]
    source = next(el for el in trx if el.uid == req.source)
    destination = next(el for el in trx if el.uid == req.destination)

    nodes_list = []
    for node in req.nodes_list[:-1]:
        nodes_list.append(next(el for el in network if el.uid == node))
    total_path = explicit_path(nodes_list, source, destination, network)
    if total_path is not None:
        return total_path
    try:
        path_generator = shortest_simple_paths(network, source, destination, weight='weight')
        total_path = next(path for path in path_generator if ispart(nodes_list, path))
    except NetworkXNoPath:
        msg = (f'Request {req.request_id} could not find a path from'
               f' {source.uid} to node: {destination.uid} in network topology')
        LOGGER.critical(msg)
        req.blocking_reason = 'NO_PATH'
        total_path = []
    except StopIteration:
        # TODO: better account for individual loose and strict node
        # to ease: suppose that one strict makes the whole liste strict (except for the
        # last node which is the transceiver)
        # if all nodes i n node_list are LOOSE constraint, skip the constraints and find
        # a path w/o constraints, else there is no possible path
        LOGGER.warning(f'Request {req.request_id} could not find a path crossing '
                       f'{[el.uid for el in nodes_list[:-1]]} in network topology')

        if 'STRICT' not in req.loose_list[:-1]:
            msg = (f'Request {req.request_id} could not find a path with user_'
                   f'include node constraints. Constraint ignored')
            LOGGER.warning(msg)
            total_path = dijkstra_path(network, source, destination, weight='weight')
        else:
            # one STRICT makes the whole list STRICT
            msg = (f'Request {req.request_id} could not find a path with user '
                   f'include node constraints.\nNo path computed')
            LOGGER.critical(msg)
            req.blocking_reason = 'NO_PATH_WITH_CONSTRAINT'
            total_path = []
    return total_path


def filter_si(path: list, equipment: Dict, si: SpectralInformation, *, reuse_input=False) -> SpectralInformation:
    """Filter spectral information based on the amplifiers common range"""
    # First retrieve f_min, f_max spectrum according to amplifiers' spectrum on the path
    common_range = find_elements_common_range(path, equipment)
    # filter out frequencies that should not be created
    filtered_si = []
    for band in common_range:
        temp = demuxed_spectral_information(si, band, reuse_input=reuse_input and len(common_range) == 1)
        if temp:
            filtered_si.append(temp)
    if not filtered_si:
        raise ValueError('Defined propagation band does not match amplifiers band.')
    return muxed_spectral_information(filtered_si)


def propagate(path, req, equipment):
    """propagates signals in each element according to initial spectrum set by user
    Spectrum is specified in request through f_min, f_max and spacing, or initial_spectrum
    and amps frequency band on the path is used to filter out frequencies"""
    # generates spectrum based on request
    if req.initial_spectrum is not None:
        si = carriers_to_spectral_information(initial_spectrum=req.initial_spectrum, power=req.power)
    else:
        si = create_input_spectral_information(
            f_min=req.f_min, f_max=req.f_max, roll_off=req.roll_off, baud_rate=req.baud_rate,
            spacing=req.spacing, tx_osnr=req.tx_osnr, tx_power=req.tx_power,
            required_osnr_db_01nm=req.required_osnr_db_01nm, penalties=req.penalties,
            rx_channel_power_min_dbm=req.rx_channel_power_min_dbm,
            rx_channel_power_max_dbm=req.rx_channel_power_max_dbm,
            detailed_rx=req.detailed_rx, delta_pdb=req.offset_db)
    # filter out frequencies that should not be created
    si = filter_si(path, equipment, si, reuse_input=True)
    roadm_osnr = []
    si = path[0](si, role=TransceiverRole.EMITTER)
    for previous, element, next_element in zip(path[:-2], path[1:-1], path[2:]):
        if isinstance(element, elements.Roadm):
            si = element(si, degree=next_element.uid, from_degree=previous.uid)
            roadm_osnr.append(element.get_impairment('roadm-osnr', si.frequency,
                                                     from_degree=previous.uid, degree=next_element.uid))
        elif isinstance(element, elements.Edfa):
            si = element(si, reuse_input=True)
        else:
            si = element(si)
    si = path[-1](si, role=TransceiverRole.RECEIVER)
    path[0].update_snr(si.tx_osnr)
    roadm_osnr.append(si.tx_osnr)
    path[-1].update_snr(*roadm_osnr)
    # adding the noise contribution of the receiver
    path[-1].update_rx_snr(si)
    # now the mode is determined we can compute feasibility
    path[-1].calc_feasibility(si)
    return si


def propagate_and_optimize_mode(path, req, equipment):
    # if mode is unknown : loops on the modes starting from the highest baudrate fiting in the
    # step 1: create an ordered list of modes based on baudrate and power offset
    # order higher baudrate with higher power offset first
    baudrate_offset_to_explore = list(set([(this_mode['baud_rate'], this_mode['equalization_offset_db'],
                                            this_mode.get('tx_channel_power_max_dbm'))
                                           for this_mode in equipment['Transceiver'][req.tsp].mode
                                           if float(this_mode['min_spacing']) <= req.spacing]))
    # TODO be carefull on limits cases if spacing very close to req spacing eg 50.001 50.000
    baudrate_offset_to_explore = sorted(baudrate_offset_to_explore, reverse=True)
    if baudrate_offset_to_explore:
        # at least 1 baudrate can be tested wrt spacing
        for (this_br, this_offset, this_tx_power_dbm) in baudrate_offset_to_explore:
            modes_to_explore = [this_mode for this_mode in equipment['Transceiver'][req.tsp].mode
                                if this_mode['baud_rate'] == this_br
                                and this_mode['equalization_offset_db'] == this_offset
                                and this_mode['tx_channel_power_max_dbm'] == this_tx_power_dbm
                                and float(this_mode['min_spacing']) <= req.spacing]
            modes_to_explore = sorted(modes_to_explore,
                                      key=lambda x: (x['bit_rate'], x['equalization_offset_db']), reverse=True)
            # step2: computes propagation for each baudrate: stop and select the first that passes
            # TODO: the case of roll off is not included: for now use SI one
            # TODO: if the loop in mode optimization does not have a feasible path, then bugs
            if req.initial_spectrum is not None:
                # this case is not yet handled: spectrum can not be defined for the path-request-run function
                # and this function is only called in this case. so coming here should not be considered yet.
                msg = f'Request: {req.request_id} contains a unexpected initial_spectrum.'
                raise ServiceError(msg)
            # penalties are added after propagation because they impact only the transceiver (receiver part)
            tx_power = dbm2watt(this_tx_power_dbm) if this_tx_power_dbm else req.power
            spc_info = create_input_spectral_information(f_min=req.f_min, f_max=req.f_max,
                                                         roll_off=equipment['SI']['default'].roll_off,
                                                         baud_rate=this_br, spacing=req.spacing,
                                                         delta_pdb=this_offset, tx_osnr=req.tx_osnr,
                                                         tx_power=tx_power)
            spc_info = filter_si(path, equipment, spc_info, reuse_input=True)
            roadm_osnr = []
            # mode is not yet fully determined, we propagate once for all modes having the same baudrate and offset

            spc_info = path[0](spc_info, role=TransceiverRole.EMITTER)

            for previous, element, next_element in zip(path[:-2], path[1:-1], path[2:]):
                if isinstance(element, elements.Roadm):
                    spc_info = element(spc_info, degree=next_element.uid, from_degree=previous.uid)
                    roadm_osnr.append(element.get_impairment('roadm-osnr', spc_info.frequency,
                                                             from_degree=previous.uid, degree=next_element.uid))
                elif isinstance(element, elements.Edfa):
                    spc_info = element(spc_info, reuse_input=True)
                else:
                    spc_info = element(spc_info)

            spc_info = path[-1](spc_info, role=TransceiverRole.RECEIVER)

            for this_mode in modes_to_explore:
                # now we have propagated in one baudrate, we explore all modes with this baudrate
                # we can now update spectral information with the mode parameters (penalties, power range,...)
                frequency = asarray(spc_info.frequency)
                number_of_channels = frequency.size
                spc_info.required_osnr_db_01nm = full(number_of_channels, this_mode['OSNR'])
                spc_info.penalties = full(number_of_channels, this_mode['penalties'])
                spc_info.rx_channel_power_min_dbm = full(number_of_channels, this_mode.get('rx_channel_power_min_dbm'))
                spc_info.rx_channel_power_max_dbm = full(number_of_channels, this_mode.get('rx_channel_power_max_dbm'))
                # we need to update emitter and receiver with snr and penalties
                if path[-1].snr is not None:
                    path[0].update_snr(this_mode['tx_osnr'])
                    roadm_osnr.append(this_mode['tx_osnr'])
                    path[-1].update_snr(*roadm_osnr)
                    # remove the tx_osnr from roadm_osnr list for the next iteration
                    del roadm_osnr[-1]
                    # now the mode is determined we can compute penalties
                    path[-1].calc_penalties(spc_info)
                    # adding the noise contribution of the receiver
                    path[-1].update_rx_snr(spc_info)
                    # now the mode is determined we can compute feasibility
                    path[-1].calc_feasibility(spc_info)
                    if not array_contains_negative_value(remaining_margin(path[-1])):
                        return path, this_mode, tx_power
                    else:
                        last_explored_mode = this_mode
                        last_explored_tx_power = tx_power
                else:
                    req.blocking_reason = 'NO_COMPUTED_SNR'
                    return path, None, None
        # only get to this point if no baudrate/mode satisfies OSNR requirement

        # returns the last propagated path and mode
        min_ind = argmin(remaining_margin(path[-1]))
        msg = f'\tWarning! Request {req.request_id} computed path from' \
            + f' {req.source} to {req.destination}: no mode satisfies path SNR requirement.' \
            + f' Best propagated mode {last_explored_mode["format"]}'
        msg = penalty_msg(path[-1], msg, min_ind, last_explored_mode["OSNR"], equipment["SI"]["default"].sys_margins)
        LOGGER.info(msg)
        req.blocking_reason = 'NO_FEASIBLE_MODE'
        return path, last_explored_mode, last_explored_tx_power
    else:
        # no baudrate satisfying spacing
        msg = f'\tWarning! Request {req.request_id}: no baudrate satisfies spacing requirement.\n'
        LOGGER.warning(msg)
        req.blocking_reason = 'NO_FEASIBLE_BAUDRATE_WITH_SPACING'
        return [], None, None


def read_property(path_metric, metric_type):
    """Return the accumulative-value of a metric_type if it  exists else return an empty string
    """
    try:
        return next(e['accumulative-value'] for e in path_metric if e['metric-type'] == metric_type)
    except StopIteration:
        return ''


def _get_srce_dest_trx(path_route_objects, emitter_index, receiver_index):
    source = path_route_objects[0]['path-route-object']['num-unnum-hop']['node-id']
    destination = path_route_objects[receiver_index]['path-route-object']['num-unnum-hop']['node-id']
    temp_tsp = path_route_objects[emitter_index]['path-route-object']['transponder']
    trx_type = temp_tsp['transponder-type']
    trx_mode = temp_tsp['transponder-mode']
    return source, destination, trx_type, trx_mode


def _jsontopath_metric(path_metric):
    """Reads the accupulated values of metrics in the json dict

    returns the values in the required unit and format for CSV export
    """
    output_snr = read_property(path_metric, SNR_01NM_STRING)
    output_snrbandwidth = read_property(path_metric, SNR_BW_STRING)
    output_osnr = read_property(path_metric, OSNR_01NM_STRING)
    power = read_property(path_metric, REF_POWER_STRING)
    path_bandwidth = read_property(path_metric, PATH_BW_STRING)
    output_snr_min = read_property(path_metric, LOWER_SNR_STRING)
    output_snr_max = read_property(path_metric, UPPER_SNR_STRING)
    pdl = read_property(path_metric, PDL_PENALTY_STRING)
    cd = read_property(path_metric, CD_PENALTY_STRING)
    pmd = read_property(path_metric, PMD_PENALTY_STRING)
    return round(output_osnr, 2), round(output_snr, 2), round(output_snrbandwidth, 2), output_snr_min, \
        output_snr_max, pdl, cd, pmd, round(watt2dbm(power), 2), round(path_bandwidth * 1e-9, 2)


def _jsontoparams(path_response, trx_type, trx_mode, equipment):
    """Determine optical params from transponder type and trx_mode and reads the path_properties and metrics

    It supports the no-mode case.
    It returns a tuple of values corresponding to csv fields jsontoparamsfields + cost
    """
    temp = []
    for elem in path_response['path-properties']['path-route-objects']:
        if 'num-unnum-hop' in elem['path-route-object']:
            temp.append(elem['path-route-object']['num-unnum-hop']['node-id'])
    pth = ' | '.join(temp)

    temp2 = []
    for elem in path_response['path-properties']['path-route-objects']:
        if 'label-hop' in elem['path-route-object'].keys():
            temp2.append(f'{[e["N"] for e in elem["path-route-object"]["label-hop"]]}, '
                         + f'{[e["M"] for e in elem["path-route-object"]["label-hop"]]}')
    # OrderedDict.fromkeys returns the unique set of strings.
    # TODO: if spectrum changes along the path, we should be able to give the segments
    #       eg for regeneration case
    temp2 = list(OrderedDict.fromkeys(temp2))
    sptrm = ' | '.join(temp2)

    # find the minOSNR, baud rate... from the eqpt library based on trx_type and trx_mode (format).
    if trx_mode is not None:
        [minosnr, baud_rate, bit_rate, cost] = \
            next([m['OSNR'], round(m['baud_rate'] * 1e-9, 2), round(m['bit_rate'] * 1e-9, 2), m['cost']]
                 for m in equipment['Transceiver'][trx_type].mode if m['format'] == trx_mode)
    else:
        [minosnr, baud_rate, bit_rate, cost] = ['', '', '', '']
    output_osnr, output_snr, output_snrbandwidth, output_snr_min, output_snr_max, pdl, cd, pmd, power, \
        path_bandwidth = _jsontopath_metric(path_response['path-properties']['path-metric'])

    return (path_bandwidth, output_osnr, output_snr, output_snrbandwidth, output_snr_min, output_snr_max, pdl, cd, pmd,
            minosnr + equipment['SI']['default'].sys_margins, baud_rate, power, pth, sptrm, bit_rate), cost


def jsontocsv(json_data, equipment, fileout):
    """Reads json path result file in accordance with:
    Yang model for requesting Path Computation
    draft-ietf-teas-yang-path-computation-01.txt.
    and write results in an CSV file
    """
    pass_field = 'Pass?'
    bit_rate_field = 'bit rate'
    nb_tsp_field = 'nb of tsp pairs'
    rev_path_metric_fields = ('reversed path OSNR-0.1nm (average)', 'reversed path SNR-0.1nm (average)',
                              'reversed path SNR-bandwidth (average)', 'reversed path SNR-0.1nm (min)',
                              'reversed path SNR-0.1nm (max)', 'reversed path PDL_penalty', 'reversed path CD_penalty',
                              'reversed path PMD_penalty')
    path_metric_fields = ('OSNR-0.1nm (average)', 'SNR-0.1nm (average)', 'SNR-bandwidth (average)',
                          'SNR-0.1nm (min)', 'SNR-0.1nm (max)', 'PDL_penalty', 'CD_penalty', 'PMD_penalty',
                          'min required OSNR (inc. margin)', 'baud rate (Gbaud)',
                          'input power (dBm)')
    fieldnames = ('response-id', 'source', 'destination', 'path_bandwidth', 'Pass?',
                  nb_tsp_field, 'total cost', 'transponder-type', 'transponder-mode', bit_rate_field,
                  *path_metric_fields, 'path', 'spectrum (N,M)', *rev_path_metric_fields)
    mywriter = DictWriter(fileout, fieldnames=fieldnames)
    mywriter.writeheader()

    jsontoparamsfields = ('path_bandwidth', *path_metric_fields, 'path', 'spectrum (N,M)', bit_rate_field)

    for pth_el in json_data['response']:
        # Each csv line contains the result values for one request. This is recorded into a dictionary, with keys
        # corresponding to the csv header keys.
        # Set default values. default values are used in case of BLOCKING_NOPATH reason, and in all cases where
        # there are no result to export.
        default_values = ['' for _ in range(26)]
        values = dict(zip(fieldnames, default_values))
        values['response-id'] = pth_el['response-id']
        if 'no-path' in pth_el.keys():
            no_path_reason = pth_el['no-path']['no-path']
            values[pass_field] = no_path_reason
            if no_path_reason not in BLOCKING_NOPATH:
                # then the no-path contains all information on candidate path that failed
                # the objects are listed with this order:
                # - id of hop
                # - label (N,M)
                # - transponder for source and destination only
                # as spectrum assignment is not performed for blocked demands: there is no label object in the answer
                # so the hop_attribute with trx_type and mode is second object or last object, while id of hop is first
                # and penultimate
                no_path_properties = pth_el['no-path']['path-properties']
                values['source'], values['destination'], values['transponder-type'], values['transponder-mode'] = \
                    _get_srce_dest_trx(no_path_properties['path-route-objects'], 1, -2)
                jsontoparamsvalues, cost = _jsontoparams(pth_el['no-path'], values['transponder-type'],
                                                         values['transponder-mode'], equipment)
                values.update(dict(zip(jsontoparamsfields, jsontoparamsvalues)))
                if 'z-a-path-metric' in no_path_properties.keys():
                    values.update(dict(zip(rev_path_metric_fields,
                                       (_jsontopath_metric(no_path_properties['z-a-path-metric'])))))
                values['path_bandwidth'] = ''
        else:
            path_properties = pth_el['path-properties']
            # when label are assigned destination is with index -3, and transponder with index 2
            values['source'], values['destination'], values['transponder-type'], values['transponder-mode'] = \
                _get_srce_dest_trx(path_properties['path-route-objects'], 2, -3)
            # find the min  acceptable OSNR, baud rate from the eqpt library based
            # on trx_type and trx_mode (format).
            jsontoparamsvalues, cost = _jsontoparams(pth_el, values['transponder-type'],
                                                     values['transponder-mode'], equipment)
            values.update(dict(zip(jsontoparamsfields, jsontoparamsvalues)))
            minosnr = values['min required OSNR (inc. margin)']
            rsnr_min = values['SNR-0.1nm (min)']
            rsnr = values['SNR-0.1nm (average)']
            values[pass_field] = rsnr_min >= minosnr if rsnr_min != '' else rsnr >= minosnr
            values[nb_tsp_field] = ceil(values['path_bandwidth'] / values[bit_rate_field])
            values['total cost'] = values[nb_tsp_field] * cost
            if 'z-a-path-metric' in path_properties.keys():
                values.update(dict(zip(rev_path_metric_fields,
                                       (_jsontopath_metric(path_properties['z-a-path-metric'])))))
        mywriter.writerow(values)


def compute_path_dsjctn(network, equipment, pathreqlist, disjunctions_list):
    # pathreqlist is a list of PathRequest objects
    # disjunctions_list a list of Disjunction objects

    # given a network, a list of requests with the set of disjunction features between
    # request, the function computes the set of path satisfying: first the disjunction
    # constraint and second the routing constraint if the request include an explicit
    # set of elements to pass through.
    # the algorithm used allows to specify disjunction for demands not sharing source or
    # destination.
    # a request might be declared as disjoint from several requests
    # it is a iterative process:
    # first computes a list of all shortest path (this may add computation time)
    # second elaborate the set of path solution for each synchronization vector
    # third select only the candidates that satisfy all synchronization vectors they belong to
    # fourth apply route constraints: remove candidate path that do not satisfy the constraint
    # fifth select the first candidate among the set of candidates.
    # the example network used in comments has been added to the set of data tests files

    # define the list to be returned
    path_res_list = []

    # all disjctn must be computed at once together to avoid blocking
    #         1     1
    # eg    a----b-----c
    #       |1   |0.5  |1
    #       e----f--h--g
    #         1  0.5 0.5
    # if I have to compute a to g and a to h
    # I must not compute a-b-f-h-g, otherwise there is no disjoint path remaining for a to h
    # instead I should list all most disjoint path and select the one that have the less
    # number of commonalities
    #     \     path abfh  aefh   abcgh
    #      \___cost   2     2.5    3.5
    #   path| cost
    #  abfhg|  2.5    x      x
    #  abcg |  3      x             x
    #  aefhg|  3      x      x      x
    # from this table abcg and aefh have no common links and should be preferred
    # even they are not the shortest paths

    # build the list of pathreqlist elements not concerned by disjunction
    global_disjunctions_list = [e for d in disjunctions_list for e in d.disjunctions_req]
    pathreqlist_simple = [e for e in pathreqlist if e.request_id not in global_disjunctions_list]
    pathreqlist_disjt = [e for e in pathreqlist if e.request_id in global_disjunctions_list]

    # use a mirror class to record path and the corresponding requests
    class Pth:
        def __init__(self, req, pth, simplepth):
            self.req = req
            self.pth = pth
            self.simplepth = simplepth

    # step 1
    # for each remaining request compute a set of simple path
    allpaths = {}
    rqs = {}
    simple_rqs = {}
    simple_rqs_reversed = {}
    for pathreq in pathreqlist_disjt:
        all_simp_pths = list(all_simple_paths(network,
                                              source=next(el for el in network.nodes() if el.uid == pathreq.source),
                                              target=next(el for el in network.nodes()
                                                          if el.uid == pathreq.destination),
                                              cutoff=80))
        # sort them in km length instead of hop
        # all_simp_pths = sorted(all_simp_pths, key=lambda path: len(path))
        all_simp_pths = sorted(all_simp_pths, key=lambda
                               x: sum(network.get_edge_data(x[i], x[i + 1])['weight'] for i in range(len(x) - 2)))
        # reversed direction paths required to check disjunction on both direction
        all_simp_pths_reversed = []
        for pth in all_simp_pths:
            all_simp_pths_reversed.append(find_reversed_path(pth))
        rqs[pathreq.request_id] = all_simp_pths
        temp = []
        for pth in all_simp_pths:
            # build a short list representing each roadm+direction with the first item
            # start enumeration at 1 to avoid Trx in the list
            short_list = [e.uid for i, e in enumerate(pth[1:-1])
                          if isinstance(e, elements.Roadm) | (isinstance(pth[i], elements.Roadm))]
            temp.append(short_list)
            # id(short_list) is unique even if path is the same: two objects with same
            # path have two different ids
            allpaths[id(short_list)] = Pth(pathreq, pth, short_list)
        simple_rqs[pathreq.request_id] = temp
        temp = []
        for pth in all_simp_pths_reversed:
            # build a short list representing each roadm+direction with the first item
            # start enumeration at 1 to avoid Trx in the list
            temp.append([e.uid for i, e in enumerate(pth[1:-1])
                         if isinstance(e, elements.Roadm) | (isinstance(pth[i], elements.Roadm))])
        simple_rqs_reversed[pathreq.request_id] = temp
    # step 2
    # for each set of requests that need to be disjoint
    # select the disjoint path combination

    candidates = {}
    for dis in disjunctions_list:
        dlist = dis.disjunctions_req.copy()
        # each line of dpath is one combination of path that satisfies disjunction
        dpath = []
        for i, pth in enumerate(simple_rqs[dlist[0]]):
            dpath.append([pth])
        # in each loop, dpath is updated with a path for rq that satisfies
        # disjunction with each path in dpath
        # for example, assume set of requests in the vector (disjunction_list) is  {rq1,rq2, rq3}
        # rq1  p1: aefhg
        #      p2: abfhg
        #      p3: abcg
        # rq2  p8: bf
        # rq3  p4: abcgh
        #      p6: aefh
        #      p7: abfh
        # initiate with rq1
        #  dpath = [[p1]
        #           [p2]
        #           [p3]]
        #  after first loop:
        #  dpath = [[p1 p8]
        #           [p3 p8]]
        #  since p2 and p8 are not disjoint
        #  after second loop:
        #  dpath = [ p3 p8 p6 ]
        #  since p1 and p4 are not disjoint
        #        p1 and p6 are not disjoint
        #        p1 and p7 are not disjoint
        #        p3 and p4 are not disjoint
        #        p3 and p7 are not disjoint

        for elem1 in dlist[1:]:
            temp = []
            for j, pth1 in enumerate(simple_rqs[elem1]):
                # can use index j in simple_rqs_reversed because index
                # of direct and reversed paths have been kept identical
                pth1_reversed = simple_rqs_reversed[elem1][j]
                # print(pth1_reversed)
                # print('\n\n')
                for cndt in dpath:
                    # print(f' c: \t{c}')
                    temp2 = cndt.copy()
                    all_disjoint = 0
                    for pth in cndt:
                        all_disjoint += isdisjoint(pth1, pth) + isdisjoint(pth1_reversed, pth)
                    if all_disjoint == 0:
                        temp2.append(pth1)
                        temp.append(temp2)
                        # print(f' coucou {elem1}: \t{temp}')
            dpath = temp
        candidates[dis.disjunction_id] = dpath

    # for i in disjunctions_list:
    #     print(f'\n{candidates[i.disjunction_id]}')

    # step 3
    # now for each request, select the path that satisfies all disjunctions
    # path must be in candidates[id] for all concerned ids
    # for example, assume set of sync vectors (disjunction groups) is
    #   s1 = {rq1 rq2}   s2 = {rq1 rq3}
    #   candidate[s1] = [[p1 p8]
    #                    [p3 p8]]
    #   candidate[s2] = [[p3 p6]]
    #   for rq1 p3 should be preferred

    for pathreq in pathreqlist_disjt:
        concerned_d_id = [d.disjunction_id for d in disjunctions_list
                          if pathreq.request_id in d.disjunctions_req]
        # for each set of solution, verify that the same path is used for the same request
        candidate_paths = simple_rqs[pathreq.request_id]
        # print('coucou')
        # print(pathreq.request_id)
        for pth in candidate_paths:
            iscandidate = 0
            for sol in concerned_d_id:
                test = 1
                # for each solution test if pth is part of the solution
                # if yes, then pth can remain a candidate
                for cndt in candidates[sol]:
                    if pth in cndt:
                        if allpaths[id(cndt[cndt.index(pth)])].req.request_id == pathreq.request_id:
                            test = 0
                            break
                iscandidate += test
            if iscandidate != 0:
                for this_id in concerned_d_id:
                    for cndt in candidates[this_id]:
                        if pth in cndt:
                            candidates[this_id].remove(cndt)

    # for i in disjunctions_list:
    #     print(i.disjunction_id)
    #     print(f'\n{candidates[i.disjunction_id]}')

    # step 4 apply route constraints: remove candidate path that do not satisfy
    # the constraint only in  the case of disjounction: the simple path is processed in
    # request.compute_constrained_path
    # TODO: keep a version without the loose constraint
    for this_d in disjunctions_list:
        temp = []
        alternatetemp = []
        for j, sol in enumerate(candidates[this_d.disjunction_id]):
            testispartok = True
            testispartnokloose = True
            for pth in sol:
                # print(f'test {allpaths[id(pth)].req.request_id}')
                # print(f'length of route {len(allpaths[id(pth)].req.nodes_list)}')
                if allpaths[id(pth)].req.nodes_list:
                    # if any pth from sol does not contain the ordered list node,
                    # remove sol from the candidate, except if constraint was loose:
                    # then keep sol as an alternate solution
                    if not ispart(allpaths[id(pth)].req.nodes_list, pth):
                        testispartok = False
                        if 'STRICT' in allpaths[id(pth)].req.loose_list:
                            LOGGER.debug(f'removing solution from candidate paths\n{pth}')
                            testispartnokloose = False
                            break
            if testispartok:
                temp.append(sol)
            elif testispartnokloose:
                LOGGER.debug(f'Adding solution as alternate solution not satisfying constraint\n{pth}')
                alternatetemp.append(sol)
        if temp:
            candidates[this_d.disjunction_id] = temp
        elif alternatetemp:
            candidates[this_d.disjunction_id] = alternatetemp
        else:
            candidates[this_d.disjunction_id] = []

    # step 5 select the first combination that works
    pathreslist_disjoint = {}
    for dis in disjunctions_list:
        if candidates[dis.disjunction_id]:
            for pth in candidates[dis.disjunction_id][0]:
                if allpaths[id(pth)].req in pathreqlist_disjt:
                    # print(f'selected path:{pth} for req {allpaths[id(pth)].req.request_id}')
                    pathreslist_disjoint[allpaths[id(pth)].req] = allpaths[id(pth)].pth
                    # remove request from list of requests (in case of duplicate)
                    pathreqlist_disjt.remove(allpaths[id(pth)].req)
                    # remove duplicated candidates
                    candidates = remove_candidate(candidates, allpaths, allpaths[id(pth)].req, pth)
        else:
            msg = 'No disjoint path found with added constraint\nComputation stopped.'
            # TODO in this case: replay step 5  with the candidate without constraints
            raise DisjunctionError(msg)

    # for i in disjunctions_list:
    #     print(i.disjunction_id)
    #     print(f'\n{candidates[i.disjunction_id]}')

    # list the results in the same order as initial pathreqlist
    for req in pathreqlist:
        req.nodes_list.append(req.destination)
        # we assume that the destination is a strict constraint
        req.loose_list.append('STRICT')
        if req in pathreqlist_simple:
            path_res_list.append(compute_constrained_path(network, req))
        else:
            path_res_list.append(pathreslist_disjoint[req])
    return path_res_list


def isdisjoint(pth1, pth2):
    """returns 0 if disjoint"""
    edge1 = list(pairwise(pth1))
    edge2 = list(pairwise(pth2))
    for edge in edge1:
        if edge in edge2:
            return 1
    return 0


def find_reversed_path(pth):
    """select of intermediate roadms and find the path between them
    note that this function may not give an exact result in case of multiple
    links between two adjacent nodes.
    """
    # TODO add some indication on elements to indicate from which other they
    # are the reversed direction. This is partly done with oms indication

    # we want the list of crossed oms and each item must be unique in the list:
    # since a succession of elements of the path can be in the same oms, a 'unique'
    # function is needed
    # the OrderedDict.fromkeys function does this. eg
    # pth = [el1_oms1 el2_oms1 el3_oms1 el1_oms2 el2_oms2 el3_oms2]
    # p_oms should be = [oms1 oms2]
    p_oms = list(OrderedDict.fromkeys(reversed([
        el.oms.reversed_oms for el in pth
        if not isinstance(el, elements.Transceiver) and not isinstance(el, elements.Roadm)])))
    reversed_path = [pth[-1]]
    for oms in p_oms:
        if oms is not None:
            reversed_path.extend(oms.el_list)
            # similarly each oms starts and ends with a roadm so roadm may be repeated
            # if we don't use the OrderedDict.fromkeys function. eg:
            # if oms1 = [roadma el1 el2 roadmb] and oms2 = [roadmb el3 el4 roadmc]
            # concatenation should be [roadma el1 el2 roadmb el3 el4 roadmc]
            reversed_path = list(OrderedDict.fromkeys(reversed_path))
        else:
            msg = f'Error while handling reversed path {pth[-1].uid} to {pth[0].uid}:' \
                + ' can not handle unidir topology. TO DO.'
            raise ValueError(msg)
    reversed_path.append(pth[0])

    return reversed_path


def ispart(ptha, pthb):
    """the functions takes two paths a and b and retrns True if all a elements are part of b and in the same order"""
    j = 0
    for elem in ptha:
        if elem in pthb:
            if pthb.index(elem) >= j:
                j = pthb.index(elem)
            else:
                return False
        else:
            return False
    return True


def remove_candidate(candidates, allpaths, rqst, pth):
    """filter duplicate candidates"""
    # print(f'coucou {rqst.request_id}')
    for key, candidate in candidates.items():
        temp = candidate.copy()
        for sol in candidate:
            for this_p in sol:
                if allpaths[id(this_p)].req.request_id == rqst.request_id:
                    if id(this_p) != id(pth):
                        temp.remove(sol)
                        break
        candidates[key] = temp
    return candidates


def compare_reqs(req1, req2, disjlist):
    """compare two requests: returns True or False"""
    dis1 = [d for d in disjlist if req1.request_id in d.disjunctions_req]
    dis2 = [d for d in disjlist if req2.request_id in d.disjunctions_req]
    same_disj = False
    if dis1 and dis2:
        temp1 = []
        for this_d in dis1:
            temp1.extend(this_d.disjunctions_req)
            temp1.remove(req1.request_id)
        temp2 = []
        for this_d in dis2:
            temp2.extend(this_d.disjunctions_req)
            temp2.remove(req2.request_id)
        if set(temp1) == set(temp2):
            same_disj = True
    elif not dis2 and not dis1:
        same_disj = True

    if req1.source == req2.source and \
            req1.destination == req2.destination and  \
            req1.tsp == req2.tsp and \
            req1.tsp_mode == req2.tsp_mode and \
            req1.baud_rate == req2.baud_rate and \
            req1.nodes_list == req2.nodes_list and \
            req1.loose_list == req2.loose_list and \
            req1.spacing == req2.spacing and \
            req1.power == req2.power and \
            req1.nb_channel == req2.nb_channel and \
            req1.f_min == req2.f_min and \
            req1.f_max == req2.f_max and \
            req1.format == req2.format and \
            req1.required_osnr_db_01nm == req2.required_osnr_db_01nm and \
            req1.roll_off == req2.roll_off and \
            req1.tx_power == req2.tx_power and \
            same_disj:
        return True
    else:
        return False


def requests_aggregation(pathreqlist, disjlist):
    """this function aggregates requests so that if several requests
    exist between same source and destination and with same transponder type
    If transponder mode is defined and identical, then also agregates demands.
    """
    # todo maybe add conditions on mode ??, spacing ...
    # currently if undefined takes the default values
    local_list = pathreqlist.copy()
    for req in pathreqlist:
        for this_r in local_list:
            if req.request_id != this_r.request_id and compare_reqs(req, this_r, disjlist) and\
                    this_r.tsp_mode is not None:
                # aggregate
                this_r.path_bandwidth += req.path_bandwidth
                this_r.N = this_r.N + req.N
                this_r.M = this_r.M + req.M
                temp_r_id = this_r.request_id
                this_r.request_id = ' | '.join((this_r.request_id, req.request_id))

                # remove request from list
                local_list.remove(req)
                # todo change also disjunction req with new demand

                for this_d in disjlist:
                    if req.request_id in this_d.disjunctions_req:
                        this_d.disjunctions_req.remove(req.request_id)
                        this_d.disjunctions_req.append(this_r.request_id)
                for this_d in disjlist:
                    if temp_r_id in this_d.disjunctions_req:
                        disjlist.remove(this_d)
                break
    return local_list, disjlist


def correct_json_route_list(network, pathreqlist):
    """all names in list should be exact name in the network, and there is no ambiguity

    This function only checks that list is correct, warns user if the name is incorrect and
    suppresses the constraint it it is loose or raises an error if it is strict
    """
    all_uid = [n.uid for n in network.nodes()]
    transponders = [n.uid for n in network.nodes() if isinstance(n, elements.Transceiver)]
    for pathreq in pathreqlist:
        if pathreq.source not in transponders:
            msg = f'Request: {pathreq.request_id}: could not find transponder' \
                + f' source : {pathreq.source}.'
            raise ServiceError(msg)

        if pathreq.destination not in transponders:
            msg = f'Request: {pathreq.request_id}: could not find transponder' \
                + f' destination : {pathreq.destination}.'
            raise ServiceError(msg)

        # silently remove source and dest nodes from the list
        if pathreq.nodes_list and pathreq.source == pathreq.nodes_list[0]:
            pathreq.loose_list.pop(0)
            pathreq.nodes_list.pop(0)
        if pathreq.nodes_list and pathreq.destination == pathreq.nodes_list[-1]:
            pathreq.loose_list.pop(-1)
            pathreq.nodes_list.pop(-1)
        temp = deepcopy(pathreq)
        for i, n_id in enumerate(temp.nodes_list):
            # a node within this list must be part of the topology and should not be a transceiver,
            # because only source and dest are transceivers
            if n_id not in all_uid or n_id in transponders:
                if temp.loose_list[i] == 'LOOSE':
                    # if no matching can be found in the network just ignore this constraint
                    # if it is a loose constraint
                    # warns the user that this node is not part of the topology
                    msg = f'invalid route node specified:\n\t\'{n_id}\',' \
                        + ' could not use it as constraint, skipped!'
                    LOGGER.warning(msg)
                    pathreq.loose_list.pop(pathreq.nodes_list.index(n_id))
                    pathreq.nodes_list.remove(n_id)
                else:
                    msg = f'could not find node:\n\t \'{n_id}\' in network' \
                        + ' topology. Strict constraint can not be applied.'
                    raise ServiceError(msg)

    return pathreqlist


def deduplicate_disjunctions(disjn):
    """clean disjunctions to remove possible repetition"""
    local_disjn = disjn.copy()
    for elem in local_disjn:
        for dis_elem in local_disjn:
            if set(elem.disjunctions_req) == set(dis_elem.disjunctions_req) and \
                    elem.disjunction_id != dis_elem.disjunction_id:
                local_disjn.remove(dis_elem)
    return local_disjn


def compute_path_with_disjunction(network, equipment, pathreqlist, pathlist, redesign=False, *, capture=None):
    """use a list but a dictionnary might be helpful to find path based on request_id

    TODO change all these req, dsjct, res lists into dict !
    """
    path_res_list = []
    reversed_path_res_list = []
    propagated_reversed_path_res_list = []

    total_nb_requests = len(pathreqlist)
    if redesign:
        LOGGER.warning('Redesign the network for each request channel, '
                       + 'using the request channel as the reference channel for the design.')
    for i, pathreq in enumerate(pathreqlist):

        # use the power specified in requests but might be different from the one
        # specified for design the power is an optional parameter for requests
        # definition if optional, use the one defines in eqt_config.json
        msg = f'\n\trequest {pathreq.request_id}\n' \
              + f'\tComputing path from {pathreq.source} to {pathreq.destination}\n' \
              + f'\twith path constraint: {[pathreq.source] + pathreq.nodes_list}'
        # # adding first node to be clearer on the output

        # Requests can share a destination transceiver. Copy the path by default
        # to keep each result independent, or capture report values before reuse.
        if redesign:
            # this is the legacy case where network was automatically redesigned using the
            # request channel as reference (nb and power used for amplifiers total power out)
            reversed_path = []
            if pathlist[i]:
                reversed_path = find_reversed_path(pathlist[i])
            network_nodes_for_redesign = pathlist[i] + reversed_path
            network_module.design_network(pathreq, network.subgraph(network_nodes_for_redesign), equipment,
                                          set_connector_losses=False, verbose=False)
        total_path = pathlist[i] if capture is not None else deepcopy(pathlist[i])
        msg = msg + f'\n\tComputed path (roadms):{[e.uid for e in total_path  if isinstance(e, elements.Roadm)]}'
        LOGGER.info(msg)
        # for debug
        # print(f'{pathreq.baud_rate}   {pathreq.power}   {pathreq.spacing}   {pathreq.nb_channel}')
        if total_path:
            if pathreq.baud_rate is not None:
                # means that at this point the mode was entered/forced by user and thus a
                # baud_rate was defined
                propagate(total_path, pathreq, equipment)
                if array_contains_negative_value(remaining_margin(total_path[-1])):
                    min_ind = argmin(remaining_margin(total_path[-1]))
                    msg = f'\tWarning! Request {pathreq.request_id} computed path from' \
                        + f' {pathreq.source} to {pathreq.destination} does not pass with {pathreq.tsp_mode}'
                    msg = penalty_msg(total_path[-1], msg, min_ind, pathreq.required_osnr_db_01nm,
                                      total_path[-1].params.system_margin)
                    LOGGER.warning(msg)
                    pathreq.blocking_reason = 'MODE_NOT_FEASIBLE'
            else:
                total_path, mode, tx_power = propagate_and_optimize_mode(total_path, pathreq, equipment)
                # if no baudrate satisfies spacing, no mode is returned and the last explored mode
                # a warning is shown in the propagate_and_optimize_mode
                # propagate_and_optimize_mode function returns the mode with the highest bitrate
                # that passes. if no mode passes, then a attribute blocking_reason is added on
                # pathreq that contains the reason for blocking: 'NO_PATH', 'NO_FEASIBLE_MODE', ...
                if pathreq.blocking_reason is not None:
                    if pathreq.blocking_reason in BLOCKING_NOPATH:
                        total_path = []
                    elif pathreq.blocking_reason in BLOCKING_NOMODE:
                        pathreq.baud_rate = mode['baud_rate']
                        pathreq.tsp_mode = mode['format']
                        pathreq.format = mode['format']
                        pathreq.required_osnr_db_01nm = mode['OSNR']
                        pathreq.tx_osnr = mode['tx_osnr']
                        pathreq.bit_rate = mode['bit_rate']
                        pathreq.penalties = mode['penalties']
                        pathreq.detailed_rx = mode.get('detailed_rx', {})
                        pathreq.tx_channel_power_min_dbm = mode.get('tx_channel_power_min_dbm', None)
                        pathreq.tx_channel_power_max_dbm = mode.get('tx_channel_power_max_dbm', None)
                        pathreq.rx_channel_power_min_dbm = mode.get('rx_channel_power_min_dbm', None)
                        pathreq.rx_channel_power_max_dbm = mode.get('rx_channel_power_max_dbm', None)
                        pathreq.offset_db = mode['equalization_offset_db']
                        pathreq.tx_power = tx_power
                    # other blocking reason should not appear at this point
                else:
                    pathreq.baud_rate = mode['baud_rate']
                    pathreq.tsp_mode = mode['format']
                    pathreq.format = mode['format']
                    pathreq.required_osnr_db_01nm = mode['OSNR']
                    pathreq.tx_osnr = mode['tx_osnr']
                    pathreq.bit_rate = mode['bit_rate']
                    pathreq.penalties = mode['penalties']
                    pathreq.penalties = mode['penalties']
                    pathreq.detailed_rx = mode.get('detailed_rx', {})
                    pathreq.tx_channel_power_min_dbm = mode.get('tx_channel_power_min_dbm', None)
                    pathreq.tx_channel_power_max_dbm = mode.get('tx_channel_power_max_dbm', None)
                    pathreq.rx_channel_power_min_dbm = mode.get('rx_channel_power_min_dbm', None)
                    pathreq.rx_channel_power_max_dbm = mode.get('rx_channel_power_max_dbm', None)
                    pathreq.offset_db = mode['equalization_offset_db']
                    pathreq.tx_power = tx_power

            if capture is not None and total_path:
                total_path = capture(total_path, pathreq)

            # reversed path is needed for correct spectrum assignment
            reversed_path = find_reversed_path(pathlist[i])
            if pathreq.bidir and pathreq.baud_rate is not None:
                # Both directions requested, and a feasible mode was found
                rev_p = reversed_path if capture is not None else deepcopy(reversed_path)
                msg = f'\n\tPropagating Z to A direction {pathreq.destination} to {pathreq.source}\n' \
                      + f'\tPath (roadms) {[r.uid for r in rev_p if isinstance(r,elements.Roadm)]}\n'
                LOGGER.info(msg)
                propagate(rev_p, pathreq, equipment)
                propagated_reversed_path = rev_p
                if array_contains_negative_value(remaining_margin(rev_p[-1])):
                    min_ind = argmin(remaining_margin(rev_p[-1]))
                    msg = f'\tWarning! Request {pathreq.request_id} computed path from' \
                        + f' {pathreq.destination} to {pathreq.source} does not pass with {pathreq.tsp_mode}'
                    msg = penalty_msg(rev_p[-1], msg, min_ind, pathreq.required_osnr_db_01nm,
                                      rev_p[-1].params.system_margin)
                    LOGGER.warning(msg)
                    # TODO selection of mode should also be on reversed direction !!
                    if pathreq.blocking_reason is None:
                        pathreq.blocking_reason = 'MODE_NOT_FEASIBLE'
                if capture is not None:
                    propagated_reversed_path = capture(rev_p, pathreq)
            else:
                propagated_reversed_path = []
        else:
            msg = f'Request {pathreq.request_id}: Total path is empty. No propagation'
            LOGGER.warning(msg)
            reversed_path = []
            propagated_reversed_path = []

        path_res_list.append(total_path)
        reversed_path_res_list.append(reversed_path)
        propagated_reversed_path_res_list.append(propagated_reversed_path)
        # print to have a nice output
    return path_res_list, reversed_path_res_list, propagated_reversed_path_res_list


def compute_spectrum_slot_vs_bandwidth(bandwidth, spacing, bit_rate, slot_width=0.0125e12):
    """Compute the number of required wavelengths and the M value (number of consumed slots)

    Each wavelength consumes one `spacing`, and the result is rounded up to consume a natural number of slots.

    >>> compute_spectrum_slot_vs_bandwidth(400e9, 50e9, 200e9)
    (2, 8)
    """
    number_of_wavelengths = ceil(bandwidth / bit_rate)
    total_number_of_slots = ceil(spacing / slot_width) * number_of_wavelengths
    return number_of_wavelengths, total_number_of_slots


def _penalty_msg(total_path, msg, min_ind):
    """formatting helper for reporting unfeasible paths

    The penalty info are optional, so this checks that penalty exists before creating a message."""
    penalty_dict = {
        'pdl': 'PDL',
        'chromatic_dispersion': 'CD',
        'pmd': 'PMD'}
    for key, pretty in penalty_dict.items():
        if key in total_path[-1].penalties:
            msg += f'\n\t{pretty} penalty = {round(total_path[-1].penalties[key][min_ind], 2)}'
        else:
            msg += f'\n\t{pretty} penalty not evaluated'
    return msg


def is_adjacent(oms1, oms2):
    """ oms1's egress ROADM is oms2's ingress ROADM
    """
    return oms1.el_list[-1] == oms2.el_list[0]


def explicit_path(node_list, source, destination, network):
    """ if list of nodes leads to adjacent oms, then means that the path is explicit, and no need to compute
    the function returns the explicit path (including source and destination ROADMs)
    """
    path_oms = []
    for elem in node_list:
        if hasattr(elem, 'oms'):
            path_oms.append(elem.oms)
    if not path_oms:
        return None
    path_oms = unique_ordered(path_oms)
    try:
        next_node = next(network.successors(source))
        source_roadm = next_node if isinstance(next_node, elements.Roadm) else source
        previous_node = next(network.predecessors(destination))
        destination_roadm = previous_node if isinstance(previous_node, elements.Roadm) else destination
        if not (path_oms[0].el_list[0] == source_roadm and path_oms[-1].el_list[-1] == destination_roadm):
            return None
    except StopIteration:
        return None

    oms0 = path_oms[0]
    path = [source] + oms0.el_list
    for oms in path_oms[1:]:
        if not is_adjacent(oms0, oms):
            return None
        oms0 = oms
        path.extend(oms.el_list)
    path.append(destination)
    return unique_ordered(path)


def find_elements_common_range(el_list: list, equipment: dict) -> List[dict]:
    """Find the common frequency range of amps of a given list of elements (for example an OMS or a path)
    If there are no amplifiers in the path, then use the SI
    """
    amp_bands = [n.params.bands for n in el_list if isinstance(n, (elements.Edfa, elements.Multiband_amplifier))]
    return find_common_range(amp_bands, equipment['SI']['default'].f_min,
                             equipment['SI']['default'].f_max,
                             equipment['SI']['default'].spacing)


def penalty_msg(receiver, msg, min_ind, required_osnr, system_margins):
    """Returns a message that contains complementary reasons for blocking
    Reason can be that lowest GSNR is below threshold, or that accumulated impairment adds a lot of penalty
    This message is intended to help identifying causes of blocking
    """
    penalty_dict = {
        'pdl': PDL_PENALTY_STRING,
        'chromatic_dispersion': CD_PENALTY_STRING,
        'pmd': PMD_PENALTY_STRING,
        'rx_power_dbm': RX_PENALTY_STRING
    }
    complement = {
        LOWER_SNR_STRING: round(receiver.snr_01nm[min_ind], 2),
        'required_OSNR@0.1nm': required_osnr,
        'system_margins': system_margins
    }
    for penalty, name in penalty_dict.items():
        complement[name] = get_penalty_from_receiver(receiver, penalty)

    # only non-zero rx power penalties are displayed
    for penalty, value in complement.items():
        if penalty != RX_PENALTY_STRING:
            msg += f'\n\t{penalty} = {value}'
        else:
            if value == 'Infinity':
                msg += f'\n\t{penalty} = {value}'
            elif not isclose(value, 0.0, atol=1e-5):
                msg += f'\n\t{penalty} = {value}'
    return msg


def get_penalty_from_receiver(receiver, impairment):
    """Read penalty if impairment is in the list
    """
    if impairment in receiver.penalties:
        penalty_value = round(mean(receiver.penalties[impairment]), 2)
        if isinf(penalty_value):
            return "Infinity"
        return penalty_value
    return None


class ResultElementTrans:
    """Class that contains all attributes related to a transmission result
    """
    def __init__(self, path_request, computed_path, index):
        self.path_id = path_request.request_id
        self.path_request = path_request
        self.computed_path = computed_path
        self.index = index

    uid = property(lambda self: repr(self))

    def get_dict(self, var_element: Union[elements.Transceiver, elements.Roadm, elements.Edfa,
                                          elements.Multiband_amplifier, elements.Fiber, elements.RamanFiber,
                                          elements.Fused]):
        """Creates the dict for json export

        :param var_element: element of a path
        :type var_element: Union[elements.Transceiver, elements.Roadm, elements.Edfa, elements.Multiband_amplifier,
                           elements.Fiber, elements.RamanFiber, elements.Fused]
        """
        if type(var_element).__name__ == 'Transceiver':
            return transceiver_dict(var_element, self.path_request)
        if type(var_element).__name__ == 'Roadm':
            return roadm_dict(var_element)
        if isinstance(var_element, (elements.Fiber, elements.RamanFiber)):
            return fiber_dict(var_element)
        if type(var_element).__name__ == 'Edfa':
            return amp_dict(var_element)
        if isinstance(var_element, elements.Multiband_amplifier):
            amplifiers_list = []
            for amp in var_element.amplifiers.values():
                ampdict = amp_dict(amp)
                del ampdict['type']
                amplifiers_list.append(ampdict)
            multiband_amp_info = {
                'type': type(var_element).__name__,
                'amplifiers': amplifiers_list
            }
            return multiband_amp_info
        if type(var_element).__name__ == 'Fused':
            return fused_dict(var_element)

        raise ValueError('unrecognized class type ', type(var_element).__name__)

    @property
    def detailed_path_json(self) -> List[Dict]:
        """method that builds json export for a path object
        """
        pro_list = []
        for element in [self.computed_path]:
            temp = {'index': self.index,
                    'num-unnum-hop': {
                        'node-id': element.uid,
                        'link-tp-id': element.uid,
                        'details': self.get_dict(element)
                    }
                    }

            pro_list.append(temp)
        return pro_list

    @property
    def path_properties(self) -> List[Dict]:
        """a function that returns the path properties (metrics, crossed elements) into a dict"""
        def path_metric(pth: List[Union[elements.Transceiver, elements.Roadm, elements.Edfa,
                                        elements.Multiband_amplifier, elements.Fiber,
                                        elements.RamanFiber, elements.Fused]])\
                -> List[Dict]:
            """creates the metrics dictionary"""

            return [
                {
                    'metric-type': SNR_BW_STRING,
                    'per-label-accumulative-value': per_label_list(
                        pth.snr, pth.propagated_labels, 'average', 'accumulative-value')
                } if hasattr(pth, 'snr') else None,
                {
                    'metric-type': SNR_01NM_STRING,
                    'per-label-accumulative-value': per_label_list(
                        pth.snr_01nm, pth.propagated_labels, 'average', 'accumulative-value')
                } if hasattr(pth, 'snr_01nm') else None,
                {
                    'metric-type': OSNR_BW_STRING,
                    'per-label-accumulative-value': per_label_list(
                        pth.osnr_ase, pth.propagated_labels, 'average', 'accumulative-value')
                } if hasattr(pth, 'osnr_ase') else None,
                {
                    'metric-type': OSNR_01NM_STRING,
                    'per-label-accumulative-value': per_label_list(
                        pth.osnr_ase_01nm, pth.propagated_labels, 'average', 'accumulative-value')
                } if hasattr(pth, 'osnr_ase_01nm') else None,
                {
                    'metric-type': LOWER_SNR_STRING,
                    'per-label-accumulative-value': per_label_list(
                        pth.snr_01nm, pth.propagated_labels, 'min', 'accumulative-value')
                } if hasattr(pth, 'snr_01nm') else None,
                {
                    'metric-type': PDL_PENALTY_STRING,
                    'accumulative-value': get_penalty_from_receiver(pth, 'pdl')
                } if hasattr(pth, 'penalties') and 'pdl' in getattr(pth, 'pdl', {}) else None,
                {
                    'metric-type': CD_PENALTY_STRING,
                    'accumulative-value': get_penalty_from_receiver(pth, 'chromatic_dispersion')
                } if hasattr(pth, 'penalties') and 'chromatic_dispersion' in getattr(pth, 'chromatic_dispersion', {})
                else None,
                {
                    'metric-type': PMD_PENALTY_STRING,
                    'accumulative-value': get_penalty_from_receiver(pth, 'pmd')
                } if hasattr(pth, 'penalties') and 'pmd' in getattr(pth, 'pmd', {}) else None]

        path_properties = [
            metric for metric in path_metric(self.computed_path) if metric is not None]
        return path_properties

    @property
    def pathresult(self) -> Dict:
        """create the result dictionnary (response for a request)"""
        response = {'path-route-objects': self.detailed_path_json[0],
                    'hop-properties': {
                        'hop-metric': self.path_properties}}
        return response


def transceiver_dict(element: elements.Transceiver, path_request: PathRequest) -> Dict:
    """Build the transceiver type dict.

    :param element: The transceiver object representing the transceiver.
    :type element: elements.Transceiver
    :param path_request: a request.
    :type path_request: PathRequest
    :return: A dict representing the transceiver details.
    :rtype: Dict
    """

    transceiver_info = {}
    transceiver_info['type'] = type(element).__name__
    if path_request.tsp is not None:
        transceiver_info['transponder-type'] = path_request.tsp
    if path_request.tsp_mode is not None:
        transceiver_info['transponder-mode'] = path_request.tsp_mode
    transceiver_info['gsnr-0.1nm-db'] = per_label_list(
        element.snr_01nm, element.propagated_labels)
    transceiver_info['gnsr-signal-bw-db'] = per_label_list(
        element.snr, element.propagated_labels)
    transceiver_info['osnr-ase-0.1nm-db'] = per_label_list(
        element.osnr_ase_01nm, element.propagated_labels)
    transceiver_info['osnr-ase-signal-bw-db'] = per_label_list(
        element.osnr_ase, element.propagated_labels)
    transceiver_info['cd-ps-per-nm'] = per_label_list(
        element.chromatic_dispersion, element.propagated_labels)
    transceiver_info['pmd-ps'] = per_label_list(
        element.pmd, element.propagated_labels)
    transceiver_info['pdl-db'] = per_label_list(
        element.pdl, element.propagated_labels)
    transceiver_info['latency-ms'] = round(mean(element.latency), 3) if element.latency is not None else None
    if hasattr(element, 'tx_power'):
        transceiver_info['actual-pch-out-dbm'] = per_label_list(watt2dbm(element.tx_power), element.propagated_labels)

    if element.penalties:
        if element.penalties.get('chromatic_dispersion') is not None:
            transceiver_info['cd-penalty-db'] = \
                per_label_list(element.penalties.get('chromatic_dispersion'), element.propagated_labels)
        if element.penalties.get('pmd') is not None:
            transceiver_info['pmd-penalty-db'] = \
                per_label_list(element.penalties.get('pmd'), element.propagated_labels)
        if element.penalties.get('pdl') is not None:
            transceiver_info['pdl-penalty-db'] = \
                per_label_list(element.penalties.get('pdl'), element.propagated_labels)

    return transceiver_info


def amp_dict(element: elements.Edfa) -> Dict:
    """Build the amplifier type string.

    :param element: The Edfa object representing the amplifier..
    :type element: elements.Edfa
    :return: A dict representing the amplifier details.
    :rtype: Dict
    """
    amplifier_info = {}

    amplifier_info['type'] = type(element).__name__
    amplifier_info['type-variety'] = element.params.type_variety
    gain = element.applied_gain if element.applied_gain is not None else element.effective_gain
    amplifier_info['effective-gain-db-before-att-in-and-before-output-voa'] = (
        round(gain, 3) if gain is not None else None)
    amplifier_info['p-in-dbm'] = round(element.pin_db, 3) if element.pin_db is not None else None
    amplifier_info['p-out-dbm'] = round(element.pout_db, 3) if element.pout_db is not None else None

    if getattr(element, "pch_out_dbm", None) is not None:
        amplifier_info['p-out-per-ch-dbm'] = per_label_list(element.pch_out_dbm, element.propagated_labels)
    amplifier_info['nf_db'] = round(mean(element.nf), 2) if element.nf is not None else None
    amplifier_info['out-voa-db'] = round(element.out_voa, 2) if element.out_voa is not None else None
    amplifier_info['in-voa-db'] = round(element.in_voa, 2) if element.in_voa is not None else None
    amplifier_info['att-db'] = round(element.att_in, 2) if element.att_in is not None else None

    return amplifier_info


def fiber_dict(element: Union[elements.Fiber, elements.RamanFiber]) -> Dict:
    """Build the fiber type dict.

    :param element: The Fiber or RamanFiber object representing the fiber.
    :type element: Union[elements.Fiber, elements.RamanFiber]
    :return: A dict representing the fiber details.
    :rtype: Dict
    """

    fiber_info = {}

    fiber_info['type'] = type(element).__name__
    fiber_info['type-variety'] = element.type_variety
    fiber_info['total-loss-in-db-incl-connectors-padding'] = (
        round(element.loss, 3) if element.loss is not None else None)
    fiber_info['length-km'] = round(element.params.length / 1000, 3) if element.params.length is not None else None
    fiber_info['lineic-att-db-per-km'] = (
        round(element.params.loss_coef * 1e3, 4) if element.params.loss_coef is not None else None)
    fiber_info['connector-att-in-db'] = element.params.con_in
    fiber_info['connector-att-out-db'] = element.params.con_out
    fiber_info['padding-db'] = element.params.att_in
    fiber_info['chromatic-dispersion-ps-per-nm'] = (
        round(mean(element.chromatic_dispersion() * 1e3), 6) if element.chromatic_dispersion() is not None else None)
    fiber_info['fiber-pmd-ps'] = (
        round(mean(element.pmd * 1e12), 6) if element.pmd is not None else None)

    return fiber_info


def fused_dict(element: elements.Fused) -> Dict:
    """Build the fused element type dict.

    :param element: The Fused object representing the fused element.
    :type element: elements.Fused
    :return: A dict representing the fused element details.
    :rtype: Dict
    """
    fused_info = {}

    fused_info['type'] = type(element).__name__
    fused_info['loss-db'] = round(element.loss, 3) if element.loss is not None else None
    return fused_info


def roadm_dict(element: elements.Roadm) -> Dict:
    """Build the ROADM type dict.

    :param element: The Roadm object representing the ROADM.
    :type element: elements.Roadm
    :return: A dict representing the ROADM details.
    :rtype: Dict
    """
    roadm_info = {}

    roadm_info['type'] = type(element).__name__
    total_loss = per_label_list(element.loss_pch_db, element.propagated_labels)
    roadm_info['actual-loss-db'] = total_loss
    return roadm_info


def remaining_margin(element: elements.Transceiver):
    """
    Returns the remaining margin value for a transceiver.

    :param element: An instance of elements.Transceiver.
    :type element: elements.elements.Transceiver
    :return: The q_margin if available, otherwise remaining_margin if available, else None.
    :rtype: Optional[float]
    """
    if element.q_margin is not None:
        return element.q_margin
    elif element.remaining_margin is not None:
        return element.remaining_margin
    return None
