.. _excel:

*****************************
Excel (XLS, XLSX) input files
*****************************

``gnpy-transmission-example`` gives the possibility to use an excel input file instead of a json file. The program then will generate the corresponding json file for you.

The file named 'meshTopologyExampleV2.xls' is an example.

In order to work the excel file MUST contain at least 2 sheets:

- `Nodes`
- `Links`

(In progress) The File MAY contain additional sheets:

- `Eqpt`
- `Service`
- `Roadms`

.. _excel-nodes-sheet:

`Nodes` sheet
=============

`Nodes` sheet contains nine columns.
Each line represents a 'node' (`ROADM` site or an in line amplifier site `ILA` or a `Fused`)::

  City (Mandatory) ; State ; Country ; Region ; Latitude ; Longitude ; Type

- **City** is used for the name of a node of the graph. It accepts letters, numbers,underscore,dash, blank... (not exhaustive). The user may want to avoid commas for future CSV exports.

   **City name MUST be unique** 

- **Type** is not mandatory. 

  - If not filled, or if the value is not one of "ROADM", "FUSED" or "ILA", the node is
    considered as an "ILA".
  - An "ILA" or "FUSED" node MUST have exactly two distinct neighbors (parallel links to the
    same neighbor count as one). Otherwise the conversion fails with an error. Nodes with
    any other number of neighbors, for example a junction between three sites, must be
    declared explicitly as "ROADM".

- *State*, *Country*, *Region* are not mandatory.
  "Region" is a holdover from the CORONET topology reference file `CORONET_Global_Topology.xlsx <gnpy/example-data/CORONET_Global_Topology.xlsx>`_. CORONET separates its network into geographical regions (Europe, Asia, Continental US.) This information is not used by gnpy.

- *Longitude*, *Latitude* are not mandatory. If filled they should contain numbers.

- **Booster_restriction** and **Preamp_restriction** are not mandatory.
  If used, they must contain one or several amplifier type_variety names separated by ' | '. This information is used to restrict types of amplifiers used in a ROADM node during autodesign. If a ROADM booster or preamp is already specified in the Eqpt sheet , the field is ignored. The field is also ignored if the node is not a ROADM node.

**There MUST NOT be empty line(s) between two nodes lines**


.. _excel-links-sheet:

Links sheet
===========

Links sheet must contain sixteen columns::

                   <--           east cable from a to z                                   --> <--                  west from z to a                                 -->
   NodeA ; NodeZ ; Distance km ; Fiber type ; Lineic att ; Con_in ; Con_out ; PMD ; Cable Id ; Distance km ; Fiber type ; Lineic att ; Con_in ; Con_out ; PMD ; Cable Id


`Links` sheet MUST contain all links between nodes defined in Nodes sheet.
Each line represents a 'bidir link' between two nodes. The two directions are represented on a single line
with "east cable from a to z" fields and "west from z to a" fields. Values for 'a to z' may be different from
values from 'z to a'.

Since both directions of a bidirectional ``a-z`` link are described on the
same line, the reverse direction must not be added as a separate row to
represent the same physical link.

Several rows with the same pair of endpoints are allowed. Each row represents
a distinct parallel bidirectional link. The links are distinguished by their
row and, when provided, by their ``Cable Id`` values.


Parameters for "east cable from a to z" and "west from z to a" are detailed in 2x7 columns. If not filled, "west from z to a" is copied from "east cable from a to z".

For example, a line filled with::

  node6 ; node3 ; 80 ; SSMF ; 0.2 ; 0.5 ; 0.5 ; 0.1 ; cableB ;  ;  ; 0.21 ; 0.2 ;  ;  ;  

will generate a unidir fiber span from node6 to node3 with::
 
  [node6 node3 80 SSMF 0.2 0.5 0.5 0.1 cableB] 

and a fiber span from node3 to node6::

 [node6 node3 80 SSMF 0.21 0.2 0.5 0.1 cableB] attributes. 

- **NodeA** and **NodeZ** are Mandatory. 
  They are the two endpoints of the link. They MUST contain a node name from the **City** names listed in Nodes sheet.

- **Distance km** is not mandatory. 
  It is the link length.

  - If filled it MUST contain numbers. If empty it is replaced by a default "80" km value. 
  - If value is below 150 km, it is considered as a single (bidirectional) fiber span.
  - If value is over 150 km or if the loss is greater than 28 dB, the autodesign program
    will automatically split the span with "_1","_2", ... trailing strings in names.
    Splitting threshold can be tuned in ["Span"]["max_length"] and ["Span"]["max_loss"] in
    equipment library.

- **Fiber type** is not mandatory. 

  If filled it must contain types listed in `eqpt_config.json <gnpy/example-data/eqpt_config.json>`_ in "Fiber" list "type_variety".
  If not filled it takes "SSMF" as default value.

- **Lineic att** is not mandatory.

  It is the lineic attenuation expressed in dB/km.
  If filled it must contain positive numbers.
  If not filled it takes "0.2" dB/km value

- **Con_in**, **Con_out** are not mandatory.

  They are the connector loss in dB at ingress and egress of the fiber spans.
  If filled they must contain positive numbers.
  If not filled they take "0.5" dB default value.

- **PMD** is not mandatory.

  It is the PMD value of the link in ps.
  If filled they must contain positive numbers.
  If not filled, it takes "0.1" ps value.

- **Cable Id** is not mandatory.
  If filled they must contain strings with the same constraint as "City" names. Its value is used to differenate links having the same end points. In this case different Id should be used. Cable Ids are not meant to be unique in general.


.. _excel-equipment-sheet:

Eqpt sheet 
==========

The equipment sheet (named "Eqpt") is optional.
If provided, it specifies types of boosters and preamplifiers for all ROADM degrees of all ROADM nodes, and for all ILA nodes.

This sheet contains twelve columns::

                   <--           east cable from a to z                  --> <--        west from z to a                          -->
  Node A ; Node Z ; amp type ; att_in ; amp gain ; tilt ; att_out ; delta_p ; amp type ; att_in ; amp gain ; tilt ; att_out ; delta_p

If the sheet is present, it MUST have as many lines as there are egress directions of ROADMs defined in Links Sheet, and all ILAs.

For example, consider the following list of links (A, B and C being a ROADM and amp# ILAs):

::

  A    - amp1
  amp1 - amp2
  Amp2 - B
  A    - amp3
  amp3 - C

then Eqpt sheet should contain:
  - one line for each ILAs: amp1, amp2, amp3 
  - one line for each one-degree ROADM (B and C in this example)
  - two lines for each two-degree ROADM (just the ROADM A)

::

  A    - amp1
  amp1 - amp2
  Amp2 - B
  A    - amp3
  amp3 - C
  B    - amp2
  C    - amp3


In case you already have filled Nodes and Links sheets `create_eqpt_sheet.py <gnpy/example-data/create_eqpt_sheet.py>`_  can be used to automatically create a template for the mandatory entries of the list.

.. code-block:: shell

    $ cd $(gnpy-example-data)
    $ python create_eqpt_sheet.py meshTopologyExampleV2.xls

This generates a text file meshTopologyExampleV2_eqt_sheet.txt  whose content can be directly copied into the Eqt sheet of the excel file. The user then can fill the values in the rest of the columns.


- **Node A** is mandatory. It is the name of the node (as listed in Nodes sheet).
  If Node A is a 'ROADM' (Type attribute in sheet Node), its number of occurence must be equal to its degree.
  For an ILA, each equipment definition must correspond to a different parallel link pair. Defining several equipment entries
  with the same ILA and the same pair is invalid.

- **Node Z** is mandatory. It is the egress direction from the *Node A* site. Multiple parallel links between the same ``Node A`` and ``Node Z`` are
  supported. In this case, equipment definitions are matched with the corresponding links according to their row order. When several equipment definitions use
  the same endpoints, their order in the ``Eqpt`` sheet must correspond to the order of the parallel links in the ``Links`` sheet.

- **amp type** is not mandatory. 
  If filled it must contain types listed in the equipment librairie like in the example `eqpt_config.json <gnpy/example-data/eqpt_config.json>`_ in "Edfa" list "type_variety".
  If not filled it takes "std_medium_gain" as default value.
  If filled with fused, a fused element with 0.0 dB loss will be placed instead of an amplifier. This might be used to avoid booster amplifier on a ROADM direction.

- **amp_gain** is not mandatory. It is the value to be set on the amplifier (in dB).
  If not filled, it will be determined with design rules in the convert.py file.
  If filled, it must contain positive numbers.

- **att_in** and **att_out** are not mandatory. They are the value of the attenuator at input and output of amplifier (in dB).
  If filled they must contain positive numbers.

- **tilt**, in dB, is not mandatory. It is the target gain tilt over the full amplfifier bandwidth and is defined with regard to wavelength, i.e. negative tilt means lower gain
  for higher wavelengths (lower frequencies). If not filled, the default value is 0.

- **delta_p**, in dB,  is not mandatory. If filled it is used to set the output target power per channel at the output of the amplifier, if power_mode is True. The output power is then set to power_dbm + delta_power.


.. _excel-roadms-sheet:

Roadms sheet 
============

The ROADM sheet (named "Roadms") is optional.
If provided, it can be used to specify:

  - per channel power target on a specific ROADM degree (*per_degree_pch_out_db*),
  - ROADM type variety,
  - impairment ID (identifier) on a particular ROADM path (from degree - to degree).

This sheet contains six columns:

  Node A ; Node Z ; per degree target power (dBm) ; type_variety ; from degrees ; from degree to degree impairment id

- **Node A** is mandatory. Name of the ROADM node (as listed in Nodes sheet).
  Must be a 'ROADM' (Type attribute in Node sheet), its number of occurence may be equal to its degree.

- **Node Z** is mandatory. Egress direction from the *Node A* ROADM site. Multiple parallel links between the same
  ``Node A`` and ``Node Z`` are supported. ROADM degree definitions are matched with the corresponding links
  according to their row order.
  For parallel links, the generated JSON topology contains a degree association
  between the corresponding ROADM degrees. This association allows the two
  directions of the same parallel link pair to be identified during network
  processing.


- **per degree target power (dBm)** (optional). 
  If filled it must contain a value in dBm corresponding to :ref:`per_degree_pch_out_db<roadm_json_instance>` on the **Node Z** degree.
  Defaults to equipment library value if not filled.

- **type_variety** (optional). Must be the same for all ROADM entries if filled,
  and defined in the :ref:`equipment library<roadm>`. Defaults to 'default' if not filled.

- **from degrees** (optional): List of Node names separated by ' | '. Names must be present in Node sheet.
  Together with Node Z, they define a list of internal path in ROADM for which the impairment ID applies

- **from degree to degree impairment id** (optional):List of impairment IDs separated by ' | '. Must be filled
  if **from degrees** is defined.
  The impairment ID must be defined in the equipment library and be of "express" type.

(in progress)

Parallel links
==============

Several bidirectional links may be defined between the same two nodes.

Each row in the ``Links`` sheet represents one bidirectional link, including
its east and west directions. Therefore, two rows with the same endpoints
represent two distinct parallel bidirectional links, not the two directions of
a single link.

For example::

    NodeA ; NodeZ ; ... ; Cable-A ; ...
    NodeA ; NodeZ ; ... ; Cable-B ; ...

The converter assigns an internal pair identifier to each parallel link. The
identifier is propagated to the related equipment, ROADM degrees, fibers and
duplicated ILA or FUSED nodes.

When ``Eqpt`` or ``Roadms`` entries are provided for parallel links, entries
with identical endpoints are matched to links according to their row order.
The order of the entries must therefore be consistent between the relevant
sheets.

The converter rejects inconsistent configurations, such as:

- different numbers of links on the two sides of an ILA or FUSED node;
- more equipment definitions than corresponding links;
- duplicate equipment definitions for the same ILA and pair;
- ROADM definitions referencing unknown nodes or degrees;
- ILA or FUSED nodes that do not have exactly two distinct neighbors.

Rows describing the same pair of nodes in opposite orientations (A -> Z and Z -> A) are
considered as parallel links. The first row of the pair defines the reference direction;
the other rows are re-oriented (east and west values are swapped) and a message is logged.

.. _excel-service-sheet:

Service sheet 
=============

Service sheet is optional. It lists the services for which path and feasibility must be computed with ``gnpy-path-request``.

Service sheet must contain 11 columns::  

   route id ; Source ; Destination ; TRX type ; Mode ; System: spacing ; System: input power (dBm) ; System: nb of channels ;  routing: disjoint from ; routing: path ; routing: is loose?

- **route id** is mandatory. It must be unique. It is the identifier of the request. It can be an integer or a string (do not  use blank or dash or coma)

- **Source** is mandatory. It is the name of the source node (as listed in Nodes sheet). Source MUST be a ROADM node. (TODO: relax this and accept trx entries)

- **Destination** is mandatory. It is the name of the destination node (as listed in Nodes sheet). Source MUST be a ROADM node. (TODO: relax this and accept trx entries)

- **TRX type** is mandatory. It is the variety type of the transceiver to be used for the propagation simulation. These modes MUST be defined in the equipment library. The format of the mode is used as the name of the mode. (TODO: maybe add another  mode id on Transceiver library ?). In particular the mode selection defines the channel baudrate to be used for the propagation simulation.

- **mode** is optional. If not specified, the program will search for the mode of the defined transponder with the highest baudrate fitting within the spacing value. 

- **System: spacing** is mandatory. Spacing is the channel spacing defined in GHz difined for the feasibility propagation simulation, assuming system full load.

- **System: input power (dBm) ; System: nb of channels** are optional input defining the system parameters for the propagation simulation.

  - input power is the channel optical input power in dBm
  - nb of channels is the number of channels to be used for the simulation.

- **routing: disjoint from ; routing: path ; routing: is loose?** are optional.

  - disjoint from: identifies the requests from which this request must be disjoint. If filled it must contain request ids separated by ' | ' 
  - path: is the set of ROADM nodes that must be used by the path. It must contain the list of ROADM names that the path must cross. TODO : only ROADM nodes are accepted in this release. Relax this with any type of nodes. If filled it must contain ROADM ids separated by ' | '. Exact names are required. 
  - is loose?  'no' value means that the list of nodes should be strictly followed, while any other value means that the constraint may be relaxed if the node is not reachable. 

- **path bandwidth** is mandatory. It is the amount of capacity required between source and destination in Gbit/s. Value should be positive (non zero). It is used to compute the amount of required spectrum for the service.  
