****************************************
Terminate ports and measure S-parameters
****************************************

Start with the reference planes and frequency band in :doc:`eigenmode_port`.
The termination determines what returns to the device. The selected
input and output channels determine which entries of the scattering
matrix can be recovered.

.. contents:: On this page
   :local:
   :depth: 1

Terminating the feed
====================

.. _virtual-waveguide:
.. _virtualwaveguide-a-matched-termination:

Matched termination at the port
--------------------------------

A matched feed lets waves returning from the device continue along a uniform
guide into a perfectly matched layer (PML). The first two-port model uses
the domain PML for this purpose. With ``matched=True``, gprMax continues
the device-side cross-section on an auxiliary grid and terminates it in
a PML [WAN2010]_.

An internal termination is useful for antenna measurements. A closed
near-to-far-field (NTFF) surface can enclose the antenna and feed aperture
with all its faces in homogeneous air. The auxiliary guide occupies separate
grid storage, so its conductor never crosses the measurement surface. The
main-domain PML absorbs the radiated fields.

How the matched guide works
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Think of the auxiliary guide as a straight extension behind the port. A
returning wave crosses the measurement plane and travels down that
extension to its absorber. If the port has an excitation, the forward
wave starts inside the extension and enters the physical feed through the
same plane. Without an excitation the auxiliary guide acts as a load.

.. figure:: ../../images_shared/virtual_horn_geometry.png
   :alt: A horn and port inside the main grid with a closed NTFF surface, coupled to an auxiliary guide containing the modal source and absorber.
   :width: 100%

   The port plane couples the two grids. The auxiliary guide carries a launched
   wave into the horn and a returning wave towards its own PML. The NTFF rear
   face remains in air behind the physical feed.

Keep the monitor at the physical port plane. It measures the wave reflected
by the device before that wave enters the absorber, so a mismatched antenna
can still have a large S11. The extension takes memory and time to simulate
but occupies no space in the main geometry. See :ref:`eigenmode-virtual-coupling`
for the two-grid update [WAN2010]_.

How to use it
^^^^^^^^^^^^^

Place an ``EigenmodePort`` across the guided field and point ``direction``
toward the device. For an x-normal port, ``"+"`` launches toward increasing
x. The auxiliary guide extends toward decreasing x.

For ordinary FDTD volume materials, the solver takes the cross-section from
the first cell on the device side. No uniform feed length is required
behind the port. A material change in the next cell inside the device
contributes to the measured reflection. If a nearby bend or step excites
additional modes, check the result with more monitored modes or move the
reference plane farther into the straight guide.

On the FDTD main grid, the matched port can sit directly on a domain
face. Use ``"+"`` at the lower face or ``"-"`` at the upper face. Set the
main-grid PML thickness on that face to zero and omit any symmetry condition
there. The auxiliary guide has its own PML.

* In 3D, face placement supports serial and MPI CPU runs, CUDA, OpenCL and Metal.
* In 2D, all TE and TM orientations support matched ports on CPU, CUDA and Metal without MPI.
* Dispersive bulk materials at the aperture require CPU, CUDA or Metal without MPI.
* On HSG subgrids, keep the plane and adjacent Yee stencil strictly inside
  the working region.

Set ``matched=True`` and add an ``EigenmodeExcitation`` if the port should
transmit. Omit the excitation for a passive receiving port. gprMax builds
the auxiliary guide and its PML automatically.

CPU, CUDA and Metal main-grid models can continue passive SIBC walls through the
auxiliary guide in 3D and reduced 2D TE/TM. Place the port on an internal
Yee plane when it intersects SIBC edges. Keep the wall and adjacent media uniform
along propagation. If the window cuts through a ground plane, the artificial
PEC edge omits part of the lossy surface. Enlarge the window to check the
effect on attenuation and reflection. See :ref:`sibc-pml` for the wall and
host-material requirements.

A matched guide accepts a window edge on a PMC symmetry face only if all
affected electric samples lie in physical PEC or in the excluded interior
of an opaque impedance volume. A live aperture or SIBC surface sample on
that edge requires a direct port with the physical guide continued into
domain PML, or a model of the full cross-section.

The :ref:`pyramidal horn <eigenmode-horn-example>` uses this feed.
Add it after the domain, mesh, materials and horn geometry. Coordinates
are in metres and frequencies are in Hz.

.. code-block:: python

   scene.add(gprMax.EigenmodeBand(
       id="eigenmode_band", fmin=8e9, fmax=12e9, points=101,
   ))
   scene.add(gprMax.EigenmodePort(
       port=1, p1=(0.012, 0.033, 0.029), p2=(0.012, 0.057, 0.041),
       direction="+", modes=(1,), anchors="auto", matched=True,
   ))
   scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="auto"))

The physical feed starts at x = 12 mm and points toward the horn. The
example's closed NTFF box has its rear face at x = 10 mm, in air behind the
feed. The auxiliary guide uses separate grid storage, so its 30-cell
length does not need to fit into that 2 mm gap. Use the complete example for
the geometry, NTFF setup, and commands to run and plot the results.

An FDTD model with no eigenmode excitations can run when every eigenmode
port has a matched guide. It records raw modal spectra without normalized
S-parameters. With ``geometry_only=True``,
ports can be inspected without an excitation or matched guide. Combine an
``EigenmodeBand``, ``EigenmodePort``, and ``EigenmodeFieldOutput`` to export
tracked fields, as in :ref:`tracked-mode-gallery`.

.. _virtualwaveguide-arguments:

Customizing a matched port
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``matched=True`` for the default 30-cell guide. To change its length,
absorber or source clearance, pass a dictionary to the same argument.
For example, this horn feed uses a longer guide with a thicker absorber.

.. code-block:: python

   scene.add(gprMax.EigenmodePort(
       port=1, p1=(0.012, 0.033, 0.029), p2=(0.012, 0.057, 0.041),
       direction="+", modes=(1,), anchors="auto",
       matched={"length_cells": 40, "pml_cells": 16},
   ))

.. include:: _includes/virtual_waveguide_parameters.rstinc

Keep the port number on ``EigenmodePort``. You can reuse one settings
dictionary across several ports. In FDTD, cell counts
refer to the grid containing the port, along the guide axis. For a 1 mm
cell size, 30 cells mean a 30 mm auxiliary guide.

The remaining
``length_cells - pml_cells - source_clearance_cells`` cells separate the
source from the port connection. This gives 12 cells with the defaults. Increasing the
PML thickness or source clearance at fixed total length reduces this
separation. Increase the total length as needed. These constraints also
apply to passive guides.

.. _hash-command-virtual-waveguide:

Matched guides in hash files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For the default horn feed, set ``matched=true`` on the port.

.. code-block:: none

   #eigenmode_port: 1 0.012 0.033 0.029 0.012 0.057 0.041 + 1 auto matched=true

For a custom guide, add the settings to the same command.

.. code-block:: none

   #eigenmode_port: 1 0.012 0.033 0.029 0.012 0.057 0.041 + 1 auto matched=true length_cells=40 pml_cells=16

The optional settings ``length_cells``, ``pml_cells``, ``source_clearance_cells``
and ``pml_profile`` use the same defaults and constraints as the Python API.

.. _legacy-virtual-waveguide:

Legacy FDTD virtual waveguides
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. warning::

   ``gprMax.VirtualWaveguide`` and ``#virtual_waveguide`` will be removed in
   **gprMax 5.0**. FDTD still accepts these declarations and emits a
   ``FutureWarning``. DGTD rejects separate guide declarations.

In an existing FDTD model that retains a separate guide declaration, omit
``matched`` on that port. The legacy guide requires an internal Yee plane
with matching cell materials and interior Yee component IDs on both sides.
It reads component IDs at the plane and solid materials from the detached
cell. Averaging may require additional uniform cells near a discontinuity.

To migrate, remove the separate guide and enable matching on the port.
For example, replace ``VirtualWaveguide(port=1, length_cells=40)`` with
``matched={"length_cells": 40}`` on port 1. In a hash file, remove
``#virtual_waveguide: 1 40`` and append ``matched=true length_cells=40`` to
the ``#eigenmode_port`` line for port 1. This selects device-side sampling
and permits a flush cut for ordinary volume materials.

Selecting modal channels
========================

With automatic tracking, mode numbers label branches at the reference
anchor nearest the band centre. Inspect the fields at both ports to identify
the polarization or waveguide mode associated with each label. For the
circular TE11 pair, use the same polarization convention at source and
receiver as in :ref:`eigenmode-example-7`.

Coherent and quadrature excitation
----------------------------------

Add distinct ``EigenmodeExcitation`` channels with the same base waveform
and set their ``amplitude`` and ``phase_deg``. For the two orthogonal TE11 channels in a circular guide, replace the
single excitation with the following pair.

.. code-block:: python

   scene.add(gprMax.EigenmodeExcitation(
       port=1, mode=1, waveform="auto", amplitude=1, phase_deg=0,
   ))
   scene.add(gprMax.EigenmodeExcitation(
       port=1, mode=2, waveform="auto", amplitude=1, phase_deg=90,
   ))

The 90-degree relative phase produces quadrature. This is one combined
driven state, so read its active reflection outputs; it does not measure
two independent S-matrix columns. Requested polarization vectors need not
be orthogonal: use the full power matrix for their combined power rather
than summing individual squared amplitudes. See :ref:`eigenmode-results`.

Measuring a network
===================

.. _eigenmode-results:

Reading coefficients and validity
---------------------------------

A port monitor compares the simulated electric and magnetic fields with the
reference patterns for its requested modes. It reports an ``incident`` and an
``outgoing`` **coefficient** for each mode and frequency: complex numbers that
describe how much of each wave is present, including its amplitude and phase.
An S-parameter divides an outgoing coefficient by the incident coefficient of
the driven channel. For example, S11 describes reflection at the driven port,
and S21 describes the response at port 2 to a drive at port 1.

Each frequency has a **validity mask** for the quantity being measured.
For a plot of S21, start with ``coefficient_valid_S`` at port 2. For a
power-wave interpretation, use ``power_wave_valid_S``. A false entry means
the requested interpretation is unavailable at that frequency. Treat it as
a gap in the plot. A zero value with a true mask can be a measured zero.

If a frequency is missing, the table shows where to look next. A port
needs a reference field, a way to separate incoming and outgoing waves,
and enough incident signal to form a ratio. A below-cutoff mode may pass
the coefficient check while carrying no forward real power on its own.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 30 18 52

   * - Port HDF5 dataset
     - Shape
     - Meaning in plain language
   * - ``reference_basis_valid``
     - ``(M, F)``
     - We have a tracked reference pattern to compare with the measured fields. This alone does not guarantee that incoming and outgoing amounts can be separated.
   * - ``power_basis_valid``
     - ``(M, F)``
     - The reference pattern supports forward real power and can be scaled to a known power. A purely decaying reference does not pass this check.
   * - ``coefficient_valid``
     - ``(M, F)``
     - The incoming and outgoing amounts can be separated without a numerically ambiguous fit. A decaying field can still pass this check.
   * - ``power_wave_valid``
     - ``(M, F)``
     - The coefficients are usable and also pass the physical power checks, including a usable modal power matrix. They can be used in power calculations with the normalization described below.
   * - ``coefficient_valid_S``
     - ``(M, F)``
     - The coefficients needed for this S ratio are usable, and the incident signal used as its denominator is strong enough to divide by.
   * - ``power_wave_valid_S``
     - ``(M, F)``
     - The S ratio also passes the physical power checks for both the driven input and the measured output. Use this mask when interpreting reflection or transmission as power.

Near cutoff a reference field can exist even when the incoming and
outgoing components are too similar to separate. At other frequencies the
source signal can be too weak to form S. The incident floor is -60 dB
relative to the peak in its reference-normalization class. See
:ref:`eigenmode-measurement-theory` for the separation and ratio tests.

Here ``F`` is the number of output frequencies and ``M`` is the number of
monitored modes at that port. All six masks share the ``(M, F)`` shape of
``incident``, ``outgoing``, and ``S``. The mode axis follows the port's
``mode_indices`` order, and the frequency axis follows ``frequency``. Raw
spectra exist for passive-only runs, while ``S`` and its masks exist only for
a single driven channel. Multiple drives instead write ``active_S``,
``active_S_driven``, ``coefficient_valid_active_S``, and
``power_wave_valid_active_S``. Undriven entries have no active-S ratio.

Use the coefficient mask to inspect modal responses, including decaying
fields. Use the power-wave mask to select the subset that also supports a
physical power interpretation:

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("straight_waveguide.h5", "r") as output:
       port = output["eigenmode_ports/port2"]
       frequency = port["frequency"][...]
       s21 = port["S"][0]  # first entry in this port's monitored mode list
       coefficient_mask = port["coefficient_valid_S"][0].astype(bool)
       power_mask = port["power_wave_valid_S"][0].astype(bool)
       coefficient_frequency = frequency[coefficient_mask]
       coefficient_db = 20 * np.log10(np.abs(s21[coefficient_mask]))
       power_wave_frequency = frequency[power_mask]
       power_wave_db = 20 * np.log10(np.abs(s21[power_mask]))

The CSV contains one row per frequency and destination channel, with complex
S, magnitude, dB magnitude, phase, ``coefficient_magnitude_squared``,
``coefficient_valid``, and ``power_wave_valid``. CSV masks refer to the ratio
in that row. The active-S CSV uses these same two mask column names.

For an orthogonal, power-normalized set of propagating modes, a coefficient's
magnitude squared gives its power, and an S-parameter's magnitude squared
gives the corresponding power ratio. With non-orthogonal modes, the modes
also contribute power through their interaction: use ``power_matrix`` and
keep these cross terms instead of adding individual squared magnitudes.
``electric_cross_power_matrix`` additionally describes the total-field power
in lossy ports. Both matrices have shape ``(F, M, M)``;
``power_matrix_valid`` and ``condition_number`` have shape ``(F,)``.
``condition_number`` describes how sensitive the coefficient fit is to small
numerical changes; a large value indicates a more difficult separation.
Invalid ratios remain in the frequency array as NaNs.

Check convergence separately by changing the mesh, recording time, port
placement or anchor spacing and comparing the same valid frequency bins.

Reading lossy and near-cutoff results
-------------------------------------

With gprMax's sign convention, a passive forward lossy mode has negative
``Im(n_eff)``. Its field amplitude decays with propagation. Do not change
the sign or take an absolute value to make it resemble a different solver's
display convention; compare attenuation and power in physical directions.
See :ref:`eigenmode-conventions` for the definitions.

Near cutoff, incoming and outgoing patterns can become difficult to
separate. Below cutoff, a meaningful field coefficient need not represent
transported real power. Check masks and conditioning, move bins away from
the exact singularity, and refine anchors. Neither more frequency bins nor
a finite output number certifies accuracy.

Complete matrices with EigenmodeStudy
-------------------------------------

An S-parameter matrix describes how waves entering a device produce waves
leaving it. A **channel** is one ``(port, mode)`` pair: the port identifies a
cross-section, and the mode identifies a particular field pattern at that
cross-section. A port with two monitored modes contributes two channels.
The complete matrix includes reflection, transmission, and conversion between
all declared channels.

Why one excitation gives one column
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Drive port 1 and read the outgoing waves at ports 1 and 2 to obtain
S11 (reflection) and S21 (transmission). Drive port 2 in a second case
to obtain S12 and S22. The first index gives the receiving channel and
the second gives the driven channel.

.. list-table:: Two independent excitations for a two-channel matrix
   :class: api-parameters
   :header-rows: 1
   :widths: 25 40 35

   * - FDTD case
     - Waves observed at both ports
     - Matrix entries determined
   * - Drive port 1, mode 1
     - Reflection back to port 1; transmission to port 2
     - First column: S11 and S21
   * - Drive port 2, mode 1
     - Transmission to port 1; reflection back to port 2
     - Second column: S12 and S22

A broadband pulse gives a column at many frequencies in one run. More
output frequencies sample that column more finely. More anchors improve
the port fields used to measure it. To obtain another column, change the
driven channel. Driving two channels together gives the response to that
combination, which is useful for active reflection or array radiation.

What the study runs and reuses
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``EigenmodeStudy`` manages these independent FDTD cases and assembles their
results. Keep the device geometry, materials, ports, and reference planes
fixed, and schedule each declared ``(port, mode)`` channel once. The study:

1. Builds the geometry, solves the modal anchor fields for the ports, and
   runs the first excitation through time.
2. Moves the scene's one excitation object to the next scheduled port and
   mode, preparing its waveform injection from the cached modal fields.
3. Clears the electric and magnetic fields, PML absorbing-boundary histories,
   and port DFT accumulators before advancing the next case through time.
   Responses from different cases therefore do not overlap.
4. Collects incoming and outgoing waves at every monitored channel and
   assembles an S matrix at each requested frequency.

Geometry and modal solves are reused, but each excitation still requires its
own time-domain simulation. Reusing the modal basis avoids repeating the
cross-section eigenmode calculations for an unchanged device.

A wave can also enter at a nominally passive port, for example after a
reflection from an absorber. The study uses the incident waves it actually
measures in each case. It marks a frequency invalid if the cases do not
provide enough independent information there. The incident matrix,
conditioning test and relation to reciprocity are in
:ref:`eigenmode-measurement-theory`.

Python example: excite each port in turn
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After constructing a ``scene`` with geometry, materials, an ``EigenmodeBand``,
and ports 1 and 2 each declaring ``modes=(1,)``, add the following. The scene
must not already contain another ``EigenmodeExcitation``. Example 4 below
provides the complete runnable geometry and script.

.. code-block:: python

   import gprMax

   excitation = gprMax.EigenmodeExcitation(port=1, mode=1, waveform="auto")
   scene.add(excitation)

   cases = [
       gprMax.StudyCase(
           "drive_port_1",
           [gprMax.ObjectState(excitation, port=1, mode=1)],
       ),
       gprMax.StudyCase(
           "drive_port_2",
           [gprMax.ObjectState(excitation, port=2, mode=1)],
       ),
   ]
   study = gprMax.EigenmodeStudy(cases)
   gprMax.run(scenes=[scene], study=study, outputfile="two_port")

``StudyCase`` names one run. Its ``ObjectState`` selects the ``port`` and
``mode`` of the same ``excitation`` object for that run; it does not add a
second simultaneous source. Here one call to ``gprMax.run`` performs two
FDTD cases and writes the aggregate ``two_port_study.h5``.

More modes mean more channels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If both ports instead declare ``modes=(1, 2)``, the four channels are
``(1, 1)``, ``(1, 2)``, ``(2, 1)``, and ``(2, 2)``. Replace the two-case
schedule above with one case for each pair:

.. code-block:: python

   channels = [(1, 1), (1, 2), (2, 1), (2, 2)]
   cases = [
       gprMax.StudyCase(
           f"drive_port_{port}_mode_{mode}",
           [gprMax.ObjectState(excitation, port=port, mode=mode)],
       )
       for port, mode in channels
   ]
   study = gprMax.EigenmodeStudy(cases)

Pass this study to ``gprMax.run`` as above. Four FDTD cases produce a
4 by 4 matrix, with 16 entries at each frequency. For example, the case
driving port 1's mode 1 measures reflection into both modes of port 1 and
transmission into both modes of port 2. Driving port 1's mode 2 is a separate
case because its field pattern is a different input. With ``C`` declared
channels and ``F`` DFT frequencies, the study schedules ``C`` cases and
returns an array of shape ``(F, C, C)``. Include every declared channel exactly
once; the study checks the schedule before running it. At a given frequency,
use the validity masks below to distinguish usable coefficients from entries
that support a propagating-power interpretation.

Reading the assembled matrix
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``study.result`` is an ``EigenmodeStudyResult``. Its ``s``,
``coefficient_valid_s``, and ``power_wave_valid_s`` arrays use
``(frequency, output_channel, input_channel)`` order. ``channel_ports`` and
``channel_modes`` identify the channels. The aggregate
``<output>_study.h5`` stores ``S``, ``coefficient_valid_S``,
``power_wave_valid_S``, measured ``incident_matrix`` and ``outgoing_matrix``,
``coefficient_valid_wave_matrix``, ``power_wave_valid_matrix``, and the
de-embedding diagnostics. Load it later with
``gprMax.EigenmodeStudyResult.from_hdf5(path)``. The Python wave-mask attributes
have the same names as their datasets.

Use the channel metadata to look up the output row and input column. After
the two-port run, for example:

.. code-block:: python

   result = study.result
   channels = list(zip(result.channel_ports, result.channel_modes))
   left = channels.index((1, 1))
   right = channels.index((2, 1))

   s11 = result.s[:, left, left]    # reflection for excitation from the left
   s21 = result.s[:, right, left]   # transmission from left to right
   s12 = result.s[:, left, right]   # transmission from right to left
   s22 = result.s[:, right, right]  # reflection for excitation from the right
   valid_s21 = result.power_wave_valid_s[:, right, left]
   frequency = result.frequency[valid_s21]
   usable_s21 = s21[valid_s21]

The same lookup works with multiple modes: a channel is always a port/mode
pair, and the array indices are zero-based even though port and mode numbers
are one-based. ``s`` contains complex amplitude ratios, including phase;
use the coefficient mask instead when inspecting generalized below-cutoff
responses rather than propagating power waves.

Each case stores ``study/eigenmode_response/S_column`` with
``coefficient_valid_S_column`` and ``power_wave_valid_S_column``. Its measured
``incident`` and ``outgoing`` arrays use ``coefficient_valid_wave`` and
``power_wave_valid``. These case arrays have shape ``(F, C)`` for ``C`` channels.
Restart with ``gprMax.run(..., study=study, i=N)``; a compatible aggregate
retains already completed cases.

Hash command: #study
^^^^^^^^^^^^^^^^^^^^

Supply the independent excitation cases in a CSV file:

.. code-block:: none

   #study: eigenmode cases.csv

For a two-port model with one monitored mode per port, ``cases.csv`` contains:

.. code-block:: text

   case_id,object_id,port,mode
   drive_port_1,eigenmode_excitation_1,1,1
   drive_port_2,eigenmode_excitation_1,2,1

``eigenmode_excitation_1`` identifies the scene's single excitation object.
Each row selects one input channel. See :doc:`input_hash_cmds` for the full
study-command syntax.


The modal projection, full power matrices, and measured-excitation matrix
solve are derived in :ref:`eigenmode-measurement-theory`.
