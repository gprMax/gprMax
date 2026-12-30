**************
Antenna models
**************

Compare FDTD and :doc:`standalone DGTD <DGTD>` for a
:ref:`wire dipole <example-wire-dipole>`, a :ref:`MALA bowtie <example-bowtie>`
and three positions of a :ref:`GSSI B-scan <example-gssi-bscan>`.
The standalone meshes fit the antenna conductors and, in the B-scan,
the soil surface and buried cylinder. A separate B-scan comparison uses
:doc:`DGTD subgrids <DGTD_subgrid>` around the two bowties and keeps the
cylinder and surrounding soil on the Yee grid.

.. _example-wire-dipole:

Wire dipole antenna model
=========================

:download:`antenna_wire_dipole_fs.in <../../examples/antennas/wire_dipole/antenna_wire_dipole_fs.in>`
and
:download:`antenna_wire_dipole_fs.py <../../examples/antennas/wire_dipole/antenna_wire_dipole_fs.py>`
are equivalent hash-command and Python API models of a half-wavelength wire
dipole in free space. The balanced antenna is 150 mm long and has a one-cell,
1 mm gap between its PEC arms.

.. literalinclude:: ../../examples/antennas/wire_dipole/antenna_wire_dipole_fs.in
    :language: none
    :linenos:

The antenna is excited by a one-cell, 50 Ohm resistive voltage source whose
optional ID names the automatic output port ``feed``. gprMax samples the total
gap voltage during the solve and, after the
time loop, directly calculates the complex reflection coefficient, input
impedance, and input admittance. The effective Yee-edge gap capacitance and
background conductance are removed from the reported terminal quantities.
Users do not need to reconstruct S11 from voltage and current histories.

The Gaussian waveform has a nominal frequency of 1 GHz. The 60 ns time window
provides a native FFT-bin spacing of approximately 16.7 MHz. The default
voltage-source port spectrum is limited by the model's lambda/10 mesh criterion and
also carries per-frequency validity masks based on source bandwidth and the
terminal reconstruction. These masks should be applied when plotting.

Results
-------

The model HDF5 file contains the authoritative arrays directly under
``/ports/feed``. They can be plotted without recalculating them:

.. code-block:: console

    python -m gprMax.toolboxes.Plotting.plot_port \
        examples/antennas/wire_dipole/antenna_wire_dipole_fs.h5 \
        --port feed --fmin 0.5e9 --fmax 1.5e9 --tmax 10e-9 --save

The ``--port`` option may be omitted when the file contains exactly one port.
For direct access:

.. code-block:: python

    import h5py
    import numpy as np

    with h5py.File("antenna_wire_dipole_fs.h5", "r") as output:
        port = output["ports/feed"]
        frequency = port["frequency"][...]
        s11 = port["S11"][...]
        zin = port["Zin"][...]
        valid = port["valid_S11"][...].astype(bool)

    s11_db = 20 * np.log10(np.abs(s11[valid]))

The saved filenames include the full port path. This prevents a second port in
the same model from overwriting the first port's figures.

.. _antenna_wire_dipole_fs_port_signals:

.. figure:: ../../images_shared/antenna_wire_dipole_fs_ports_feed_signals.png
    :width: 700px

    Available voltage histories and spectra. No current panel is created because a resistive voltage-source port does not require or store a current history.

.. _antenna_wire_dipole_fs_port_params:

.. figure:: ../../images_shared/antenna_wire_dipole_fs_ports_feed_parameters.png
    :width: 700px

    Stored S11, input impedance, and input admittance for the voltage-source port.

.. figure:: ../../images_shared/antenna_wire_dipole_fs_ports_feed_validity.png
    :width: 700px

    Frequency-validity masks and the source-band and mesh-resolution diagnostics from which they are constructed.

For a thin centre-fed dipole, first resonance normally occurs when its length
is approximately :math:`0.47\lambda` to :math:`0.48\lambda`, depending on wire
radius [BAL2005]_. A half-wave dipole has a theoretical impedance near
:math:`73+j42.5~\Omega`; shortening it to resonance removes most of that input
reactance. This model gives its first resonance at approximately 950 MHz, with
:math:`Z_\mathrm{in}\approx72.8+j1.8~\Omega`. The numerical resonance and
impedance should be interpreted with a grid-convergence study because an FDTD
edge has a mesh-dependent effective radius.

Radiation pattern, directivity, and gain
----------------------------------------

:download:`antenna_wire_dipole_pattern.in <../../examples/antennas/wire_dipole/antenna_wire_dipole_pattern.in>`
extends the same one-cell voltage-port feed to a complete antenna-pattern
calculation using the traditional hash-command input. An equivalent
:download:`Python API model <../../examples/antennas/wire_dipole/antenna_wire_dipole_pattern.py>`
is provided for users who want to generate or modify the angular requests
programmatically. The domain is enlarged to give the integration surface more
clearance from the PML. The companion
:download:`plot_wire_dipole_pattern.py <../../examples/antennas/wire_dipole/plot_wire_dipole_pattern.py>`
reads the persisted antenna quantities without repeating the NTFF
calculation.

.. literalinclude:: ../../examples/antennas/wire_dipole/antenna_wire_dipole_pattern.in
    :language: none
    :linenos:

The ``NTFFSurface`` encloses the complete dipole and feed. The rectangular-
window ``NTFFFrequencyTransform`` accumulates conventional equivalent-current
surface phasors at 950 MHz. ``NTFFAntennaPorts`` associates the transform with
the physical ``feed`` port; this association supplies accepted and incident
power for gain, realized gain, and efficiency. Every physical port in a
multiport antenna must be listed, including ports whose source amplitude is
zero.

``NTFFFarFieldArray`` stores a full-sphere grid with a five-degree angular
step. Directivity is normalised by total radiated power, gain additionally
includes radiation efficiency, and realized gain additionally includes port
mismatch. The definitions and HDF5 datasets are given in
:ref:`output-ntff`.

Run and plot the example using:

.. code-block:: console

    python -m gprMax examples/antennas/wire_dipole/antenna_wire_dipole_pattern.in -gpu 0
    python examples/antennas/wire_dipole/plot_wire_dipole_pattern.py

Omit ``-gpu 0`` for a CPU simulation. The plot combines a principal-plane
cut with a 3-D realized-gain surface. Its radial coordinate is clipped to a
30 dB dynamic range while colour retains the absolute realized gain in dBi.

.. _antenna-wire-dipole-pattern:

.. figure:: ../../images_shared/antenna_wire_dipole_pattern.png
    :width: 760px

    Directivity, gain, and realized gain of the PEC wire dipole at 950 MHz,
    with the corresponding three-dimensional realized-gain pattern.

The calculated peak directivity is 2.14 dBi, close to the theoretical 2.15
dBi of a thin half-wave dipole. Because the antenna materials are lossless,
the radiation efficiency is approximately 100%. The 50 Ohm feed has a 96.6%
mismatch efficiency at 950 MHz, giving a peak realized gain of 1.99 dBi and a
total efficiency of 96.6%. These values are frequency-specific and should be
checked for mesh, domain, surface-position, and time-window convergence.

Transmission-line alternative
-----------------------------

:download:`antenna_wire_dipole_transmission_line.py <../../examples/antennas/wire_dipole/antenna_wire_dipole_transmission_line.py>`
retains the one-dimensional transmission-line feed for studies that need its
explicit incident and total voltage/current histories or the independent
current-wave terminal checks. The transmission line also stores its own
authoritative S11, Zin, and Yin datasets for direct HDF5 access.

Comparing the wire dipole with standalone DGTD
----------------------------------------------

The :download:`standalone DGTD model <../../examples/antennas/wire_dipole/antenna_wire_dipole_dgtd.py>`
keeps the original dimensions, pulse, 10 mm PML and observation windows.
The Yee grid uses its default HORIPML and DGTD uses a uniaxial PML.
The gap starts at the centre and extends 1 mm along +z, leaving 75 mm and
74 mm of PEC. The Yee edge has no explicit radius. DGTD uses a 0.23 mm
radius, the approximate effective radius of a wire on a 1 mm Yee grid
(`Taniguchi et al. <https://doi.org/10.1541/ieejpes.128.263>`_).
DGTD averages the axial electric field over the vacuum gap between the
wire faces. FDTD measures one edge voltage and corrects its discrete gap
admittance.

Two magnetic symmetry planes through the wire reduce the DGTD domain to
one quadrant. Each quadrant sees the same voltage and a quarter of the
total current. For this reason the DGTD voltage source uses 200 Ω and
the transmission line uses 292 Ω. Divide the stored DGTD impedance by
four to recover the full antenna impedance. The reflection coefficient
needs no scaling. The NTFF transform completes the surface and accounts
for all four images when computing gain.

Run the 60 ns voltage-source model from the repository root with

.. code-block:: console

    python examples/antennas/wire_dipole/antenna_wire_dipole_dgtd.py --case fs --mesh graded --gpu 0

Use ``--case pattern`` for the 40 ns radiation example or ``--case tl`` for
the 10 ns line. Omit ``--gpu 0`` for CPU. Each case accepts three mesh options.

* ``yee`` runs the original 1 mm FDTD model.
* ``baseline`` uses automatic Gmsh sizing with targets of 1.2–8 mm.
  Gmsh can create smaller elements to fit the wire.
* ``graded`` uses :download:`a separate mesh generator <../../examples/antennas/wire_dipole/graded_wire_mesh.py>`.
  Twelve facets follow the wire circumference. The first radial interval
  is 0.24 mm wide. Farther out, larger elements meet the square NTFF and
  PML boundaries. The axial spacing increases from 1 mm at the gap and
  wire tips to about 7.4 mm along the arms.

Both DGTD meshes use P1 fields and linear tetrahedra. In the 60 ns
model the baseline mesh has 6,000 tetrahedra and the graded mesh has
7,254. The mean cross-sectional area of the faceted arms increases
from 64.2% to 95.5% of the nominal circular area.

.. figure:: ../../images_shared/antenna_wire_dipole_comparison.png
    :width: 840px

    Voltage-source reflection and input resistance, transmission-line
    reflection and absolute realized gain at 950 MHz. The markers on
    the transmission-line plot show the original frequency samples.

The impedance and reflection columns below use the 60 ns voltage-source
record at the FFT bin nearest 950 MHz. The radiation columns use the
separate 40 ns run at exactly 950 MHz, with peaks taken over all 2,664
requested directions.

.. list-table::
    :header-rows: 1

    * - Mesh
      - Input impedance (Ω)
      - :math:`|S_{11}|` (dB)
      - Peak directivity (dBi)
      - Peak realized gain (dBi)
      - Radiation efficiency
    * - FDTD
      - 72.79 + j1.84
      - −14.60
      - 2.139
      - 1.988
      - 99.99%
    * - DGTD baseline
      - 96.01 + j13.13
      - −9.73
      - 2.145
      - 1.466
      - 92.39%
    * - DGTD graded
      - 82.40 − j6.15
      - −12.08
      - 2.136
      - 1.729
      - 95.03%

Changing the DGTD mesh shifts peak directivity by only 0.009 dB but
changes reflection by 2.36 dB. The graded result remains 2.52 dB above
the FDTD reflection and 0.26 dB below its realized gain. The larger
pattern model gives a graded input impedance of 74.81 − j6.22 Ω at
the nearest bin. The impedance still depends on the mesh and domain.
These two meshes change both the conductor fit and the surrounding
elements, so this comparison does not establish impedance convergence.

The :download:`comparison script <../../examples/antennas/wire_dipole/compare_wire_dipole.py>`
reads the stored voltage-wave spectra and the 950 MHz full-sphere pattern.
The :download:`reproduction instructions <../../examples/antennas/wire_dipole/README.rst>`
cover all nine runs and how to redraw the figure from the
:download:`voltage-source spectra <../../examples/antennas/wire_dipole/results/fs.csv>`,
:download:`line spectra <../../examples/antennas/wire_dipole/results/tl.csv>`
and :download:`full-sphere samples <../../examples/antennas/wire_dipole/results/pattern.csv>`.
The :download:`run summary <../../examples/antennas/wire_dipole/results/summary.json>`
includes the actual time steps and frequency bins.

The transmission-line example uses the same positive 1 V Gaussian pulse
in both solvers. In FDTD the incident wave travels five line cells before
reaching the gap. Its recorded peak is about 17 ps later than in DGTD,
which specifies the incident voltage directly at the gap. The 10 ns
record gives roughly 100 MHz between bins. At the bin nearest 1 GHz,
:math:`|S_{11}|` for the 73 Ω line is −9.77 dB in FDTD and −11.14 dB
on the graded DGTD mesh.
The 950 MHz point falls between line samples.


.. _example-bowtie:

Bowtie antenna model
====================

:download:`antenna_like_MALA_1200_fs.py <../../examples/gpr/antennas/antenna_like_MALA_1200_fs.py>`

This free-space example uses the built-in model of an antenna similar to
a MALA 1.2 GHz antenna. It includes the two bowties, their shield and
absorber, the circuit board and the plastic skid. These parts influence
the near field and the coupling between the transmitter and receiver.

.. literalinclude:: ../../examples/gpr/antennas/antenna_like_MALA_1200_fs.py
    :language: python
    :linenos:

.. figure:: ../../images_shared/antenna_like_MALA_1200.png
    :width: 600 px

    FDTD geometry mesh showing an antenna model similar to a MALA 1.2GHz antenna (skid removed for illustrative purposes).

The arguments to ``antenna_like_MALA_1200`` place the centre of the
underside of the skid at (132, 95, 100) mm on a 1 mm Yee grid.
The model uses a Gaussian waveform with a nominal frequency of 0.978 GHz
and a 1000 Ω source resistance. Both solvers use
`Craig Warren's antenna model <https://doi.org/10.1190/1.3548506>`_
from ``gprMax/toolboxes/GPRAntennaModels/MALA.py``
(`CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`_).

Results
-------

The original FDTD example records a single receiver in the gap of the
receiving bowtie. Plot its electric field with

.. code-block:: none

    python -m gprMax.toolboxes.Plotting.plot_Ascan examples/gpr/antennas/antenna_like_MALA_1200_fs.h5 --outputs Ey

:numref:`antenna_like_MALA_1200_fs_results` shows the time history of the y-component of the electric field from the receiver bowtie of the antenna model (the antenna bowties are aligned with the y-axis).

.. _antenna_like_MALA_1200_fs_results:

.. figure:: ../../images_shared/antenna_like_MALA_1200_fs_results.png
    :width: 600 px

    Ey field output from the receiver bowtie of a model of an antenna similar to a MALA 1.2GHz antenna.

Comparing the bowties with standalone DGTD
------------------------------------------

The :download:`comparison script <../../examples/gpr/antennas/compare_mala_1200.py>`
uses the same antenna placement, materials, source, 264 × 189 × 220 mm
domain, 10 mm absorbing layers and 6 ns window as the original model.
It builds the :doc:`DGTD <DGTD>` mesh directly from the toolbox dimensions.
Gmsh fits the four zero-thickness PEC triangles to their 52 mm bases and
25 mm heights. It also meshes the shield, including its slotted cylindrical
posts, cavities, absorber, circuit board and both skid layers. The linear
tetrahedra approximate the cylindrical surfaces with planar facets.

.. figure:: ../../images_shared/antenna_like_MALA_1200_dgtd_geometry.png
    :width: 800px
    :alt: Yee edges and fitted DGTD faces at the transmitting bowtie, with six chip resistors and a central feed gap.

    The transmitting bowtie at z = 106 mm. Each pair of conductive
    edge chains on the left represents one chip resistor. On the right,
    a two-point network terminal connects the bowtie to the cavity wall.

DGTD uses six 470 Ω resistors at the transmitter and six 150 Ω resistors
at the receiver. The four short PEC links beside the feed and receiver
gaps impose zero voltage along their original 1 mm paths. The receiving
gap is open. Its average :math:`E_y` is the negative of the terminal
voltage divided by the 1 mm gap length, measured along positive y.
An extra probe samples the air 4 mm below the skid beneath the same gap.
The toolbox places the gap centre at y = 93 mm. Rounding to the 1 mm
Yee grid puts both measurement points at y = 92.5 mm in FDTD.

The original FDTD example sets the lower and upper resistor conductivities
for four and three cells respectively. The actual paths span three
and four cells. Their effective DC resistances are 352.5 and 626.7 Ω at
the transmitter and 112.5 and 200 Ω at the receiver. A second FDTD run
changes only these conductivities to match the nominal chip resistances.
For two parallel chains of :math:`n` edges on a cubic grid with spacing
:math:`\Delta`, the required conductivity is :math:`n/(2 R \Delta)`.

Both DGTD runs use P1 fields and four levels of local time stepping.
The coarse and fine meshes have 72,603 and 119,531 tetrahedra respectively.
Refinement increases the number of triangular faces on the transmitting
bowtie from 130 to 204 and reduces the target spacing at each gap from
1.5 to 1.2 mm. The results used Gmsh 4.15.2 and double precision.

Run the comparison from the repository root. Omit ``--gpu 0`` for CPU.

.. code-block:: console

    python examples/gpr/antennas/compare_mala_1200.py --gpu 0

To redraw the plot from the :download:`recorded traces <../../examples/gpr/antennas/mala_1200.npz>`
without repeating the simulations, use

.. code-block:: console

    python examples/gpr/antennas/compare_mala_1200.py --data examples/gpr/antennas/mala_1200.npz

.. figure:: ../../images_shared/antenna_like_MALA_1200_dgtd.png
    :width: 800px
    :alt: Electric field at the receiving gap and under the skid in the original and nominal-load Yee runs and on two DGTD meshes.

    The top panels show the four receiver traces. The lower panels
    isolate the effect of changing the Yee conductivities and refining
    the DGTD mesh. The script interpolates DGTD values onto the 3,116
    Yee sample times within 6 ns without shifting or normalising the traces.

.. list-table:: Positive peaks over the 6 ns window
    :header-rows: 1
    :widths: 28 18 18 18 18

    * - Model
      - Feed voltage (V)
      - Current (mA)
      - Bowtie (V/m)
      - Air (mV/m)
    * - FDTD, original
      - 0.08782
      - 0.91319
      - 5.0648
      - 171.655
    * - FDTD, nominal loads
      - 0.08782
      - 0.91318
      - 5.0571
      - 171.390
    * - DGTD, coarse
      - 0.42071
      - 0.57930
      - 3.2690
      - 115.573
    * - DGTD, fine
      - 0.48965
      - 0.51052
      - 2.7878
      - 97.935

The current is :math:`(V_\mathrm{generator}-V_\mathrm{feed})/(1000\,\Omega)`
with the voltage and current peaks evaluated on each solver's own clock.
The nominal loads change the two FDTD traces by 1.44% and 1.24% relative
to the originals. The fine DGTD traces differ from nominal-load FDTD by
53.91% and 53.95%. Each percentage is the :math:`L^2` norm of the trace
difference divided by the norm of the reference trace.

**The DGTD amplitudes remain sensitive to refinement.** With the fine
traces as reference, the coarse mesh differs by 18.91% at the receiving
gap and 20.50% below the skid. The two DGTD pulses peak at the same
time at the gap, yet the peak current delivered by the source changes
with the mesh. A :ref:`line terminal <dgtd-terminal-geometry>` sets a
length with no fixed cross section. For quantitative feed studies, use
a measured contact area and check the response as the mesh is refined.


.. _example-gssi-bscan:

B-scan with a bowtie antenna model
==================================

The :download:`GSSI 1500 example <../../examples/gpr/antennas/gssi_1500/cylinder_Bscan_GSSI_1500.py>`
moves a model of a 1.5 GHz antenna over a metal cylinder. The cylinder
has a diameter of 20 mm. Its axis runs along *y* at *x* = 240 mm,
90 mm below the surface of a lossless half-space with relative permittivity
six. All runs use a 480 × 148 × 235 mm domain and a 6 ns record.

.. literalinclude:: ../../examples/gpr/antennas/gssi_1500/cylinder_Bscan_GSSI_1500.py
    :language: python
    :start-at: def add_target
    :end-before: def reference_meshes(

.. figure:: ../../images_shared/cylinder_Bscan_GSSI_1500.png
    :width: 600px

    FDTD geometry of the antenna, dielectric half-space and buried cylinder.

Each A-scan needs a new scene because the entire antenna moves. The 54
antenna centres run from *x* = 110 to 375 mm in steps of 5 mm, with
*y* = 74 mm and the underside of the skid at *z* = 170 mm. Use a step
that is a multiple of the Yee spacing to keep the antenna geometry fixed
relative to the grid.

FDTD B-scan
-----------

Run the model from the repository root, merge the 54 A-scans and plot
the receiving bowtie. Omit ``--gpu 0`` to run on CPU.

.. code-block:: console

    python examples/gpr/antennas/gssi_1500/cylinder_Bscan_GSSI_1500.py --gpu 0 --output gssi_fdtd
    python -m gprMax.toolboxes.Utilities.outputfiles_merge gssi_fdtd
    python -m gprMax.toolboxes.Plotting.plot_Bscan gssi_fdtd_merged.h5 Ey --trace-group name:rxbowtie

In :numref:`cylinder_Bscan_GSSI_1500_results`, the direct wave between
the two bowties arrives around 1–2 ns. The hyperbola that follows is
the reflection from the cylinder.

.. _cylinder_Bscan_GSSI_1500_results:

.. figure:: ../../images_shared/cylinder_Bscan_GSSI_1500_results.png
    :width: 600px

    Original FDTD B-scan of the electric field at the receiving bowtie.

The original B-scan used an earlier antenna model with a 1.5 GHz
Gaussian pulse, a 50 Ω source and an unloaded receiving gap. Its
absorber had a relative permittivity of 1.7 and conductivity of
0.59 S/m. The comparison below reruns FDTD with the current library
parameters so that all three models use the same excitation and load.

Standalone DGTD and FDTD
-------------------------

The :download:`standalone DGTD model <../../examples/gpr/antennas/gssi_1500/standalone.py>`
meshes the antenna, shield, soil and buried cylinder together. Shots 9,
27 and 45 place the antenna centre at *x* = 150, 240 and 330 mm.
All three use the original domain. The cylinder spans the full 148 mm
in *y* in both solvers.

The antenna comes from ``gprMax/toolboxes/GPRAntennaModels/GSSI.py``
(`Warren and Giannopoulos <https://doi.org/10.1190/1.3548506>`_,
`updated model <https://doi.org/10.1109/TGRS.2018.2869027>`_,
`CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`_).
Each bowtie follows the nominal dimensions of the library model.
Two flat PEC triangles, each 22 mm wide and 14 mm high, meet the
22 × 15 mm rectangular extensions. Their tips reach the ends of the
1 mm terminal. FDTD approximates the slopes with stepped plates and
connects the last millimetre on each side with PEC edges. Both DGTD
models fit the continuous sheets.

.. figure:: ../../examples/gpr/antennas/gssi_1500/results/gssi_1500_geometry.png
    :width: 800px
    :alt: Stepped Yee plates and continuous DGTD triangles with a 1 mm tip-to-tip terminal.

    Receiving bowtie near the feed. The green segment marks the terminal.
    The centre and right panels show the PEC facets from the finest
    antenna subgrid.

All current runs use a 1 V Gaussian pulse with a frequency parameter
of 1.71 GHz and a 230 Ω source resistance. The main absorber has a
relative permittivity of 1.58 and conductivity of 0.428 S/m. The
receiving bowtie has a 925 Ω load. FDTD records :math:`E_y` on the
loaded edge. In DGTD a resistive network spans the same gap from
*y* = 73 to 74 mm at *z* = 174 mm. The gap average is
:math:`-V_{\mathrm{total}}/(1\,\mathrm{mm})`.
A second receiver measures :math:`E_y` in the soil at (240, 73.5, 106) mm,
the centre of the corresponding Yee edge.

The standalone runs use four levels of local time stepping, double
precision and a 10 mm uniaxial PML. FDTD uses a 1 mm grid, single precision and
a 10-cell PML. The base DGTD mesh uses linear fields and linear geometry
(P1/Q1). At shot 27, ``refined`` raises both orders to two using the same
2 GHz design frequency and 4–14 mm size targets. The ``curved`` run
retains P2/Q2 and uses a 2.8 GHz design frequency and 2.5–12 mm size
targets. Gmsh 4.15.2 generated the meshes. Geometric features such as
the feed can require smaller elements than these targets.

.. figure:: ../../examples/gpr/antennas/gssi_1500/results/gssi_1500_cylinder.png
    :width: 850px
    :alt: Cross-sections of the Yee cells and three standalone tetrahedral meshes at the buried cylinder.

    Cylinder cross-section at *y* = 73.5 mm. The dashed circle marks the
    nominal 10 mm radius. The DGTD panels cut the stored tetrahedra and
    PEC faces, including the quadratic geometry in the two P2 runs.

.. figure:: ../../examples/gpr/antennas/gssi_1500/results/gssi_1500_standalone.png
    :width: 800px
    :alt: FDTD and standalone DGTD fields at the receiving bowtie and in the soil at three scan positions.

    The receiving bowtie (top) and the soil probe (bottom) at their
    original times and amplitudes. Shot 27 lies directly above the
    cylinder. Its reflected pulse arrives earlier than at the two
    off-centre positions.

The :download:`numerical results <../../examples/gpr/antennas/gssi_1500/results/metrics.csv>`
include the peak transmitting voltage and the minimum received field
between 2 and 4 ns. The table gives the results for shot 27. The
tetrahedron counts cover the whole domain.

.. list-table::
   :header-rows: 1

   * - Solver and mesh
     - Tetrahedra
     - Peak Tx (V)
     - Minimum Rx (V/m)
     - Time (ns)
   * - FDTD
     - —
     - 0.323
     - −10.534
     - 2.253
   * - P1/Q1 base
     - 55,796
     - 0.561
     - −4.363
     - 2.297
   * - P2/Q2 refined
     - 55,796
     - 0.588
     - −5.209
     - 2.261
   * - P2/Q2 curved
     - 98,794
     - 0.601
     - −5.183
     - 2.259

The :math:`L^2` differences use the norm of the difference divided by the
norm of the reference trace. The script linearly interpolates the trial
trace onto the reference times within the shared interval. For the
comparison with FDTD, this gives 3,116 Yee samples within 6 ns. It does
not shift or rescale the signals. Peaks use each solver's own samples.

At shot 27 the change from P1/Q1 to P2/Q2 at the original sizing
was 44.62% at the bowtie and 22.84% in the soil. Reducing the element
sizes at fixed P2/Q2 changed the traces by 4.00% and 3.04%,
respectively, relative to the finer mesh. The finer P2/Q2 traces differ
from FDTD by 50.52% at the bowtie and 40.67% in the soil.
These changes show that the results remain sensitive to the mesh.
The feed discretisation, representation of the cylinder and absorbing
boundaries all differ between solvers.

Reproducing the comparison
---------------------------

To redraw all figures from the :download:`recorded traces <../../examples/gpr/antennas/gssi_1500/results/gssi_1500.npz>`,
use the :download:`comparison script <../../examples/gpr/antennas/gssi_1500/compare.py>`
with NumPy and Matplotlib.

.. code-block:: console

    python examples/gpr/antennas/gssi_1500/compare.py --data examples/gpr/antennas/gssi_1500/results/gssi_1500.npz

To run the models, keep all three Python files in the same directory.
Run the following commands from the repository root. Omit ``--gpu 0`` for
CPU. The final command runs the FDTD and coupled cases, reads the five
standalone outputs and writes the figures, archive and table to
``gssi_1500_comparison``.

.. code-block:: console

    python examples/gpr/antennas/gssi_1500/standalone.py --shot 9 --gpu 0 --output gssi/shot09
    python examples/gpr/antennas/gssi_1500/standalone.py --shot 27 --gpu 0 --output gssi/center
    python examples/gpr/antennas/gssi_1500/standalone.py --shot 45 --gpu 0 --output gssi/shot45
    python examples/gpr/antennas/gssi_1500/standalone.py --shot 27 --mesh refined --gpu 0 --output gssi/refined
    python examples/gpr/antennas/gssi_1500/standalone.py --shot 27 --mesh curved --gpu 0 --output gssi/curved
    python examples/gpr/antennas/gssi_1500/compare.py --gpu 0 --standalone gssi

Use ``--plot-only --standalone gssi`` on the last command to read existing
HDF5 files. To compare new standalone runs with the archived FDTD and
coupled results, combine ``--data`` with ``--standalone gssi``.

Antenna-only DGTD subgrids
----------------------------

In this separate comparison, **FDTD still models the cylinder and soil**.
The coupled model places one :doc:`DGTD subgrid <DGTD_subgrid>` around
each bowtie. The shield and case remain on the Yee grid. Each subgrid
spans 32 × 71 × 8 mm. The HDPE skid, circuit board and absorber continue
through the four vertical coupling faces. Their interfaces are at
*z* = 174 and 176 mm.

The script meshes both bowties once at the central position and
translates these meshes with the antenna. This keeps the tetrahedra
at the feeds fixed relative to the tips throughout the scan. Each
position uses P2 fields. At shot 27, the script repeats the calculation
with two finer antenna meshes. All eight FDTD and coupled runs use
the same 3,117 output times. The subgrids use double precision and a
maximum design frequency of 5.6 GHz.

.. figure:: ../../examples/gpr/antennas/gssi_1500/results/gssi_1500.png
    :width: 800px
    :alt: Receiving bowtie and soil fields at antenna positions x = 150, 240 and 330 mm.

    Fresh FDTD and coupled traces for the receiving bowtie (above)
    and the soil probe (below). The centre column includes the
    two finer DGTD meshes. All fields retain their original amplitudes and times.

At shot 27, the two antenna subgrids give the following results.
The tetrahedron count includes both bowties.

.. list-table::
   :header-rows: 1

   * - Bowties
     - Tetrahedra
     - Peak Tx (V)
     - Minimum Rx (V/m)
     - Time (ns)
   * - FDTD
     - —
     - 0.323
     - −10.534
     - 2.253
   * - DGTD fine
     - 15,513
     - 0.686
     - −4.731
     - 2.213
   * - DGTD finer
     - 29,406
     - 0.625
     - −5.285
     - 2.219
   * - DGTD extra fine
     - 54,932
     - 0.677
     - −4.572
     - 2.211

The successive antenna refinements changed the bowtie trace by 11.41%
and 27.77%, and the soil trace by 12.77% and 22.82%. These values
use the :math:`L^2` norm of the difference over the entire record
divided by the norm of the finer trace. **The traces have not converged.**

The finest coupled bowtie trace differs from FDTD by 71.26% relative to
the FDTD trace. The peak voltage across the transmitting gap also
differs, despite the common generator waveform. This comparison changes
both the conductor geometry and the field discretisation, so it cannot
attribute the discrepancy to either change alone.

To generate a complete coupled B-scan, run all 54 positions with
``--subgrid``. The receiving terminal stores voltage in volts.

.. code-block:: console

    python examples/gpr/antennas/gssi_1500/cylinder_Bscan_GSSI_1500.py --subgrid --preset fine --gpu 0 --output gssi_hybrid
    python -m gprMax.toolboxes.Utilities.outputfiles_merge gssi_hybrid
    python -m gprMax.toolboxes.Plotting.plot_Bscan gssi_hybrid_merged.h5 Vtotal --trace-group dgtd/rx/ports/receive
