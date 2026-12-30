**************
Antenna models
**************

This section provides some example models of antennas. Each example comes with an input file which you can download and run.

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


.. _example-bowtie:

Bowtie antenna model
====================

:download:`antenna_like_MALA_1200_fs.py <../../examples/gpr/antennas/antenna_like_MALA_1200_fs.py>`

This example demonstrates how to use one of the built-in antenna models in a simulation. Using a model of an antenna rather than a simple source, such as a Hertzian dipole, can improve the accuracy of the results of a simulation for many situations. It is especially important when the target is in the near-field of the antenna and there are complex interactions between the antenna and the environment. The simulation uses the model of an antenna similar to a MALA 1.2GHz antenna.

.. literalinclude:: ../../examples/gpr/antennas/antenna_like_MALA_1200_fs.py
    :language: python
    :linenos:

.. figure:: ../../images_shared/antenna_like_MALA_1200.png
    :width: 600 px

    FDTD geometry mesh showing an antenna model similar to a MALA 1.2GHz antenna (skid removed for illustrative purposes).

The antenna model is loaded from a Python module and the objects from the antenna model are added to the scene. The arguments for the ``antenna_like_MALA_1200`` function specify its (x, y, z) location as 0.132m, 0.095m, 0.100m using a 1mm spatial resolution. In this example the antenna is the only object in the model, i.e. the antenna is in free space. More information on using the built-in antenna models can be found in the ``gprMax/toolboxes/GPRAntennaModels`` package.

Results
-------

When the simulation is run two geometry files for the antenna are produced along with an output file which contains a single receiver (the antenna output). You can view the results (see :ref:`output` section and README.rst for the ``gprMax/toolboxes/Plotting`` package) using the command:

.. code-block:: none

    python -m gprMax.toolboxes.Plotting.plot_Ascan examples/gpr/antennas/antenna_like_MALA_1200_fs.h5 --outputs Ey

:numref:`antenna_like_MALA_1200_fs_results` shows the time history of the y-component of the electric field from the receiver bowtie of the antenna model (the antenna bowties are aligned with the y-axis).

.. _antenna_like_MALA_1200_fs_results:

.. figure:: ../../images_shared/antenna_like_MALA_1200_fs_results.png
    :width: 600 px

    Ey field output from the receiver bowtie of a model of an antenna similar to a MALA 1.2GHz antenna.


B-scan with a bowtie antenna model
==================================

The :download:`GSSI 1500 example <../../examples/gpr/antennas/gssi_1500/cylinder_Bscan_GSSI_1500.py>`
moves a model of a 1.5 GHz antenna over a metal cylinder. The cylinder
has a diameter of 20 mm. Its axis runs along *y* at *x* = 240 mm,
90 mm below the surface of a lossless half-space with relative permittivity
six. The 480 × 148 × 235 mm domain uses a 1 mm Yee grid and a 6 ns record.

.. literalinclude:: ../../examples/gpr/antennas/gssi_1500/cylinder_Bscan_GSSI_1500.py
    :language: python
    :start-at: def build_scene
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
parameters so that both solvers use the same excitation and load.

Continuous bowties in DGTD subgrids
------------------------------------

The coupled model places one :doc:`DGTD subgrid <DGTD_subgrid>` around
each bowtie. Each box spans 32 × 71 × 8 mm. The HDPE skid, circuit
board and absorber continue through the four vertical coupling faces.
Their interfaces are at *z* = 174 and 176 mm.
The shield, case, soil and cylinder remain on the same Yee grid.
The script meshes both bowties once at the central position and
translates these meshes with the antenna. This keeps the tetrahedra
at the feeds fixed relative to the tips throughout the scan.

Each bowtie follows the nominal dimensions of the library model.
Two flat PEC triangles, each 22 mm wide and 14 mm high, meet the
22 × 15 mm rectangular extensions. Their tips reach the ends of the
1 mm terminal. The FDTD model approximates the slopes with stepped
plates and connects the last millimetre on each side with PEC edges.

.. figure:: ../../examples/gpr/antennas/gssi_1500/results/gssi_1500_geometry.png
    :width: 800px
    :alt: Stepped Yee plates and continuous DGTD triangles with a 1 mm tip-to-tip terminal.

    Receiving bowtie near the feed. The green segment marks the terminal.
    The centre and right panels show the actual PEC facets on the finest
    tetrahedral mesh.

Both simulations use a 1 V Gaussian source with a frequency parameter
of 1.71 GHz and a 230 Ω source resistance. The current absorber has
a relative permittivity of 1.58 and conductivity of 0.428 S/m. The receiving bowtie has a
925 Ω load. FDTD records :math:`E_y` on the loaded edge. In DGTD a
resistive network spans the same gap, from *y* = 73 to 74 mm at
*z* = 174 mm. The gap average is :math:`-V_{\mathrm{total}}/(1\,\mathrm{mm})`.
A second receiver on the Yee grid measures :math:`E_y` in the soil at
the edge centred on (240, 73.5, 106) mm.

The :download:`comparison script <../../examples/gpr/antennas/gssi_1500/compare.py>`
runs three of the original 54 positions with FDTD and P2 DGTD
bowties. It repeats shot 27 directly above the cylinder with two
finer DGTD meshes. All eight runs use the same 3,117 output times.
Gmsh 4.15.2 generated the meshes using a maximum frequency of
5.6 GHz. The CUDA runs used single precision on the Yee grid
and double precision inside the two DGTD subgrids.

Save the comparison script and the model in the same directory.
To regenerate the plots from the :download:`recorded traces <../../examples/gpr/antennas/gssi_1500/results/gssi_1500.npz>`,
run the second command alone.

.. code-block:: console

    python examples/gpr/antennas/gssi_1500/compare.py --gpu 0
    python examples/gpr/antennas/gssi_1500/compare.py --data examples/gpr/antennas/gssi_1500/results/gssi_1500.npz

.. figure:: ../../examples/gpr/antennas/gssi_1500/results/gssi_1500.png
    :width: 800px
    :alt: Receiving bowtie and soil fields at antenna positions x = 150, 240 and 330 mm.

    Fresh FDTD and coupled traces for the receiving bowtie (above)
    and the soil probe (below). The centre column includes the
    two finer DGTD meshes. All fields retain their original amplitudes and times.

The :download:`numerical results <../../examples/gpr/antennas/gssi_1500/results/metrics.csv>`
include the peak voltage across the transmitting gap and the minimum
received field between 2 and 4 ns. The table gives these values for
shot 27. The tetrahedron count includes both bowties.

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

The successive refinements changed the bowtie trace by 11.41%
and 27.77%, and the soil trace by 12.77% and 22.82%. These values
use the :math:`L^2` norm of the difference over the entire record
divided by the norm of the finer trace. **The traces have not converged.**

The finest DGTD bowtie trace differs from FDTD by 71.26% relative to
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
