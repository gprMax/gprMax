******************************************
Subgrid antennas, scattering and stability
******************************************

The antenna has a feed inside the DGTD region. The sphere is illuminated
from the Yee grid. A closed cavity then isolates the energy exchanged
at the interface. See :doc:`dgtd_matching` for the matching options.

.. contents:: On this page
   :local:
   :depth: 1

A driven antenna inside the subgrid
===================================

The coupled monopole example places a coaxial feed, ground disk, pin
and near-to-far-field monitor on the subgrid. A native eigenmode port
launches a pulse up the coax. The DGTD subgrid passes the radiation
to the surrounding Yee grid, whose PML absorbs it.

.. code-block:: console

   python examples/dgtd/coaxial_monopole/run_dgtd.py --coupled --output .

Use ``--integrator verlet`` and a separate output directory to compare
uniform stepping with the LTS-Verlet default on the same antenna. Add
``--through`` for a two-port line with an analytic transmission phase.
In an archived four-level P2 run, this line used 8,105, 2,873, 2,065 and 2,630 elements
at :math:`h,2h,4h,8h` respectively. The maximum transmission phase
error was 0.0482° compared with 0.0494° for uniform Verlet.

The same geometry, feed and monitors can be attached to the subgrid
using the standalone antenna builder.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import add_monopole, point

   scene = g.Scene()
   # The host sets the outer dimensions, Yee cell size and absorbing boundary.
   scene.add(g.Domain(p1=(0.096,) * 3))
   scene.add(g.Discretisation(p1=(0.002,) * 3))
   scene.add(g.TimeStepStabilityFactor(f=0.5))
   scene.add(g.TimeWindow(time=1.2e-9))
   scene.add(g.OMPThreads(n=4))
   scene.add(g.PMLThickness(thickness=6))

   # The subgrid owns the fitted geometry, numerical feed, NTFF surface and mesh.
   subgrid = g.SubGridDGTD(id="feed", p1=point(-30, -30, -30),
                          p2=point(30, 30, 30))
   add_monopole(subgrid)
   scene.add(subgrid)
   g.run(scenes=[scene], outputfile="dgtd_subgrid",
         cpu_precision="double", gpu_precision="double")

In this drawing, ``point(0, 0, 0)`` is the centre of the ground disk,
48 mm along each global axis. The 60 mm subgrid extends from 18 to 78 mm
on each axis of the 96 mm Yee box. As both endpoints are multiples of the
2 mm host spacing, each face lands on a grid plane.

When adapting a standalone device, pass the subgrid to the same geometry
and feed builder (here ``add_monopole(subgrid)``). Add each device solid
once, on the subgrid, so Gmsh can partition it before meshing. A solid
added to the main scene follows the Yee rasterization path. The coax's
backing PML still terminates its shielded feed. The outer radiation PML
now belongs to the host, where ``thickness=6`` means six Yee cells,
or 12 mm.

A shielded guide inside the subgrid can also use the :ref:`eigenmode port <dgtd-eigenmode-port>`.
Add the band, port and excitation to the subgrid. Point the port normal into
the device. Use ``EigenmodePort(..., matched=True)`` to generate the
feed extension and its absorber. Use ``matched=False`` to leave the
physical feed intact. To change guide settings, pass a dictionary on
the subgrid port, for example ``matched={"length_cells": 40}``. DGTD
subgrids reject separate ``VirtualWaveguide`` declarations. Their use
on a Yee grid is deprecated and will end in gprMax 5.0.

Native rational loads also belong to the subgrid. Add
``NetworkTerminal`` at the DG gap and select its admittance with
``network_id``. A model declared on the Yee host is available to its DGTD subgrid.
The source and receiver use the modal fields on the DG triangles. With
``element_order="auto"`` the aperture order is one on a P1 subgrid and two
on P2 through P4 subgrids. Set ``element_order="match"`` on the port to
follow the subgrid order. The same ``symmetry`` and ``mode_polarizations``
options apply as in a standalone DGTD domain. A port inherits the full
DG face geometry at every field order. The Yee host exchanges fields
with the subgrid at the box faces. Read the modal datasets under
``dgtd/eigenmode_ports/portN`` and the tracking diagnostics under
``dgtd/eigenmode_ports/portN/modal_basis``.

Read the feed response
----------------------

The coupled run writes one HDF5 file, ``dgtd_subgrid.h5``. The
``dgtd`` group identifies the host and field order and contains the
measurements made inside the subgrid. The example below reads the seven
requested reflection samples and checks the dimensions of the angular cut.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("dgtd_subgrid.h5") as out:
       subgrid = out["dgtd"]
       print(subgrid.attrs["yee_host"], subgrid.attrs["order"])
       port = subgrid["eigenmode_ports/port1"]
       frequency = port["frequency"][:]
       valid = port["power_wave_valid_S"][0, :].astype(bool)
       keep = valid & (frequency >= 3e9) & (frequency <= 6e9)
       s11 = port["S"][0, :][keep]
       print(np.column_stack((frequency[keep] / 1e9, 20 * np.log10(abs(s11)))))
       cut = subgrid["ntff/box/frequency/ff/far_field/cut"]
       print(cut["fields/Etheta"].shape)

Plot the radiation pattern as in :ref:`dgtd-read-monopole`, using the transform
under ``subgrid["ntff/box/frequency/ff"]``.

The geometry-only mesh shows the physical device. A solved model
with a matched eigenmode port also records the generated elements in
``dgtd/matched_guides/portN``. To drive several ports in turn, place the
port definitions and excitation on one subgrid and use ``EigenmodeStudy``
as in :doc:`DGTD`. Give each requested transform a distinct ID. Embedded
patterns can come from the DG monitor or from a host monitor between the
exterior layer and the PML. A closed host surface measuring radiation
from a DG source must enclose the entire subgrid, including when Gmsh
supplies the box bounds.

.. _dgtd-subgrid-horn:

The WR-90 horn example uses a matched port and records radiation on
the DG mesh. Add ``--yee-ntff`` for an exterior Yee Ramahi monitor or
``--yee-ntff equivalent-current`` for the Yee equivalent-current transform.

.. code-block:: console

   python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --gpu 0 --output horn_hybrid
   python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --metal --output horn_hybrid_metal
   python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --copper --integrator lts-verlet --gpu 0 --output horn_copper

For finite wall conductivity, register a surface impedance on the
subgrid and map a physical surface to it. For example, pair
``GmshGeometry(..., boundaries={"metal": "copper"})`` with

.. code-block:: python

   subgrid.add(g.SurfaceImpedance(id="copper", preset="copper",
                                  fit_frequency_range=(1e9, 10e9), fit_order=3))

The resulting fitted wall history advances with the DG fields.
The horn's ``--copper`` option applies a four-pole fit over 8–12 GHz
to the flare, the guide and its virtual extension. The six box faces
retain their Yee coupling. In this lossy guide, read
``coefficient_valid_S`` for a complex amplitude comparison. Check
``power_wave_valid_S`` separately before using a squared magnitude
as a power fraction. At frequencies where the guide fails this check,
gain and efficiency are stored as ``NaN``. The radiation pattern and
directivity remain available. See :doc:`impedance_surfaces` for the
fitting controls.

.. _dgtd-subgrid-plane-wave:

Illuminating a DGTD subgrid with a plane wave
=============================================

Add the waveform and plane wave to the **Yee scene**. Enclose the
subgrid in the total-field region and keep the injection surfaces clear
of the box and its exterior layer. On a 162 mm host with 3 mm cells and a DG box
from 54 to 108 mm, for example, these commands place the injection faces
at 30 and 132 mm.

.. code-block:: python

   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
   scene.add(g.DiscretePlaneWaveAxial(p1=(0.030,) * 3, p2=(0.132,) * 3,
                                      axis="x", psi=90, waveform_id="pulse"))

A Yee monitor outside the total-field/scattered-field box can sample the
scattered field directly. Normalize the radar cross section (RCS) with
the incident plane-wave spectrum.

You can also place a TF/SF source inside the DG region with
``subgrid.add(g.DiscretePlaneWaveAngles(...))``. Set the injection box
inside the coupling boundary. The DG elements inside this box then carry
the total field. Its scattered field propagates outward through the DG
elements and into the Yee host. A native NTFF surface between the TF/SF
box and the coupling boundary can record ``outputs=["rcs"]`` directly.
The angles, polarization, material and meshing requirements are the same
as for the :ref:`standalone source <dgtd-scattered-plane-wave>`.

The order study compares P1 through P4 against Mie theory. LTS-Verlet
keeps the shared electric edges on the fine clock. Each run starts from
the coarse preset and requests one automatic refinement pass. The
selected meshes can differ between runs. The driver records the pilot
decision, curved element count, time tiers, RCS errors and timing in
``manifest.json``. Use a new output directory for each comparison.

.. code-block:: console

   python -m testing.dgtd.pec_sphere.run_orders --modes subgrid --gpu 0 --output runs/subgrid_pec_sphere/orders
   python -m testing.dgtd.pec_sphere.run_orders --modes subgrid --linear-controls --output runs/subgrid_pec_sphere/cpu
   python -m testing.dgtd.pec_sphere.plot_orders --mode subgrid --runs runs/subgrid_pec_sphere/orders runs/subgrid_pec_sphere/cpu --output runs/subgrid_pec_sphere/figures

.. figure:: ../../testing/dgtd/subgrid_pec_sphere/figures/orders.png
   :alt: Error against Mie theory and the distribution of local steps for the DGTD subgrid

   P2/Q2 achieved the lowest band RMS error (0.879%) in the subgrid
   sweep. The subgrid results include propagation on the Yee grid
   and transmission through the interface. Each run allowed four
   levels, and the meshes used two.

.. figure:: ../../testing/dgtd/subgrid_pec_sphere/figures/geometry.png
   :alt: Error and production solve times for linear and automatic geometry

   With P2 fields, switching from Q1 to automatic geometry reduced the
   error from 5.216% to 0.879%. The refinement pilot chose different
   meshes for the two geometries. CPU and CUDA timings come from single
   runs on a shared machine.

For the :ref:`standalone order study <dgtd-sphere-orders>` in
``examples/dgtd/pec_sphere``, use ``--modes standalone subgrid`` to
exercise both domains with automatic local time stepping. Omit
``--gpu 0`` in either study to use OpenMP.

The separate PEC sphere matching benchmark compares all five settings and a
3:1 refined Yee subgrid against Mie theory. All six runs use a 2.5 mm
Yee host at full Courant, the same plane wave and the same observation
cuts. Run the sweep in a fresh directory. Omit ``--gpu 0`` to use the CPU.

.. code-block:: console

   python -m testing.dgtd.subgrid_pec_sphere.run_matching --gpu 0 --output runs/subgrid_pec_sphere/matching
   python -m testing.dgtd.subgrid_pec_sphere.plot --runs runs/subgrid_pec_sphere/matching --output runs/subgrid_pec_sphere/matching

.. figure:: ../../testing/dgtd/subgrid_pec_sphere/figures/comparison.png
   :alt: Angular and band RMS errors for each matching setting, with H-plane RCS and its difference from Mie theory.

   LTS-Verlet comparison for a 16 mm radius PEC sphere.
   Each frequency uses 61
   angles in each of two planes. The relative error uses linear RCS.
   The lower panels show the H-plane cut and its error in dB.

All five pilots selected the same P2/Q2 mesh. Of its 1,372 tetrahedra,
489 were curved. LTS-Verlet advanced 404 electric elements at the fine
step and 968 at twice that step. The RMS of the seven angular
errors from 2 to 5 GHz fell from 2.162% with ``"none"`` to 1.170% with
``"compact"``, 0.879% with ``"broadband"`` and 0.843% with
``"broadband-phase"``. The separate ``"auto"`` run selected
``"broadband"`` and reproduced its RCS at every sampled angle and
frequency. The 3:1 refined Yee subgrid gave 9.121% RMS error.

For a dielectric Mie comparison, run the DGTD driver with
``--dielectric 4 --conductivity 0.1`` for a conductive sphere, or
``--dielectric 2 --debye 2 40`` for a sphere with a Debye increment of
2 and relaxation time of 40 ps. The plotter reads the constitutive law
from the HDF5 file. Use a separate directory for each material.

.. code-block:: console

   python examples/dgtd_subgrid/pec_sphere/run_dgtd.py --gpu 0 --dielectric 2 --debye 2 40 --output runs/subgrid_pec_sphere/debye
   python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/subgrid_pec_sphere/debye --output runs/subgrid_pec_sphere/debye

In the archived dielectric tests with P2 fields on 2,916 straight-sided
tetrahedra, the band RMS errors with uniform
Verlet were 5.444% for the conductive case and 5.932% for the Debye
case. With two-level LTS-Verlet on the same meshes, they were 6.595% and
7.365%, respectively. The relative differences in complex far fields
between the two time integrators were 0.557% and 0.754%.

.. _dgtd-subgrid-ringdown:

Field energy after the source switches off
==========================================

A short pulse excites a 60 mm closed PEC cavity. After the source
switches off, the fields repeatedly cross the subgrid boundary.
A sphere of radius 6 mm inside a 24 mm DGTD box exercises the curved
operators and broadband interface. The default refinement pilot retained
the coarse mesh of 1,674 P2/Q2 tetrahedra. Of these, 367 were
curved. LTS-Verlet used 40 fine steps per full-Courant Yee step.

.. code-block:: console

   python -m testing.dgtd.subgrid_stability.run_orders --gpu 0 --orders 2 --steps 50000 --interval 100 --output runs/cavity_sphere
   python -m testing.dgtd.subgrid_stability.plot_orders --runs runs/cavity_sphere --output runs/cavity_sphere

.. figure:: ../../testing/dgtd/subgrid_stability/figures/sphere_energy.png
   :alt: Field energy and discrete invariant in the cavity with a curved sphere

   The field energy oscillates after the pulse. The peak sampled
   relative deviation of the corrected invariant from the 2–6 ns median
   was :math:`8.99\times 10^{-15}` over 50,000 host steps.
   Each panel uses its own median and vertical scale.

Vacuum cavity with different interface settings
-----------------------------------------------

The archived cavity study compares all five interface settings at full
Courant on the same mesh of 384 P2 tetrahedra. The vacuum box spans
eight host cells along each axis, so the phase correction acts at
full strength. Each run checks the field energy and the time-discrete
invariant. The invariant includes the step-size correction.

.. code-block:: console

   python -m testing.dgtd.subgrid_stability.run_matching --gpu 0 --output runs/subgrid_stability/matching
   python -m testing.dgtd.subgrid_stability.plot --matching --runs runs/subgrid_stability/matching --output runs/subgrid_stability/matching

.. figure:: ../../testing/dgtd/subgrid_stability/figures/stability_matching.png
   :alt: Changes in field energy and the discrete invariant in a full-Courant vacuum cavity for each matching profile.

   Each profile ran for 50,000 host steps (288.875 ns) in double
   precision on CUDA. Both rows show changes relative to the
   corresponding 2–6 ns median. The separate ``"auto"`` run
   selected ``"broadband"`` and reproduced its energy record.

From 2 ns onward, the largest sampled relative deviation of the invariant
was :math:`5.77\times 10^{-15}` across all five runs. For
``"broadband-phase"``, the monitor includes the projected electric
and magnetic energies and the deviation reached
:math:`3.00\times 10^{-15}`. These measurements apply to the closed
lossless cavity over the recorded interval.

Longer runs with Whitney coupling
---------------------------------

The archived long runs use the original two-cell box with
``--interface-matching none``. At
this width the phase correction would vanish. The first run uses
vacuum, the second places a 3 mm lossless cube of relative permittivity
4 inside the DG box, and the third uses a uniform Yee grid in vacuum.

.. code-block:: console

   python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --lts-levels 2
   python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --lts-levels 2 --loaded
   python testing/dgtd/subgrid_stability/run_fdtd.py --gpu 0
   python testing/dgtd/subgrid_stability/plot.py --runs runs/subgrid_stability --output runs/subgrid_stability

.. figure:: ../../testing/dgtd/subgrid_stability/figures/stability_lts.png
   :alt: Ringdown energy histories for the vacuum and dielectric-loaded cavities.

   The vacuum traces overlap near 0.278 nJ. Circles mark the Yee
   reference. The dielectric case uses a different pulse and stores
   about 0.114 nJ. All runs span 500,000 host steps (1.444 µs) in
   double precision on CUDA.

The field energy counts the DG volume once and clips the Yee dual
volumes at the subgrid boundary. The maximum sampled relative
deviation of the invariant from the
2–6 ns median was :math:`1.33\times 10^{-15}` in vacuum and
:math:`2.66\times 10^{-15}` with the dielectric.
In the Yee-only control it was :math:`8.88\times 10^{-16}`. This check
applies to closed, lossless, nondispersive models with centered fluxes.

The two-level LTS-Verlet run used the longer step on 24 of 168
tetrahedra in the dielectric case. On these two-cell meshes,
``--host-courant 1`` activates the exchange filter. The loaded case
then reached 2.889 µs with maximum deviations of
:math:`1.67\times 10^{-15}` for Verlet and
:math:`2.55\times 10^{-14}` for LTS-Verlet. Use a fresh output directory
for each comparison and pass the same ``--integrator`` to both DGTD
runs and the plotting script.

To exercise all four levels, add ``--graded`` to the vacuum DGTD
run. In a full-Courant P2 test, 6, 9, 354 and 33 tetrahedra used
:math:`h,2h,4h,8h` respectively. Each Yee half step contained 112
fine steps. Over 50,000 Yee steps (288.875 ns), the maximum relative
deviation of the invariant was :math:`6.44\times 10^{-15}`.
The median field energy over the final 4 ns was 0.0333% above
the 2–6 ns median.
