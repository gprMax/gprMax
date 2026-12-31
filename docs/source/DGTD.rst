***********************
Standalone DGTD domains
***********************

A ``DGTDDomain`` covers the entire model with triangles in two dimensions
or tetrahedra in three. Start with an A-scan over a buried cylinder
to see how the mesh follows a curved metal surface and adapts to a pulse.
For a fitted region inside a Cartesian grid, see the
:ref:`two-target subgrid <dgtd-targets>`. To adapt a Yee model,
see :ref:`dgtd-migration` and the :ref:`command table <solver-commands>`.

After the first run, choose the next step for your model.

* **Build the geometry.** Start with :ref:`a 2D cross section <dgtd-2d>`,
  :ref:`3D solids <dgtd-geometry>` or :ref:`an imported mesh <dgtd-import>`.
* **Choose the resolution.** Start with the :ref:`mesh presets <dgtd-mesh-presets>`.
  Use :ref:`mesh refinement <dgtd-mesh-refinement>` to shrink elements
  or :ref:`local field orders <dgtd-hp>` to change the degree within them.
* **Excite the model.** Choose :ref:`a dipole <dgtd-point-dipoles>`,
  :ref:`a lumped port <dgtd-lumped-examples>`, :ref:`an eigenmode port <dgtd-eigenmode-port>`
  or :ref:`a plane wave <dgtd-scattered-plane-wave>`.
* **Check the result.** Read :ref:`receiver traces <dgtd-shot-data>`,
  :ref:`volume spectra <dgtd-volume-dft>` or
  :ref:`radiation patterns <dgtd-radiation>`. The :ref:`worked examples
  <dgtd-examples>` include surveys, antennas and scattering studies.
* **Work with a CST project.** Use the :doc:`CST toolbox <inc_CST>` to import
  a supported model and view port modes, fields and S-parameters in CST.

See :ref:`dgtd-api-reference` for arguments and :doc:`DGTD_theory` for the
equations and stability limits.

.. contents:: On this page
   :local:
   :depth: 1

.. _dgtd-ascan:

First run with a buried metal cylinder
======================================

Can a receiver in air distinguish a buried conductor from the ground
surface? Keep the transmitter (Tx) and receiver (Rx) fixed, 40 mm apart
and 20 mm above the soil. A single 1.5 GHz Ricker pulse gives one
time trace, or **A-scan**. The cylinder extends along z, so a 2D TM
calculation gives the axial electric field :math:`E_z`.

.. figure:: ../../examples/dgtd/buried_cylinder/figures/cylinder_mesh.png
   :alt: Triangles fill the air and soil. Crosses mark local mesh targets near the transmitter and soil surface. The dark circle is the metal cylinder.

   The top half is air. The lower half is soil with relative permittivity
   4 and conductivity 0.01 S/m. The perfectly conducting (PEC) cylinder
   has a 20 mm radius and its crown lies 60 mm below the surface. A 40 mm
   absorbing layer (PML) surrounds all four sides.

Save the block below as ``cylinder.py`` or download
:download:`cylinder.py <../../examples/dgtd/buried_cylinder/cylinder.py>`.
Run ``python cylinder.py`` in a writable directory with gprMax and Gmsh
installed. Coordinates are in metres. The mesh and receiver trace go
into ``cylinder.h5``.

.. code-block:: python

   from math import inf
   import gprMax as g

   scene = g.Scene()
   scene.add(g.DomainMode("TM"))
   scene.add(g.OMPThreads(2))
   scene.add(g.TimeWindow(time=3.2e-9))
   scene.add(g.Material(id="soil", er=4, se=0.01, mr=1, sm=0))

   # Fill the lower half with soil and bury the cylinder in it.
   domain = g.DGTDDomain(p1=(0, 0, 0), p2=(0.36, 0.36, inf))
   domain.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.18, inf), material_id="soil"))
   domain.add(g.Cylinder(p1=(0.18, 0.10, 0), p2=(0.18, 0.10, inf),
                         r=0.02, material_id="pec"))
   domain.add(g.PMLThickness(thickness_m=0.04))

   # Start with a coarse mesh. Quadratic edges follow the circular boundary.
   domain.add(g.DGTDMesh(preset="coarse", max_frequency=2.4e9, geometry_order=2))

   # A short P1 pilot finds where the fields vary most. Here we request
   # 6 mm elements in the top 5% of eligible triangles to reproduce the plot.
   # For automatic settings, skip the next line and use mesh_refinement=True.
   refinement = g.DGTDMeshRefinement(fraction=0.05, target_size=0.006)

   # Restart with P2 fields on the accepted mesh.
   domain.add(g.DGTDSolver(field_order=2, time_integrator="lts-ab3",
                           mesh_refinement=refinement))
   scene.add(domain)

   # Place the transmitter and receiver 20 mm above the soil.
   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
   scene.add(g.HertzianDipole((0.16, 0.20, inf), "z", "pulse"))
   scene.add(g.Rx((0.20, 0.20, inf), outputs=["Ez"]))

   g.run(scenes=[scene], outputfile="cylinder")

**Choose the starting mesh.** The :ref:`coarse preset <dgtd-mesh-presets>`
targets four elements per wavelength in each material at 2.4 GHz.
This frequency controls the mesh. The pulse stays at 1.5 GHz.
Quadratic geometry (Q2) fits the cylinder and quadratic fields (P2)
represent the wave within each triangle.

**Let the pulse guide refinement.** The :ref:`pilot <dgtd-mesh-refinement>`
uses linear fields on a cheaper mesh. It ranks the eligible triangles
by field variation and requests a local size of 6 mm in the top 5%.
In the run shown above it marked eight locations near the source and
the air–soil interface. Gmsh rebuilt the mesh from 1,120 to 1,204
triangles. The solver then restarted with zero fields and used local
time stepping. Small triangles can take shorter steps than their
neighbours.

For a first run on your own geometry, you can omit the ``refinement``
assignment and pass ``mesh_refinement=True`` to ``DGTDSolver``. The pilot
then selects the top 1% and chooses local sizes automatically. Use
``mesh_refinement=False`` to run on the starting mesh without a pilot.

Read the A-scan
---------------

.. figure:: ../../examples/dgtd/buried_cylinder/figures/cylinder_ascan.png
   :alt: A negative minimum at 1.00 ns precedes a positive return crest at 1.85 ns.

   The receiver measures the total field. The early signal includes
   the direct wave and the ground reflection. A later crest near
   1.85 ns reaches about 437 V/m.

To inspect the mesh and the A-scan together, run this block beside
``cylinder.h5``. The mesh uses six nodes per triangle. Visit the three
corners and the three intervening edge nodes in perimeter order.
Use the receiver's own clock for the trace. The fine integration step
can be shorter than the interval between saved samples.

.. code-block:: python

   import h5py
   import matplotlib.pyplot as plt
   import numpy as np
   from matplotlib.collections import PolyCollection

   fig, (mesh, trace) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
   with h5py.File("cylinder.h5") as out:
       dg = out["dgtd"]
       points = 1000 * dg["vertices"][:, :2]
       cells = dg["tri6"][:][:, [0, 3, 1, 4, 2, 5]]
       mesh.add_collection(PolyCollection(points[cells], facecolors="none",
                                          edgecolors="teal", linewidths=0.4))
       mesh.autoscale_view()
       mesh.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)")
       print("Triangles before", dg["mesh_refinement"].attrs["base_triangles"])
       print("Triangles after", dg.attrs["triangles"])

       ez = out["rxs/rx1/Ez"]
       t = ez.attrs["TimeSampleOffset"] + np.arange(ez.size) * ez.attrs["SampleInterval"]
       trace.plot(1e9 * t, ez[:])
       trace.set(xlabel="Time (ns)", ylabel="Ez (V/m)")
   plt.show()

**Check the return.** To record a soil-only trace, remove the
``domain.add(g.Cylinder(...))`` call and set ``outputfile="soil"``.
Run the script again. Interpolate the soil-only trace onto the common part of
the target trace's time axis before subtracting it. The meshes can give
different sample intervals. In this run the difference peaked at about
455 V/m near 1.85 ns. To check spatial resolution, change just the preset
to ``"normal"`` and compare the two echoes.

For the annotated figures above, save the optional
:download:`plotter <../../examples/dgtd/_shared/plot_ascan.py>`
beside the output and run ``python plot_ascan.py cylinder.h5``.
It marks the refinement targets from ``/dgtd/mesh_refinement/pass_1/targets``.
A geometry-only preview skips the pilot. To compare
the cost of a full mesh with a DGTD subgrid, try the
:ref:`same two-object shot on three grids <dgtd-targets-comparison>`.

.. _dgtd-migration:

Migrating from FDTD to DGTD or a DGTD subgrid
=============================================

A circular conductor is easy to describe by its centre and radius.
How closely the numerical boundary follows that circle depends on the
mesh. In the three models below the cylinder, transmitter (Tx) and
receiver (Rx) stay in the same physical positions.

.. figure:: ../../images_shared/solver_meshes.png
   :alt: A cylinder on square Yee cells, on triangles and on a triangular subgrid inside a square grid.

   The same 160 mm by 120 mm section in all three solvers. Blue lines
   mark the structured Yee grid. Green lines mark unstructured triangles.
   The orange box is the coupling interface. The dark region is a perfect
   electric conductor (PEC).

* **Finite-difference time-domain (FDTD)** places electric and magnetic
  field components at staggered locations on a regular grid of Yee cells. This is a good first choice
  for large, grid-aligned structures and voxel data.
* **Discontinuous Galerkin time-domain (DGTD)** fits triangles in 2D
  or tetrahedra in 3D to the geometry. Each element carries a polynomial approximation of the
  fields. Use it when curved or oblique boundaries matter throughout
  the model.
* **FDTD with a DGTD subgrid** keeps the Yee grid outside the fitted
  region. Use it when a local feature such as a feed or a buried pipe
  needs a fitted mesh. Allow room around the feature for the two grids
  to exchange fields.

To adapt an existing script, start with :ref:`solver-migration`.
The :ref:`command table <solver-commands>` covers common changes.
For individual commands, supported dimensions and subgrid settings,
see :ref:`dgtd-api-reference`.

.. contents:: In this section
   :local:
   :depth: 1

.. _solver-mesh-preview:

Preview the same cylinder on three meshes
------------------------------------------

Start with the :ref:`FDTD script below <solver-migration>`. Apply the
standalone DGTD and subgrid diffs to separate copies of that script.
To preview the meshes without time stepping, set ``geometry_only=True``
in each run. Use ``geometry_order=1`` for the two fitted meshes to
reproduce the straight edges in the figures. Run all three models in
the same directory with gprMax and Gmsh installed.

Open ``cells.vtkhdf``, ``dgtd.dgtd.vtkhdf`` and ``coupled.dgtd.vtkhdf``
in ParaView. Select a surface with edges to inspect the mesh. For the
DGTD cases you can also open the corresponding ``.msh`` files in Gmsh.
The :download:`plotting script <../plots/solver_meshes.py>` reads all
three VTKHDF files from the current directory.

.. figure:: ../../images_shared/solver_mesh_detail.png
   :alt: Enlarged cylinder contours with the original circle overlaid on the staircase and two polygonal boundaries.

   The dashed line is the requested 18 mm radius. The Yee material
   view shows whole cells. It does not show the individual staggered
   field samples. The DG meshes here use straight edges
   (``geometry_order=1``) so the chords are visible. Increase the
   geometry order to fit the curvature more closely.

.. _solver-migration:

Migrate an existing Yee model
------------------------------

Run the FDTD script once. Then make a copy and choose **either standalone
DGTD or a DGTD subgrid**. Each diff shows only the lines to change.
Remove the lines marked ``-`` and add those marked ``+``. Omit the markers
when copying lines into Python.

All distances are in metres. The cylinder extends along the invariant
z axis, marked by ``inf``. The transmitter and receiver stay in the same
positions in all three runs. A time window in seconds keeps the duration
fixed even when the solvers take different time steps.

.. code-block:: python

   from math import inf
   import gprMax as g

   size = (0.160, 0.120, inf)
   step = (0.004,) * 3
   scene = g.Scene()
   scene.add(g.Domain(p1=size))
   scene.add(g.DomainMode("TM"))
   scene.add(g.Discretisation(p1=step))
   scene.add(g.PMLThickness(thickness_m=0.016))
   scene.add(g.TimeWindow(time=1e-9))

   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
   scene.add(g.HertzianDipole((0.028, 0.060, inf), "z", "pulse"))
   scene.add(g.Rx((0.132, 0.060, inf), outputs=["Ez"]))

   cylinder = g.Cylinder(p1=(0.080, 0.060, 0), p2=(0.080, 0.060, inf),
                         r=0.018, material_id="pec")
   scene.add(cylinder)
   scene.add(g.GeometryView(p1=(0, 0, 0), p2=size, dl=step,
                            filename="cells", output_type="n"))

   print(scene.validate())
   g.run(scenes=[scene], outputfile="fdtd", geometry_only=False)

Compare the :ref:`settings <solver-preflight>` printed by
``scene.validate()`` on each run. This example uses TM fields and records
``Ez`` at ``rxs/rx1/Ez`` in ``fdtd.h5``, ``dgtd.h5`` and ``coupled.h5``.
For TE fields, use ``DomainMode("TE")`` and choose a compatible source
and receiver component.

To use DGTD throughout the model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Replace the domain and the Yee material view. DGTD writes its own mesh.
The cylinder, source and receiver stay on the scene. The new output name
keeps the original ``fdtd.h5`` for comparison.

.. code-block:: diff

   - scene.add(g.Domain(p1=size))
   + scene.add(g.DGTDDomain(p1=size))  # Required for standalone DGTD.

   - scene.add(g.GeometryView(p1=(0, 0, 0), p2=size, dl=step,
   -                          filename="cells", output_type="n"))
   + scene.add(g.DGTDMesh("coarse", max_frequency=6e9, max_size=0.008,
   +                      geometry_order=2))  # Optional. Overrides automatic sizing.
   + scene.add(g.DGTDSolver(  # Optional. Defaults to P2 and LTS-AB3.
   +     field_order=2, time_integrator="lts-ab3"))

   - g.run(scenes=[scene], outputfile="fdtd", geometry_only=False)
   + g.run(scenes=[scene], outputfile="dgtd", geometry_only=False)

For the simplest switch, remove the Yee-only ``GeometryView`` and omit
both optional calls. gprMax sizes the mesh automatically and uses
**P2 elements with LTS-AB3**. ``scene.validate()`` previews these choices
and ``g.run()`` reports the settings it selected. For this 3 GHz Ricker
pulse, automatic sizing uses the ``normal`` preset at 12 GHz. The optional
mesh above uses ``coarse`` at 6 GHz, so expect a different triangle count.

If all commands are shared, changing the domain alone is enough.
See the :ref:`free-space calculation <solver-shared-model>` and the
:ref:`command table <solver-commands>`. An explicit ``DGTDMesh`` takes
over element sizing. Choose a design frequency that covers your signal
band. Keep ``Discretisation`` for the dipole strength and any PML depths
given in cells. Strict validation can flag the unused sizing role.

The cylinder retains its 18 mm radius because we reused the original
shape. For voxel inputs, recover the original shapes, STEP assembly or
Gmsh geometry before meshing. See :ref:`dgtd-import`. Preview small gaps,
material interfaces and the outer absorbing layer. Move any point source
on an ambiguous interface into the intended material. See :doc:`DGTD`.

To use DGTD only around the target
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Start from the original FDTD script. Keep ``g.Domain``, the transmitter
and the receiver on the Yee grid. Move the cylinder into the subgrid
and add the subgrid to the scene. Remove the material view to keep
the original ``cells.vtkhdf``.

.. code-block:: diff

   - scene.add(cylinder)
   - scene.add(g.GeometryView(p1=(0, 0, 0), p2=size, dl=step,
   -                          filename="cells", output_type="n"))
   + insert = g.SubGridDGTD(p1=(0.048, 0.028, 0),
   +                        p2=(0.112, 0.092, inf), id="insert")  # Required.
   + insert.add(cylinder)  # Required for the target run.
   + insert.add(g.DGTDMesh("coarse", max_frequency=6e9, max_size=0.008,
   +                       geometry_order=2))  # Optional. Overrides automatic sizing.
   + insert.add(g.DGTDSolver(  # Optional. Defaults to P2 and LTS-Verlet.
   +     field_order=2, time_integrator="lts-verlet"))
   + scene.add(insert)  # Required to couple the subgrid to the Yee grid.

   - g.run(scenes=[scene], outputfile="fdtd", geometry_only=False)
   + g.run(scenes=[scene], outputfile="coupled", geometry_only=False)

Without the two optional calls, gprMax again selects ``normal`` at 12 GHz
for this pulse and uses **P2 elements with LTS-Verlet** in the subgrid.
Look for ``insert.DGTDMesh``
and ``insert.DGTDSolver`` in the settings report. The Yee grid keeps
its original spacing and time step.

Both conversions use a single initial mesh. To let a short pilot run
identify where smaller elements would help, add ``mesh_refinement=True``
to either ``DGTDSolver`` call. See :ref:`dgtd-mesh-refinement`.

Place the subgrid corners on Yee grid planes. Here the x coordinates
of 48 and 112 mm correspond to planes 12 and 28 on the 4 mm grid.
Air fills both sides of the interface. For a buried pipe, fill the
subgrid with the same soil as the host before adding the pipe.
Leave enough exterior Yee rows for the selected matching profile.
If you move a dipole into the subgrid, specify its
:ref:`DGTD moment <solver-units>`. The subgrid does not convert its
amplitude using the host spacing. See :doc:`DGTD_subgrid` for matching
profiles, scan checks and output locations.

For :ref:`several subgrids on one Yee grid <dgtd-multiple-subgrids>`,
add a separate ``SubGridDGTD`` for each region. Give each one a unique
ID and leave enough space between them for both matching stencils.
Keep a single ``TimeWindow`` on the host.

**Check the empty subgrid.** Make these changes to a copy of the
original FDTD script to run it without the cylinder.

.. code-block:: diff

   - scene.add(cylinder)
   - scene.add(g.GeometryView(p1=(0, 0, 0), p2=size, dl=step,
   -                          filename="cells", output_type="n"))

   - g.run(scenes=[scene], outputfile="fdtd", geometry_only=False)
   + g.run(scenes=[scene], outputfile="yee_empty", geometry_only=False)

In a copy of the subgrid script, remove the cylinder but keep the insert.

.. code-block:: diff

   - insert.add(cylinder)  # Required for the target run.

   - g.run(scenes=[scene], outputfile="coupled", geometry_only=False)
   + g.run(scenes=[scene], outputfile="coupled_empty", geometry_only=False)

Both runs sample ``Ez`` at the same Yee time steps. Compare the traces
after running both scripts.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("yee_empty.h5") as output:
       reference = output["rxs/rx1/Ez"][:]
   with h5py.File("coupled_empty.h5") as output:
       difference = output["rxs/rx1/Ez"][:] - reference

   relative_difference = np.linalg.norm(difference) / np.linalg.norm(reference)
   print(f"Relative trace difference = {relative_difference:.2%}")

The receiver is beyond the insert, so this measures the change in the
transmitted pulse. To check reflections, place a probe on the transmitter
side in both runs.

To return to FDTD
^^^^^^^^^^^^^^^^^

Reverse the diff for your chosen solver. Remove its ``+`` lines and
restore its ``-`` lines. For standalone DGTD this restores ``g.Domain``.
For a subgrid it puts the cylinder back on the Yee scene.

Before running the restored script, change the output name so you can
compare the receiver trace with the original.

.. code-block:: diff

   - g.run(scenes=[scene], outputfile="fdtd", geometry_only=False)
   + g.run(scenes=[scene], outputfile="yee_restored", geometry_only=False)

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("fdtd.h5") as original, h5py.File("yee_restored.h5") as restored:
       np.testing.assert_allclose(original["rxs/rx1/Ez"][:], restored["rxs/rx1/Ez"][:])

If you placed sources or receivers inside a DGTD region, move them back
onto the scene and check the source units again. Choose a Yee spacing
that resolves the shortest wavelength and the smallest feature of interest.
For CAD, voxelise the original assembly with :doc:`inc_STEPtoVoxel`.
When comparing different solvers, refine each mesh independently and
compare a physical measurement at :ref:`common times <solver-shared-model>`.

.. _solver-sphere-comparison:

Check sphere scattering against Mie theory
------------------------------------------

How much accuracy can you gain by fitting only the region around the
target? To measure this, we replace the 2D cylinder with a 3D perfectly
conducting sphere of radius 16 mm in air. Mie theory gives an analytical
reference for its radar cross section (RCS) from 2 to 5 GHz.

For this sphere, adding a **DGTD subgrid** reduced the root mean square
(RMS) error across the band from **8.3090% to 0.0899%** while keeping
the surrounding Yee grid. **Standalone DGTD** gave the lowest RMS error
at **0.0298%**. Both fitted models met the accuracy targets.

.. list-table:: Relative error in linear RCS over both principal planes
   :class: api-parameters
   :header-rows: 1
   :widths: 25 33 14 16 12

   * - Model
     - Mesh
     - Band RMS
     - Worst frequency error
     - Result
   * - FDTD
     - 0.625 mm Yee cells
     - 8.3090%
     - 10.4353%
     - Fail
   * - DGTD
     - 22,700 curved and straight tetrahedra
     - 0.0298%
     - 0.0377%
     - Pass
   * - FDTD with a DGTD subgrid
     - 0.625 mm Yee cells and 1,260 tetrahedra in a 40 mm cube
     - 0.0899%
     - 0.1384%
     - Pass

.. figure:: ../../images_shared/solver_sphere_comparison.png
   :alt: The fitted models follow the Mie pattern at 5 GHz and stay below the 0.2 percent error limit at all seven frequencies.

   At 5 GHz the two fitted solutions nearly coincide with the Mie
   curve in the x-y plane. The logarithmic plot on the right separates
   their errors. The dashed line marks the limit at each frequency.

The test requires an RMS error of **at most 0.1%**
across seven frequencies and an error of **at most 0.2% at each
frequency**. The second limit catches a large error at a single
frequency that the average could hide. Standalone DGTD had its largest
error at 2 GHz. The coupled model had its largest error at 5 GHz,
where the exterior grid has the fewest cells per wavelength.

The standalone model also needs a resolution check. At a 7 GHz mesh
design frequency, 18,404 tetrahedra gave a band RMS error of 0.0845%.
The 2 GHz error of 0.2113% exceeded the per-frequency limit. Raising
the design frequency to 8 GHz reduced the worst error to 0.0377%.
Both runs use the same pulse, observation surface and time window.

Why refine the surrounding grid?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In FDTD the curved wall follows the steps of the Yee cells. In the
coupled model the tetrahedra follow the wall, but the scattered wave
still crosses the coupling interface and travels through Yee cells
to the measurement surface. Refining only the sphere mesh can leave
a substantial error in the recorded pattern.

To test this, keep the DGTD mesh settings fixed and halve the Yee
spacing from 1.25 to 0.625 mm. The coupled RMS error falls from
**0.2826% to 0.0899%**. The largest error falls from 0.4350% to
0.1384%. Over the same refinement, the FDTD RMS error falls from
16.9640% to 8.3090%. The smaller cells also shorten the Yee time
step. This test measures the combined effect of refining the host
and the interface.

The fine host contains eight times as many cells as the coarse host
before adding the DGTD subgrid. For this single sphere, standalone DGTD
gives the smallest error. A subgrid is useful when the rest of an
existing Yee model needs to stay on its Cartesian grid. Check both
resolutions against the accuracy your measurement requires.

Reproduce the comparison
^^^^^^^^^^^^^^^^^^^^^^^^

Run from a source checkout or a workspace created with
``python -m gprMax.examples copy``. Choose a new output directory.
The fine Yee grid has 192 cells along each axis. Omit ``--gpu 0``
for CPU execution. Omit ``--check-resolution`` to skip the three
coarser controls.

.. code-block:: console

   python examples/rcs/pec_sphere/compare_solvers.py --gpu 0 --check-resolution --output sphere-comparison

Alternatively, save :download:`compare_solvers.py <../../examples/rcs/pec_sphere/compare_solvers.py>`
and :download:`plot_pec_sphere_rcs.py <../../examples/rcs/pec_sphere/plot_pec_sphere_rcs.py>`
in the same directory and run the first script there. The script reports
a pass or fail for each configuration. A failed accuracy check still
produces output so you can examine where the error arises.

* ``timings.csv`` contains the solve time, elapsed time and errors for
  each run. Use ``--repeat 3`` to measure median times on your hardware.
* ``angular_rcs.csv`` contains the first run of each configuration and
  the Mie reference in square metres. Compare it with the
  :download:`recorded angular data <_includes/solver_sphere_rcs.csv>`.
* ``solver_sphere_comparison.png`` compares the three main models.

The recorded calculations used double precision on NVIDIA TITAN RTX
GPUs with Gmsh 4.15.2. Changing the mesh generator or its version can
change the elements and the measured errors.

What stays fixed across the three models?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The sphere is centred in a 120 mm cube with a 15 mm absorbing layer.
A 3.5 GHz Ricker pulse travels along +x with electric field along z.
A 70 mm total-field/scattered-field box encloses the target. An 80 mm
near-to-far-field surface records the scattered wave. Each run requests
2.4 ns of physical time. The solver determines the time step.

Both fitted models use cubic fields and cubic geometry (P3/Q3).
Standalone DGTD uses an 8 GHz mesh design frequency. An 88 mm vacuum
partition keeps the tetrahedra on both sides of the fitted observation
surface clear of the absorber. In the coupled model the sphere belongs
to a subgrid with a 7 GHz mesh design frequency. The host supplies the plane wave and
the monitor. The subgrid uses :ref:`broadband phase matching
<dgtd-interface-matching>`. These placements are visible in the scene
builder below.

.. literalinclude:: ../../examples/rcs/pec_sphere/compare_solvers.py
   :language: python
   :start-at: CASES =
   :end-at: return scene

How the errors are calculated
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

At each frequency, sample the x-y and x-z planes from forward (0°)
to backward (180°) scattering in 3° steps. Compare the 61 directions
in each plane with the perpendicular and parallel Mie solutions,
respectively. Concatenate the two cuts into one 122-component vector
:math:`\sigma_f` in square metres. Use linear values for the norm,
even when plotting the pattern in dBsm.

.. math::

   e_f = 100\,\frac{\lVert \sigma_f - \sigma_f^{\mathrm{Mie}}\rVert_2}
                    {\lVert \sigma_f^{\mathrm{Mie}}\rVert_2},
   \qquad e_{\mathrm{RMS}} = \sqrt{\frac{1}{7}\sum_f e_f^2},
   \qquad e_{\max} = \max_f e_f.

Each of the seven frequencies from 2 to 5 GHz in 0.5 GHz steps has
equal weight. The worst-frequency error bounds the angular norm at
those samples. Individual directions, especially near a null, can have
larger relative errors.

.. _solver-shared-model:

Compare two solvers at fixed physical times
-------------------------------------------

To isolate the effect of switching solvers, remove the cylinder from
the 2D model and compare the pulses in free space. Does the pulse
reach the receiver at the same time and with the same amplitude when
only the domain constructor changes? This program uses automatic DGTD
mesh sizing. Run the Yee script in a fresh directory.

Both models launch a z-directed pulse in air and record ``Ez`` 40 mm
away. The explicit spacing gives both models the same dipole conversion
and a 20 mm absorbing layer on each active face. A physical time window
keeps the requested duration fixed. The final sample times can differ.

.. code-block:: python

   from math import inf
   import gprMax as g

   size = (0.160, 0.120, inf)
   spacing, prefix = 0.002, ""

   scene = g.Scene()
   scene.add(g.Domain(p1=size))
   scene.add(g.DomainMode("TM"))
   scene.add(g.Discretisation(p1=(spacing,) * 3))
   scene.add(g.PMLThickness(thickness_m=0.020))
   scene.add(g.TimeWindow(time=1e-9))
   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
   scene.add(g.HertzianDipole((0.060, 0.060, inf), "z", "pulse"))
   scene.add(g.Rx((0.100, 0.060, inf), outputs=["Ez"], id="probe"))
   g.run(scenes=[scene], outputfile=prefix + "yee")

Make these two changes to a copy and run it again.

.. code-block:: diff

   - scene.add(g.Domain(p1=size))
   + scene.add(g.DGTDDomain(p1=size))  # Required for standalone DGTD.

   - g.run(scenes=[scene], outputfile=prefix + "yee")
   + g.run(scenes=[scene], outputfile=prefix + "dgtd")

Compare the two traces at the Yee sample times. Run this as a separate
script in the same directory.

.. code-block:: python

   import h5py
   import numpy as np

   prefix = ""

   with h5py.File(prefix + "yee.h5") as output:
       field = output["rxs/rx1/Ez"]
       yee = field[:]
       dt = field.attrs["SampleInterval"]
       t = field.attrs["TimeSampleOffset"] + np.arange(yee.size) * dt

   with h5py.File(prefix + "dgtd.h5") as output:
       field = output["rxs/rx1/Ez"]
       dgtd = field[:]
       dt = field.attrs["SampleInterval"]
       td = field.attrs["TimeSampleOffset"] + np.arange(dgtd.size) * dt

   keep = (td[0] <= t) & (t <= td[-1])
   difference = yee[keep] - np.interp(t[keep], td, dgtd)
   relative_difference = np.linalg.norm(difference) / np.linalg.norm(yee[keep])
   print("Relative L2 difference", relative_difference)

To repeat at 4 mm, change the spacing and output prefix in both solver
scripts. The prefix keeps the two sets of results separate.

.. code-block:: diff

   - spacing, prefix = 0.002, ""
   + spacing, prefix = 0.004, "coarse_"

Then select the coarse results in the comparison script.

.. code-block:: diff

   - prefix = ""
   + prefix = "coarse_"

**Check the comparison.** Inspect ``coarse_yee.h5`` and ``coarse_dgtd.h5``
for the 4 mm run, then ``yee.h5`` and ``dgtd.h5`` for the 2 mm run.
The layers stay 20 mm thick while the spacing halves.
A CPU run gave relative differences of 0.0094 and 0.0024 respectively.
The decrease shows closer agreement at this probe as the two
meshes are refined. It does not measure either solver's absolute error.
The interpolation uses only the shared time interval. A zero reference
trace makes this relative measure undefined. Check the active components
and extend the window if the wave has yet to reach the probe.

.. _solver-preflight:

What to check before changing the domain
----------------------------------------

Call ``scene.validate()`` on both versions. Examine the effective spacing,
PML and ignored options. Preview checks the declarations. Source placement,
material interfaces and the actual port boundaries can still fail during a
build. Run a small model through output before starting a scan.

.. list-table:: Changes that affect a shared model
   :class: api-parameters
   :header-rows: 1
   :widths: 25 38 37

   * - Input
     - What can change
     - Portable choice
   * - A one-cell finite thickness
     - Yee can infer a 2D model. DGTD treats finite bounds as 3D.
     - Use ``inf`` along the invariant axis and set TM or TE explicitly.
   * - No ``Discretisation``
     - Yee infers spacing and defaults to a ten-cell PML. Native DGTD
       defaults to a closed box. Dipole strength conventions also change.
     - Give all three spacings and specify the absorbing layers.
   * - A PML count without a spacing
     - A Yee count and a count of median DGTD mesh edges can give
       different depths. The DGTD layers may fill the entire domain.
     - Supply the spacing or specify depths in metres that fit the grid.
   * - Current outputs without a spacing
     - A Yee cell defines a current loop. A DGTD mesh supplies no
       unique rectangular loop.
     - Specify the reference spacing for both solvers. In a native
       DGTD model give ``Rx`` explicit ``current_loop`` dimensions.
   * - Metric PML on an anisotropic grid
     - Yee requires whole-cell depths on active faces. Both solvers
       disregard invariant and symmetry faces.
     - Use a scalar that fits every active spacing or six depths in
       the order x0, y0, z0, xmax, ymax, zmax.
   * - Sampled input without a time axis
     - A list of amplitudes can have the wrong length on the new clock.
       A file without times can move a pulse even when both runs succeed.
     - Give ``Waveform`` its ``user_time`` array in seconds. For
       ``ExcitationFile`` use an explicit leading ``time`` column in seconds.
   * - A line of receivers
     - DGTD requires a zero invariant step and finite active endpoints.
       A zero step on a varying axis needs a standalone ``Discretisation``.
     - Use finite active endpoints and positive steps on varying axes.
       For a line along x use ``dl=(dx, 0, 0)`` with fixed y and z.
   * - A dipole on a material interface
     - A valid Yee edge can correspond to an ambiguous DGTD point.
     - Put the source strictly inside one material and away from the PML.
   * - An eigenmode port
     - A truncated Yee aperture can have endpoints away from physical walls.
       A closed DGTD aperture needs identifiable rims.
     - Span real walls or design an open aperture with full verification
       and clearance for the larger windows.
   * - A closed radiation surface
     - A point source on or outside the surface invalidates a closed
       antenna measurement. The solvers check the source position.
     - Enclose each radiator and keep the integration surface in a
       homogeneous source-free region.

Keep a measured pulse on the same clock
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose a measurement contains one sample every 2 ps. Use the measured
times even if the number of values happens to match the current model.
The peak in this example stays at 6 ps on either solver's input time
axis. The sampled fields can still differ if the time step is too large
to resolve the pulse.

.. code-block:: python

   import gprMax as g
   import numpy as np

   samples = np.array([0.0, 0.1, 0.5, 1.0, 0.5, 0.1, 0.0])
   seconds = np.arange(samples.size) * 2e-12
   pulse = g.Waveform(wave_type="user", id="measured",
                      user_values=samples, user_time=seconds)

   # An equivalent input for ExcitationFile
   np.savetxt("pulse.txt", np.column_stack((seconds, samples)),
              header="time measured", comments="")

Add either ``pulse`` or ``g.ExcitationFile(filepath="pulse.txt")`` to
the scene and refer to ``waveform_id="measured"`` on the source. Specify
a design frequency for mesh sizing when the signal has no analytic band.
Without times, a file is padded or truncated to the simulation clock.
A ``user_values`` array without times must match the number of samples
exactly. Neither convention preserves the pulse duration across changes
in step size.

Preview the selected settings
-----------------------------

Call ``scene.validate()`` before a large calculation. It returns a
``SceneReport`` after checking the domain and numerical declarations without
allocating fields or generating a mesh. Import ``SceneReport`` and
``SceneSettingsWarning`` from ``gprMax.scene_settings``.

The preview checks the requested time or iteration count on both domains.
On a Yee grid it also gives the sample budget and the time of the last
sample. A physical window rounds up to a whole interval, so that sample
can be slightly later than the requested end. On DGTD the mesh determines
the time step. The terminal reports the sample budget after meshing.

Replace the run call in the :ref:`free-space example <solver-shared-model>`
to preview the settings. Switch the domain to see which numerical
controls each solver uses.

.. code-block:: diff

   - g.run(scenes=[scene], outputfile=prefix + "yee")
   + scene.add(g.DGTDMesh(max_frequency=12e9, max_size=0.003))
   + scene.add(g.DGTDSolver(field_order=3, time_integrator="rk4"))
   + report = scene.validate()
   + print(report.settings, report.defaults, report.ignored)

On DGTD these declarations choose the mesh and time integrator. On FDTD
they are inactive and the existing Yee spacing still determines the grid.
The order in which you add commands to the scene does not affect this
selection. Assign each active setting once, either on the scene or on the
domain. Add the settings for a DGTD subgrid to its own ``SubGridDGTD``.
When the subgrid uses ``interface_matching="auto"``, the preview reports
the policy. The terminal and output file give the selected profile once
the mesh and clearance to nearby objects are known.

``run`` issues a grouped ``SceneSettingsWarning`` for a Python scene when
it supplies numerical defaults or ignores a setting. The warning includes
effective values and remains visible at quiet log levels. A geometry-fixed
scan reuses the initial selection. Use ``scene.validate(strict=True)`` or
``g.run(..., strict=True)`` to make ignored settings errors. Automatic
choices still work in strict mode. Incompatible physical declarations
and duplicate active commands are errors in either mode. Device, material
and mesh checks continue during the build.

The run report includes field precision. ``cpu_precision`` and
``gpu_precision`` set Yee storage on the selected device. Standalone DGTD
uses ``DGTDSolver(precision=...)``. On CPU and CUDA the native DG fields
use double precision. Mixed precision stores the fields in single precision
and evaluates operators in double precision. Metal defaults to single precision.
Use ``gpu_precision="double"`` for double fields on hybrid Metal/OpenMP, or
``DGTDSolver(precision="mixed")`` for mixed standalone storage.

.. _solver-units:

Shared units and defaults
-------------------------

* Use metres and seconds. One argument to either domain gives its extent
  from the origin. For 2D use ``inf`` for the invariant axis and specify
  ``DomainMode("TM")`` or ``DomainMode("TE")``. Give all three spacings,
  including the thickness represented by one invariant layer. A finite
  Yee domain with one cell along one axis selects TM. An explicit
  ``DomainMode("3D")`` in that case triggers an ignored-setting warning.
  Use at least two cells along every active axis.
  If the extent rounds to a different size on a Yee grid, the settings
  warning shows the requested and realized dimensions in metres.
* With ``Discretisation``, automatic DGTD sizing uses the ``normal`` preset
  and limits element size to twice the smallest active spacing
  :math:`\Delta_{\min}`. The :ref:`design band <dgtd-args-mesh>` also
  limits size in each material. When no band is available, a warning
  gives the nominal free-space frequency :math:`c/(10\Delta_{\min})` used
  for sizing. An explicit ``DGTDMesh`` or an imported ``.msh`` takes
  precedence over automatic sizing.
* On Yee and on DGTD with a reference spacing, the default PML has ten
  cells on each active, unsymmetrized face. Without a reference spacing,
  standalone DGTD defaults to zero PML thickness. An explicit count then
  measures median mesh edge lengths.
  ``PMLThickness`` converts counts to physical depth per axis using the
  reference spacing. DGTD uses Cartesian UPML within the domain. Set zero
  thickness for a closed PEC domain. A simple unnamed scene-level
  formulation for the other solver falls back to the native formulation
  with a warning. Incompatible custom profiles require an explicit choice.
* On either domain with a reference spacing, the direction of
  ``DiscretePlaneWaveVector`` is proportional to
  ``(mx/dx, my/dy, mz/dz)``. In native DGTD it follows ``m_vec``.
  The preview shows the normalized vector. DGTD preserves physical scan
  increments. Yee steps are rounded to cells and reported in metres.
* For standalone DGTD with a reference spacing, gprMax multiplies the
  electric dipole current by one edge length to obtain its moment. The
  magnetic dipole already specifies a moment. In 2D both moments are
  divided by the invariant thickness. Inside a DGTD subgrid or on a
  standalone domain without a reference spacing, supply the moments
  directly. See :ref:`dgtd-point-dipoles` for units and source placement.
* Use ``TimeWindow(time=...)`` to compare the same physical duration.
  ``TimeStepStabilityFactor`` scales each solver's own default step.
  The DGTD report shows the factor and the resulting Courant number.
  A nondefault ``lts_levels`` has no effect with ``rk4``, ``ab3`` or
  ``verlet`` and triggers an ignored-setting warning.
  Interpolate receiver traces using their ``SampleInterval`` and
  ``TimeSampleOffset`` attributes before comparing. DGTD records the
  reference spacing in ``/dgtd`` as ``reference_spacing_m``.

Without an explicit Yee spacing, the Python API uses the pitch recorded
in ``GeometryObjectsRead`` files, or estimates an initial resolution from
the source and analysis bands, media and selected geometry features. The
estimate targets ten cells per shortest estimated material wavelength.
It allows space for PMLs and rounds up the cell count to fit each active
extent. The invariant layer uses the smallest active spacing. With neither
a band nor a recorded voxel pitch, supply ``Discretisation`` explicitly.
Inspect the reported memory requirements, refine at small gaps and compare
at least two resolutions. Automatic sizing cannot establish mesh convergence.

To pass the mesh and solver directly to the domain, replace the domain
line in the :ref:`free-space example <solver-shared-model>`.

.. code-block:: diff

   - scene.add(g.DGTDDomain(p1=size))  # Required for standalone DGTD.
   + scene.add(g.DGTDDomain(
   +     p1=size,
   +     mesh=g.DGTDMesh(max_frequency=12e9, max_size=0.003),
   +     solver=g.DGTDSolver(time_integrator="rk4", courant=0.6),
   + ))

An explicit mesh wins over automatic sizing. Choose either an explicit
Courant factor or ``TimeStepStabilityFactor``. Without ``Discretisation``,
native DGTD conventions apply, including integrated dipole moments and
mesh-based PML counts and zero PML when omitted. Two corners allow a
translated domain. For a Yee model containing a DGTD subgrid use
:doc:`DGTD_subgrid`.

.. _shared-convergence:

Stopping when the transient has settled
---------------------------------------

By default both domains run to the requested ``TimeWindow``. For a pulse
with a long decay, set a generous upper bound and add one convergence
policy to the scene. Apply these changes to the Yee script in the
:ref:`free-space example <solver-shared-model>`. The same policy works
with either domain.

.. code-block:: diff

   - scene.add(g.TimeWindow(time=1e-9))
   + scene.add(g.TimeWindow(time=6e-9))

   - g.run(scenes=[scene], outputfile=prefix + "yee")
   + scene.add(g.Convergence(frequencies=(2e9, 3e9, 4e9)))
   + g.run(scenes=[scene], outputfile="pulse")

Read the stopping reason and sample counts from the output.

.. code-block:: python

    import h5py

    with h5py.File("pulse.h5", "r") as out:
        domain = out["dgtd"] if "dgtd" in out else out
        stop = domain["convergence"].attrs
        print(stop["reason"], stop["completed_samples"], stop["requested_samples"])

For example, a CPU run of this Yee model reported ``converged 636 1273``.
The completed count can change with the grid, time step and tolerances.

The default policy requires **both** of the following for three consecutive
intervals after significant drive activity, ``min_time`` and any requested
snapshots.

* The sum of electric and magnetic field energy divided by its largest
  sampled value is at most ``energy_tolerance=1e-6``.
* The worst relative change of the cumulative complex DFT between
  checkpoints is at most ``dft_tolerance=1e-3``. Each channel is compared
  against its own spectral scale. A change in phase counts.

For a receiver or a recorded terminal, give frequencies in Hz. If omitted,
the scene uses the eigenmode and frequency-transform bins when available,
otherwise it uses active analytical source frequencies. Specify the analysis
frequencies for sampled waveforms and impulses. Port waves and surface
transforms always use their own bins. A dark monitor alone cannot trigger a
stop. A continuous drive generally runs for the full window.

On CUDA and Metal Yee grids, each check reduces field energy and source
activity on the GPU, including matched guides and impedance-wall histories.
CUDA and native single-precision Metal also reduce surface DFTs on
the GPU when memory permits a copy of the preceding spectrum.
Otherwise the host compares the spectra from the first check onward. The host handles the new receiver samples, terminal
histories and the final stopping decision.

Set ``interval`` in seconds to change the check spacing. The default is one
period of the lowest positive monitored frequency, rounded up to a sample.
For example, ``g.Convergence(interval=1e-10, consecutive=4, min_time=2e-9,
frequencies=(10e9,))`` requires four successful checks after 2 ns or the
end of the excitation, whichever is later. FDTD GPU checks synchronize
with the host at each checkpoint. Very short intervals can cost
more than the steps saved. Check a longer reference run when weak late
echoes matter. A reflection close to the precision limit can keep the
relative DFT change above tolerance for the full window. The tolerances
measure recent changes. Use an independent reference to assess accuracy.

Read ``Iterations`` for the completed sample count. The HDF5 group
``/convergence`` on FDTD or ``/dgtd/convergence`` on DGTD contains
``reason`` (``converged`` or ``time_window``), requested and completed
counts, frequencies, check times, energy, DFT changes and the pass history.
See :doc:`output` for the timing of the recorded quantities.

A policy nested inside ``DGTDSolver`` is specific to DGTD and follows
the same frequency inference rules as a scene-level policy.

Use a standalone grid. On FDTD, convergence supports receivers, 3D voltage
terminals, passive networks with optional excitation, eigenmode ports and
rectangular frequency-domain NTFF or KSIR transforms. A 2D Yee voltage
source has no automatic terminal monitor. Add an ``Rx`` to check a trace
or use the bins of a port or frequency transform. Fixed windows are
required for coupled subgrids, domain-decomposed MPI, studies, active
networks, transmission lines, magnetic frills, SAR, radiometry,
time-domain transforms and pre-recorded incident surfaces.

For radar cross section, both ``NTFFFrequencyTransform`` and
``KSIRFrequencyTransform`` accept ``rcs_incident_floor_db=-40``. This
masks bins with weak excitation relative to the full incident spectrum.
Omitting the setting preserves the Yee nonzero-power check and the DGTD
solver threshold (default −40 dB).

Matched ports at an interface
-----------------------------

Both domains accept a matched termination on the eigenmode port. For a
separate 3D guide, the following port places the reference plane on the
lower z face. Disable the main PML on that face and add ``feed`` to the
guide scene alongside its band and excitation.

.. code-block:: python

    feed = g.EigenmodePort(
        port=1, p1=(0, 0, 0), p2=(0.02286, 0.01016, 0),
        direction="+", modes=1, matched=True,
    )

Use ``matched={"length_cells": 40, "pml_cells": 16}`` to tune the
auxiliary guide or ``matched=False`` to keep a physical feed. Both solvers
take these settings directly on ``EigenmodePort``.

Automatic tracking on either solver can insert extra frequencies for low
overlap or a high interpolated Maxwell residual while
preserving the DFT bins on ``EigenmodeBand``. Use the port's ``anchors``
for initial solves. ``EigenmodeExcitation.frequency`` and
``EigenmodeExcitation.frequencies`` are ignored with a warning. Set
``tracking="legacy"`` for the older FDTD tracking method. Manual degenerate
groups select that method unless automatic tracking is requested explicitly.
DGTD always tracks automatically and solves its finite-element equations
at every measurement bin. Both solvers accept ``tracking_config`` on the port.
On either domain, set ``mode_solver="cuda"`` or ``mode_solver="metal"``
on a 2D or 3D port to use the :ref:`GPU mode solver <dgtd-cuda-modes>`.
The default is CPU, even when time stepping runs on the GPU.

On a standalone Yee grid, CPU, CUDA and Metal support 2D matched guides and
passive surface-impedance walls. A matched aperture crossing an impedance
wall must lie on an internal plane. The wall and filling can end at that
plane. See :ref:`virtual-waveguide` for the supported materials and
:ref:`sibc-port-aperture` for the size of the modal window.

Before switching from a legacy FDTD model, remove each separate
``g.VirtualWaveguide(...)`` declaration and set ``matched=True`` on the
corresponding port. Transfer any custom settings into the dictionary,
omitting ``port``. DGTD rejects separate declarations. FDTD still accepts
the legacy form with a ``FutureWarning`` and retains its internal-plane
requirement, two-sided uniformity check and original Yee sampling.
The Python ``VirtualWaveguide`` and hash ``#virtual_waveguide`` declarations
will be removed in gprMax 5.0. See :ref:`legacy-virtual-waveguide`.

The direction points into the device. The matched guide copies the
cross-section on that side, including transverse material changes. There
is no extra straight section to draw. The auxiliary source clearance is
internal to the guide. On a Yee grid the first device cell supplies the
half-step samples. On a conformal DG mesh the device elements touching
the aperture supply the material trace. Check the mesh at narrow gaps,
edges and tapers. A valid propagating mode and a resolved aperture are
still necessary.

Material behind a matched cut is detached over the aperture. To model a
real junction between two distinct guides, retain the junction on the
device side, or use the physical feed. The matched guide cannot infer an
independent input medium from geometry it replaces. See
:doc:`eigenmode_port` and :doc:`DGTD` for the placement, boundary and
backend limits and for CAD geometry support.

From a source checkout, run
``python -m examples.features.eigenmode_ports.matched_contact.matched_contact`` or download
:download:`matched_contact.py <../../examples/features/eigenmode_ports/matched_contact/matched_contact.py>`
to compare the two solvers on a dielectric-filled parallel-plate input
guide. The script puts the input port first at an air-to-dielectric cut
and then at the exterior face. It compares both results with the analytic
reflection from a second, physical junction 24 mm inside the device.

.. _solver-commands:

Where does each command go?
---------------------------

Choose the column for the object receiving the command. For standalone
FDTD or DGTD, start with ``scene.add(...)``. A coupled model uses **both**
of the last two columns. The **Yee host** column describes ``scene.add(...)``
and **Inside subgrid** describes ``subgrid.add(...)`` on a ``SubGridDGTD``.
Coordinates alone do not transfer a command from the host to the subgrid.

* **Accepted** means the solver uses the command. Some entries name its
  effect or the required owner instead.
* **Restricted** means the solver accepts only some configurations. The
  :download:`command map <_includes/solver_api.csv>` lists the conditions.
* **Ignored** means the setting appears in ``scene.validate().ignored``
  and a normal run warns. Pass ``strict=True`` to ``validate`` or ``run``
  to turn this into an error.
* **Rejected** means the placement or feature is unsupported. A check
  may happen when adding the object, preparing the model or running it.
  A successful preview does not check every physical constraint.

.. list-table:: Domain, mesh and time controls
   :class: api-parameters
   :header-rows: 1
   :widths: 30 14 21 15 20

   * - Command
     - FDTD
     - Standalone DGTD
     - Yee host
     - Inside subgrid
   * - ``Domain``
     - Required
     - Rejected
     - Required
     - Rejected
   * - ``DGTDDomain``
     - Rejected
     - Required
     - Rejected
     - Rejected
   * - ``SubGridDGTD``
     - Makes a coupled model
     - Rejected
     - One per subgrid
     - Rejected
   * - ``Discretisation``
     - Cell sizes
     - Reference spacing and automatic mesh sizing
     - Cell sizes
     - Rejected
   * - ``DGTDMesh``, ``DGTDSolver``
     - Ignored
     - Scene or domain
     - Ignored
     - Accepted
   * - ``DGTDMeshRefinement``, ``DGTDHPRefinement``
     - Ignored
     - Scene or solver
     - Ignored
     - In the subgrid solver only
   * - ``TimeWindow``
     - Accepted
     - Accepted
     - Host and all subgrids
     - Rejected
   * - ``TimeStepStabilityFactor``
     - Yee step
     - Scales default Courant factor
     - Yee step
     - Rejected
   * - ``Convergence``
     - Restricted
     - Scene or solver
     - Rejected
     - Rejected

On a bounded standalone DGTD domain an explicit ``DGTDMesh`` or a fixed
``.msh`` file disables the mesh sizing role of ``Discretisation``. Its
physical conversions still apply. The preview reports the unused sizing
role, so strict mode can flag even this partial change. Avoid combining
``TimeStepStabilityFactor`` with an explicit ``DGTDSolver(courant=...)``
on a standalone domain.

.. list-table:: Geometry, boundary conditions, sources and outputs
   :class: api-parameters
   :header-rows: 1
   :widths: 30 14 21 15 20

   * - Command
     - FDTD
     - Standalone DGTD
     - Yee host
     - Inside subgrid
   * - ``GmshGeometry``, ``STEPGeometry``
     - Rejected
     - Domain only
     - Rejected
     - Accepted
   * - ``Box``, ``Material``
     - Accepted
     - Accepted
     - Accepted
     - Accepted
   * - ``Edge``, ``MagneticEdge``, ``GeometryObjectsRead``, ``GeometryView``
     - Accepted
     - Rejected
     - Accepted
     - Rejected
   * - ``MagneticAveraging``, ``DispersiveAveraging``
     - Accepted
     - Ignored
     - Accepted
     - Rejected
   * - ``PMLThickness``
     - Outer grid
     - Outer domain
     - Outer grid
     - Rejected
   * - ``Waveform``, ``ExcitationFile``
     - Accepted
     - Accepted
     - Accepted
     - Shared with host
   * - ``HertzianDipole``, ``MagneticDipole``
     - Yee source
     - Check reference spacing
     - Yee source
     - Native DGTD moment
   * - ``Rx``, ``RxArray``, ``Snapshot``
     - Yee fields
     - DGTD fields
     - Yee fields
     - DGTD fields
   * - ``EigenmodePort``
     - Restricted
     - Restricted
     - Restricted
     - Restricted
   * - ``VirtualWaveguide``
     - Restricted
     - Rejected
     - Restricted
     - Rejected

For a matched DGTD guide use ``EigenmodePort(matched=True, ...)``. Check
the 2D and 3D restrictions before moving an aperture, terminal network or
far-field request.

.. rubric:: Check the DGTD subgrid mesh before running

This preview configures a 3 GHz mesh and second-order fields on one
subgrid. The two settings use the subgrid ID as a prefix in the report.

.. code-block:: python

   import gprMax as g

   scene = g.Scene()
   scene.add(g.Domain((0.09,) * 3))
   scene.add(g.Discretisation((0.003,) * 3))
   scene.add(g.PMLThickness(4))
   scene.add(g.TimeWindow(time=1e-9))
   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=1e9, id="pulse"))

   subgrid = g.SubGridDGTD((0.024,) * 3, (0.048,) * 3, id="insert")
   subgrid.add(g.DGTDMesh(max_frequency=3e9))
   subgrid.add(g.DGTDSolver(field_order=2))
   scene.add(subgrid)

   report = scene.validate(strict=True)
   print(report.settings["insert.DGTDMesh"])
   print(report.settings["insert.DGTDSolver"])

Moving the two ``subgrid.add(...)`` calls to ``scene.add(...)`` makes
strict validation fail. Without strict mode the host ignores both
commands and the subgrid uses its own defaults. The constructor arguments
``SubGridDGTD(..., mesh=..., solver=...)`` are equivalent to adding the
two settings to the subgrid.

.. rubric:: Look up any public command

Browse the :ref:`dgtd-api-reference` by task or use the downloadable table.

:download:`Download the complete command map (CSV) <_includes/solver_api.csv>`
and filter **Public name**. The map separates 2D and 3D for standalone
DGTD and for subgrids. **Restricted** means that only certain options,
dimensions, geometries or backends work. Check **Notes** for these limits,
the required owner and differences in units. **Nested** means to pass the
object as an argument to another command. **N/A** covers cases outside that
column, including result types and post-processing helpers.

The last columns give the call signature, accepted keyword names and
source locations. A valid keyword can still have solver-specific limits.

.. _dgtd-2d:

Two-dimensional models
======================

A structure with uniform geometry, materials and excitation along one axis
can be simulated on its cross section. Use a standalone ``DGTDDomain``
or embed a ``SubGridDGTD`` in a two-dimensional Yee domain. Both use three
fields per interpolation node and numerical fluxes on the three edges of
each triangle. The Yee live layer belongs to the host grid only.

Compare transverse magnetic (TM) and transverse electric (TE) pulses
with :ref:`two probes in air <dgtd-planar-pulse>` or a
:ref:`buried conductor <dgtd-buried-cylinder>`. For coupling to a Yee
grid, see :ref:`dgtd-2d-coupling`.
The :ref:`planar equations <dgtd-planar-theory>` explain how the three
active components are advanced.

Selecting the plane
-------------------

Set the upper extent of the invariant axis to ``inf``. The standalone lower
corner is finite. Supply explicit bounds for both native and imported
planar models. A DGTD subgrid extends from zero to ``inf`` on the same
axis as its host. Select the polarization once on the scene. A single
infinite extent defaults to TM. All finite DGTD bounds retain the 3D solver.

.. list-table:: Active components in the order stored in the standalone final field array
   :header-rows: 1

   * - Invariant axis
     - Coordinates in the plane
     - TM
     - TE
   * - x
     - y, z
     - Ex, Hy, Hz
     - Ey, Ez, Hx
   * - y
     - z, x
     - Ey, Hz, Hx
     - Ez, Ex, Hy
   * - z
     - x, y
     - Ez, Hx, Hy
     - Ex, Ey, Hz

Geometry and numerical controls
-------------------------------

* Use ``Box`` for a rectangle and a ``Cylinder`` parallel to the invariant
  axis for a disk. A ``Triangle`` with ``thickness=inf`` forms a triangular
  material region. A ``Plate`` with a PEC, PMC or impedance law forms
  an opaque segment.
  Declare overlapping regions in construction order.
* For ``GmshGeometry``, place the sheet in the physical plane. Physical
  surfaces identify materials. Physical curves identify boundary conditions.
  Use ``pec``, ``pmc``, ``interface``, a surface impedance ID or, on a
  coupled exterior, ``yee``.
  Generating from ``.geo`` supports grading and local refinement. Importing
  ``.msh`` preserves the supplied mesh.
* The field polynomial degree p ranges from 1 to 6 for standalone runs
  on CPU, CUDA and Metal, and from 1 to 4 for coupled regions. There are
  :math:`(p+1)(p+2)/2` nodes per element and :math:`p+1` nodes on an edge.
  Geometry degree q ranges from 1 to 3 and defaults to the smaller of p
  and 3 for generated meshes. Curved triangles use mapped mass, derivative
  and edge integrals. Materials can have diagonal constitutive tensors,
  electric and magnetic conductivity, and Debye, Lorentz or Drude poles.
* ``DGTDSolver`` accepts ``rk4``, ``ab3`` or ``lts-ab3`` for standalone
  runs. The default is ``lts-ab3``. Local time stepping uses powers of two
  and a short RK startup. Every triangle sharing a line source advances
  on the fine step, including the triangles on either side of a shared
  edge. A delayed pulse can start between two saved samples. Convergence
  waits for the scheduled excitation. The integrated polynomial for each rate spans
  the subintervals of the local step. The spatial operator is assembled
  once as a sparse matrix. Fields and polarization histories advance on
  OpenMP, CUDA or Metal. The default Metal fields are single precision.
* Use ``PMLThickness(thickness_m=...)`` in metres. The invariant pair of
  sides is disabled. The four physical sides use Cartesian coordinate
  stretching, including both stretches at a corner. Specify zero thickness
  for a closed PEC cavity. In a generated planar mesh, a thin metric
  layer can introduce an extra mesh line or local refinement at its
  entrance. In an imported mesh, check that the outer edges have
  adjoining triangles fully inside the layer. If no such triangle
  exists on a side, refine there or increase the thickness before
  rerunning. Check late-time decay separately.
* ``DGTDMeshRefinement`` controls a P1 pilot, local refinement targets and
  the maximum ratio of work to the original mesh. Each accepted remesh
  restarts at zero field. ``Convergence`` tests field energy per metre
  and changes in complex spectra during standalone time integration.
  Check spatial convergence separately by varying mesh spacing and p.
* For :ref:`dgtd-hp`, set ``hp_refinement=True`` on the solver.
  This uses a P2 pilot for local field orders and supports combined
  remeshing. The standalone planar solver packs the field nodes and
  material histories for time stepping on CPU, CUDA and Metal.

Diagnostics, ports and scattering
----------------------------------

With ``log_level=20``, check the polarisation and invariant axis in the
model header, followed by the triangle count, element orders and time
steps. Each tick of the standalone progress bar represents one output
sample, including the initial fields. Use ``hide_progress_bars=True``
for a plain text log. See :ref:`dgtd-terminal-progress` for the local
time stepping, convergence and coupled simulation summaries.

In a standalone output file, the ``/dgtd`` attributes ``dt`` and
``integration_dt`` give the sample interval and fine step in seconds.
``courant`` records the selected factor and ``lts_levels`` gives the
configured number of levels, or one for uniform stepping. For LTS-AB3,
``element_time_stride`` lists the step multiplier of each triangle and
``slow_triangles`` counts triangles with multipliers greater than one.
``physical_triangles`` excludes matched guide extensions.

Use global xyz positions, with ``inf`` on the invariant axis for a point.
The solver replaces ``inf`` with the coordinate of the active plane.
If you specify a finite coordinate it must lie on that plane.
Give ``RxArray`` a zero step on that axis. The bounds of a ``Snapshot``
must include the active plane, which forms a single layer in the file.
``SrcSteps`` and ``RxSteps`` move the respective points
in the physical plane. Inactive Cartesian receiver components read as zero.
The native mesh is in ``/dgtd`` with ``tri`` cells and ``edge`` boundaries.
The standalone ``final_fields`` array has shape ``(triangles, nodes, 3)``.
The ``field_components`` attribute identifies its channels. Native subgrid
receivers are under ``/dgtd/rxs``. Inspect ``SampleInterval`` and
``TimeSampleOffset`` for the time axis of each receiver channel.
Each line source records its ``units`` (A for electric current, V for
magnetic current) and ``input_scale``, the factor applied to its waveform.

On CUDA and Metal, planar domains and subgrids evaluate modal and plane-wave loads
on the device, including intervals that also contain a line current.
The device accumulates port and radiation spectra, samples receivers
and interpolates snapshots. A P1 mesh-refinement pilot returns one peak
score per triangle for mesh selection. The production run still returns
the final fields. For a planar cross section of a STEP assembly see
:ref:`dgtd-step`.

An ``EigenmodePort`` is a line normal to an in-plane axis. Set its
invariant coordinate to ``inf`` at both endpoints. The line FEM uses the
geometry nodes of the DG edges and a separate field order controlled by
``element_order``. Propagating modes carry 1 W/m. The only line symmetries
are ``C1`` and ``Cs``, with vector mirror parity in the latter case.
There is no two-dimensional irreducible representation for
``mode_polarizations``. Use ``EigenmodeBand``, ``EigenmodeExcitation``
and ``EigenmodeStudy`` for broadband port results. See
:ref:`dgtd-coherent-drives` and :ref:`dgtd-open-verification` for
simultaneous drives, convergence checks and open dielectric guides.
See :ref:`dgtd-mixed-precision` for standalone storage controls.

For a closed guide, terminate each end of the aperture on a PEC, PMC or
passive impedance wall. Use :ref:`dgtd-impedance2d` for resistive and
dispersive wall models. To attach an auxiliary guide behind the reference
line, set ``matched=True`` on the port. To customize the extension, use
a configuration like the following in a guide with a 0.1 m transverse span.

.. code-block:: python

    domain.add(g.EigenmodePort(
        port=1, p1=(0, 0, inf), p2=(0, 0.1, inf), direction="+", modes=1,
        matched={"length_cells": 24, "pml_cells": 10, "source_clearance_cells": 5},
    ))

Set all guide options on ``EigenmodePort``. DGTD rejects
the separate ``VirtualWaveguide`` used in legacy FDTD models. That FDTD
declaration will be removed in gprMax 5.0.

The guide repeats the material and mapped edge geometry of the line,
including its end walls. A layer is as thick as the median aperture edge
length. The remote PML absorbs waves travelling away from the device.
Only the reference line connects to the device. A remaining physical
trace behind the port is capped by PEC. Receivers sample the physical
mesh even where coordinates coincide. The ``matched_guides`` group gives
the auxiliary triangle ranges. A DGTD subgrid requires a lossless,
nondispersive guide fill and a seam inside the subgrid.

For a hard or resistive feed use ``VoltageSource`` with an active electric
component. For example, a TMz model accepts

.. code-block:: python

    domain.add(g.VoltageSource((0.02, 0.02, inf), "z", 50, "pulse", id="feed"))

The default gap is the containing triangle. With ``gap="feed_gap"`` and
``polarisation``, DGTD uses the entire tagged planar region and ignores
both points. In either case the voltage is minus the area-averaged axial
field times the gap length. For TE the length is the extent along the
polarisation axis. An in-plane TE feed can also use ``p1`` and ``p2`` for
a directed line integral. A TM feed uses a one-metre extrusion along
the invariant axis, so omit ``p2``. All terminal currents and powers
refer to that extrusion. DGTD warns for point and line feeds because
their effective width can change with mesh refinement. Use a named
area to keep the feed geometry fixed in the plane.

A positive resistance gives a Thevenin source with exact exponential
relaxation at each half step. Zero resistance constrains the voltage.
Inspect ``ports/feed`` or ``dgtd/ports/feed`` for a DGTD subgrid. For hard
sources, read ``time_current`` for the reaction-current times. The coupled
hard-current trace uses the first fine electric midpoint of each host interval.

For plane waves use an in-plane propagation vector and polarization
compatible with the selected fields. Place the closed total-field contour
and the near-to-far-field contour in a homogeneous lossless exterior away
from the absorber. The observation contour must strictly enclose every
active TF/SF contour. With local time stepping, the two cells on each
TF/SF edge use the fine integration step. The incident waveform is
tabulated on that clock. The contour DFT and its incident reference use
the synchronized output times. For a single incident wave use ``NTFFFarField`` with
``outputs=("scattering_width",)`` and in-plane observation directions.
The resulting ``fields/scattering_width`` is in metres. In a coupled
model, the host and all other subgrids must have no additional active
drives. For a transmitting line source, use field components instead
and keep the source strictly inside the observation contour.
Set ``rcs_incident_floor_db`` on ``NTFFFrequencyTransform`` to override the
solver's incident power threshold for this contour. The default is −40 dB
relative to the full-band peak. Read ``scattering_width_valid`` to identify
usable frequencies. Weaker bins contain ``NaN``.
With ``save_surface_dft=True``, the frequency group also reports
``net_surface_power``, the outward spectral flux through the contour
per metre along the invariant axis, in W s²/m.

Planar models on Apple Silicon
------------------------------

Install the Metal extra with
``python -m pip install -e ".[metal]"``. For either a standalone
domain or a Yee grid containing a DGTD subgrid, select the device in
``g.run``. Leave ``DGTDSolver(backend="auto")`` at its default or set
``backend="metal"`` explicitly. For the :ref:`buried cylinder <dgtd-ascan>`,
replace the final ``g.run`` call with

.. code-block:: python

    g.run(scenes=[scene], outputfile="cylinder_tm_metal", metal=True)

Check the ``backend`` and ``field_precision`` attributes on the ``/dgtd``
group in the output file. A native Metal solve reports ``Metal`` and ``single``.
For a double-precision reference, run the same standalone scene on
CPU by omitting the accelerator arguments.

Metal advances the triangular fields and material histories, applies
line, modal and plane-wave loads, and records probes and contour spectra.
It also evaluates refinement indicators, interpolates snapshots and
reduces the field energy at convergence checks. The CPU builds the mesh
and sparse operators, solves port modes by default, generates waveforms, checks
convergence and writes output. Small meshes can spend more time submitting
GPU work than updating the fields. Compare timings on your own mesh.

.. _dgtd-geometry:

Materials, geometry and CAD
===========================

The code fragments for solids, meshing and absorbing layers use the
:ref:`coax-fed monopole <dgtd-antenna>`. To try the settings, open
``examples/dgtd/coaxial_monopole/monopole.py``. Its ``make_scene()``
function creates a 60 mm air box named ``domain``. The helper
``add_monopole(region)`` receives that domain as ``region`` and adds
the antenna, feed, radiation monitor and mesh settings. Its drawing
coordinates are in millimetres. The ``point`` helper converts them
to global metres relative to the centre of the ground disk.

Materials
---------

The first step is to define the materials used by the geometry. DGTD uses
the same ``g.Material`` command as Yee FDTD. Its ``id`` names a set of
electromagnetic properties. A geometry object refers to that name through
``material_id``. The monopole uses two built-in IDs, ``free_space`` for
the bore and surrounding air and ``pec`` for the conductors, so the
original script can use both names directly.

To fill the coax with a lossless dielectric of relative permittivity
2.1, insert this line in ``add_monopole(region)`` before the call to
``add_conductors(region)``.

.. code-block:: python

   region.add(g.Material(id="feed_fill", er=2.1, mr=1, se=0, sm=0))

Inside ``add_conductors``, replace the third ``cylinder`` call, which
defines the vacuum bore, with the line below. Keep the centre pin as
the fourth cylinder. Both the bore and pin start at the matched reference
plane, ``PORT_Z_MM``. Gmsh meshes the annulus between the pin and housing
and the solver assigns ``feed_fill`` to those tetrahedra.

.. code-block:: python

   cylinder(4.6, PORT_Z_MM, 0, "feed_fill")

The feed now has a lower wave speed and a different characteristic
impedance. The plots below use the original vacuum bore. For a lossy
dielectric, supply electric
conductivity in S/m. For example, a substrate might use
``g.Material(id="substrate", er=4.4, mr=1, se=0.005, sm=0)``.

In a ``Material`` declaration, ``er`` and ``mr`` are relative permittivity
and permeability. ``se`` and ``sm`` are electric and magnetic conductivity.
Use positive high-frequency permittivity and permeability and finite,
nonnegative conductivities. To give a dielectric a frequency-dependent
permittivity, attach poles to its material ID. For example, this Debye
material has relative permittivity 2.2 at high frequency and 3.4 at
zero frequency. Its relaxation time is 40 ps.

.. code-block:: python

   region.add(g.Material(id="laminate_xy", er=2.2, mr=1, se=0.002, sm=0))
   region.add(g.AddDebyeDispersion(poles=1, er_delta=[1.2], tau=[40e-12],
                                   material_ids=["laminate_xy"]))
   region.add(g.Material(id="laminate_z", er=3.0, mr=1, se=0, sm=0))
   region.add(g.Box(p1=(0.011, 0.011, 0.021), p2=(0.021, 0.021, 0.022),
                    material_ids=["laminate_xy", "laminate_xy", "laminate_z"]))

The three entries in ``material_ids`` specify the diagonal material laws
along the global x, y and z axes. In this box the in-plane electric field
drives a Debye polarization, and the normal electric field sees a constant
relative permittivity of 3.0. Use ``material_id="laminate_xy"`` for an
isotropic block with the same dispersive response along all axes. An
imported Gmsh volume accepts the same assignment, for example
``materials={"board": ("laminate_xy", "laminate_xy", "laminate_z")}``.
``AddLorentzDispersion`` and ``AddDrudeDispersion`` use the same material
IDs and pole parameters as in FDTD. The eigenmode port evaluates the
three material components at each mode-solve frequency.

To include conductor loss without resolving the skin depth,
assign a registered ``SurfaceImpedance`` ID to an opaque conductor.
This relates the tangential electric and magnetic fields at the metal
surface. Its response can vary with frequency. See :doc:`impedance_surfaces`
for the material parameters and fitting band.

For example, a copper plate elsewhere in an antenna model can use a surface
impedance fitted over the operating band. The following two declarations
define the law and assign it to the sheet that carries the current.

.. code-block:: python

   region.add(g.SurfaceImpedance(id="copper_wall", preset="copper",
                                 fit_frequency_range=(1e9, 10e9), fit_order=3))
   region.add(g.Plate(p1=(0.031, 0.032, 0.038), p2=(0.043, 0.040, 0.038),
                      material_id="copper_wall"))

Geometry
--------

With the material IDs available, add the antenna parts to the
``DGTDDomain``. Its corners ``p1`` and ``p2`` give the physical extent
of the antenna, surrounding air and absorber in global coordinates, which
may be negative. Each part has a physical shape and a material ID. Where
two solids overlap, the later solid supplies the material in the overlap.
The monopole uses this rule to form its coaxial feed in four operations.

#. Make a solid metal feed housing with a 7 mm outer radius.
#. Add a wider metal disk to its upper end.
#. Overwrite the centre of both pieces with a 4.6 mm radius vacuum bore,
   leaving the bottom of the housing closed.
#. Fill the centre of the bore with a 2 mm radius metal pin that projects
   above the disk. The annular space between pin and housing carries the wave.

See the :ref:`sphere meshes <dgtd-sphere-orders>` for a comparison of
fitted surfaces and staircased Yee cells.

.. list-table:: Geometry accepted by a DG region
   :class: api-parameters
   :header-rows: 1
   :widths: 32 68

   * - Objects
     - DG representation
   * - ``Box``, ``Cylinder``, ``Cone``, ``Sphere``, ``Ellipsoid``
     - Solid regions with one material ID or three directional IDs. PEC, perfect magnetic conductor (PMC) and surface-impedance solids leave opaque boundaries around excluded volumes.
   * - ``CylindricalSector``, ``Triangle``
     - A finite thickness gives a volume. A zero thickness gives a sheet to which a PEC, PMC or impedance boundary can be assigned.
   * - ``Plate``
     - A rectangular sheet with independent traces on its two sides.
   * - ``ThinWire``, ``Helix``
     - ``ThinWire`` resolves its physical radius as a PEC cylinder. ``Helix`` sweeps a circular wire of the specified material around its axis.
   * - ``GmshGeometry``
     - An external ``.geo`` model or a labelled ``.msh`` mesh. Physical volumes select materials. Physical surfaces select wall or interface laws. ``length_scale=1e-3`` converts a model drawn in millimetres to metres.
   * - ``STEPGeometry``
     - A placed ``.step`` or ``.stp`` assembly with material assignments. Mesh the solid model or cut a planar section. See :ref:`dgtd-step`.

Keep the ordered solids together on the DG region, or together at scene
level in a standalone run. Choose one external geometry source per region.
For a STEP import, native solids can supply the background material.
For Gmsh inputs, include all geometry in the external model.

For a separate planar antenna model, a dielectric block and a PEC patch
can share the same top face. With ``substrate`` declared as above, the
following dimensions give the block a thickness of 1.6 mm. Gmsh meshes
the dielectric volume and fits the triangular faces to the patch edges.

.. code-block:: python

   region.add(g.Box(p1=(0.030, 0.030, 0.040), p2=(0.062, 0.062, 0.0416),
                    material_id="substrate"))
   region.add(g.Plate(p1=(0.034, 0.036, 0.0416), p2=(0.058, 0.056, 0.0416),
                      material_id="pec"))

Suppose the complete Gmsh model is drawn in millimetres with the feed
centre at its local origin. To place that feed at (30, 40, 20) mm in the
simulation, import the geometry on a fresh region as follows. The names
on the left are Gmsh physical groups. Those on the right belong to gprMax.

.. code-block:: python

   region.add(g.GmshGeometry("patch.geo", length_scale=1e-3,
                             origin=(0.030, 0.040, 0.020),
                             materials={"board": "substrate"},
                             boundaries={"metal": "pec"}))

For example, the CAD point (−5, 0, 2) mm now lies at (25, 40, 22) mm.
Supply port, source and monitor positions in that global frame. The file
describes the whole meshed region, including the surrounding field volume.
If you give the region explicit corners, gprMax checks them against the
placed mesh. The same placement applies to an imported ``.msh``.

.. _dgtd-import:

Import a Gmsh model
-------------------

For a CAD model use ``GmshGeometry`` with a ``.geo`` file. An existing
``.msh`` file already contains the mesh. Give the scale that converts its
coordinates to metres and the global position of the file's local origin.
For example, to place a model drawn in millimetres on a standalone domain,
use the following declarations with your own ``antenna.geo``.

.. code-block:: python

    import gprMax as g

    scene = g.Scene()
    region = g.DGTDDomain(id="antenna")
    scene.add(region)
    scene.add(g.TimeWindow(time=4e-9))
    region.add(g.GmshGeometry("antenna.geo", length_scale=1e-3))
    region.add(g.DGTDMesh(preset="fine", max_frequency=12e9))
    region.add(g.DGTDSolver(field_order=2))
    region.add(g.PMLThickness(thickness_m=(0.01,) * 6))

A Gmsh physical volume selects its gprMax material by name. Physical surface
names select PEC, PMC or surface impedance, including internal two-sided
sheets. The ``materials`` and ``boundaries`` dictionaries on ``GmshGeometry``
remap CAD names to model names. Reversing a surface in a physical group
preserves its name. The solver orients each face relative to its
tetrahedron. Build shared faces with conformal CAD
operations such as ``BooleanFragments``. A premeshed ``.msh`` can be imported
by omitting ``DGTDMesh``. Select a ``.geo`` input to change mesh controls.

For a coupled model the bounding faces have to lie on the host lattice.
See :ref:`dgtd-subgrid-box` for the interface tags and clearance and
:ref:`dgtd-args-gmsh` for the argument definitions.

.. _dgtd-step:

Meshing a STEP assembly in DGTD
-------------------------------

Use ``g.STEPGeometry`` inside a ``DGTDDomain`` or ``SubGridDGTD`` with explicit
bounding corners. The STEP reader resolves instance names, locations and
material assignments using the STEPtoVoxel toolbox. It passes placed CAD
shapes directly to OpenCASCADE in Gmsh. No tessellation, voxel grid or
intermediate STL is required. The output is a conforming tetrahedral mesh
in 3D or a triangular mesh of a section in TM and TE.

Install the STEP reader with ``python -m pip install "gprMax[step]"``.
In a source checkout use ``python -m pip install -e ".[step]"``.
The STEP reader and Gmsh run in
separate processes so that their OpenCASCADE libraries can coexist.

See the :ref:`probe-fed antenna preview <dgtd-step-preview>` for a
solid assembly, a sheet model and a two-dimensional section.

Placement, material priorities and boundaries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To discover the names in an unfamiliar file, run

.. code-block:: python

   for part in g.STEPGeometry.inspect("assembly.step"):
       print(part["name"], part["bounds_m"], part["marker"])

Inspection reads only the STEP assembly. Each record includes approximate
bounds in the original CAD frame, the occurrence path, its 3 by 4 placement
matrix (translation in millimetres), the source of the name and its
confidence. Check the assignments against the CAD model before meshing.

* Call ``region.add(g.STEPGeometry(...))`` once for each assembly or
  placement. Each instance can use a different file, placement and
  assignment table. Keep one cache directory and, in 2D, one global
  section coordinate for the mesh. The assembled solids are fragmented
  together so their shared faces conform. Repeated placements have
  separate entries in the STEP preview report.
* The reader normalizes STEP file units to millimetres. Set
  ``rotate_deg=(rx, ry, rz)`` for rotations around the CAD origin in
  ``rotate_order="xyz"`` order. Any permutation of these axes is valid.
  Set ``rotate_about="bbox"`` for the global assembly bounding-box centre.
  Apply the final translation with ``origin`` in global metres. All
  included shapes must fit inside the DG region.
* Use the STEPtoVoxel assignment CSV, including excluded rows, or a dictionary
  mapping **every** unique component name to a material ID or ``None``.
  Names use the toolbox's identifier normalization. Parts identified only
  through a file-order guess are rejected. The highest CSV priority wins
  at a volume overlap. Dictionary entries are applied in insertion order.
  STEP parts overlay native DG solids, which can supply a background layer.
* Complete scalar material entries in the CSV supply missing material
  definitions. Explicit definitions in the model take precedence. For a
  dictionary, declare the material or surface law yourself unless the name
  is built in. Free space fills unassigned regions.
* ``pec``, ``pmc`` and declared opaque impedance walls exclude the metal
  interior. The default preserves thickness. To collapse a plate onto one
  planar extremal face, pass for example
  ``sheet_faces={"PATCH": "z-", "GROUND": "z+"}``. The face is selected
  after rotation. Check that the intended electrical contact remains.
  A sheet can still produce very short edges near a feed. Compare the
  reported time steps as well as element counts.
* Keep port, source and receiver markers excluded in the assignments.
  Their bounds, bounding-box centres and identifiable normal axes are
  available in the report. In the :ref:`preview <dgtd-step-preview>`, ``port1`` is centred at
  (32, 34, 21.457) mm. Add the drive, termination and measurements
  explicitly. A geometry preview alone cannot establish antenna impedance
  or radiation performance.

Sections and repeated runs
^^^^^^^^^^^^^^^^^^^^^^^^^^

For a planar model use a single infinite upper extent and set ``section``
to the global cut coordinate in metres along that axis. For instance, the
:ref:`antenna preview <dgtd-step-preview>` uses z = 0.023746 m to cut
the substrate and coax. The patch
and ground are outside that plane. The solver assumes the resulting cross
section extends uniformly along z. Avoid tangential cuts and coincident
part boundaries. Omit ``section`` in 3D.

Use ``cache_dir`` to share identical meshes among jobs. The cache key
includes the STEP bytes, resolved assignments, placement, mesh controls,
refinement targets, meshing code and installed CAD package versions.
The solver recomputes its operators and time step after a cache hit.
Each archive contains numeric and string arrays plus the Gmsh file.
Leave ``cache_dir`` unset to disable the cache. Keep the STEP declaration
when changing mesh sizing or using adaptive refinement.

.. _dgtd-impedance2d:

Impedance walls on triangular meshes
------------------------------------

An opaque surface impedance can represent a good conductor whose skin
depth is too small to resolve in the mesh. The DGTD mesh follows the
conductor contour and omits its interior. Use the same ``SurfaceImpedance`` definition
on a standalone domain or a DGTD subgrid in either polarization.
For the plane, component ordering and choice of time integrator, see
:ref:`dgtd-2d`. See :doc:`impedance_surfaces` for the metal fit options.

Defining a wall
^^^^^^^^^^^^^^^

For a circular conductor in the xy plane add the following objects to
a ``DGTDDomain`` or ``SubGridDGTD`` called ``dg``. The cylinder extends to
infinity along z. Coordinates and radius are in metres.

.. code-block:: python

    from math import inf
    import gprMax as g

    dg.add(g.DGTDMesh(max_frequency=3e9, geometry_order=2))
    dg.add(g.DGTDSolver(field_order=2))
    dg.add(g.SurfaceImpedance(id="wire", preset="copper",
                              fit_frequency_range=(0.3e9, 3e9)))
    dg.add(g.Cylinder(p1=(0.25, 0.25, 0), p2=(0.25, 0.25, inf),
                      r=0.024, material_id="wire"))

Use ``conductivity`` in S/m in place of ``preset`` to supply a bulk
conductivity. Set the fit band in Hz to cover the frequencies of interest.
The default ``fit_order="auto"`` selects the number of poles. For a constant
resistance in ohms, replace the surface definition with
``g.SurfaceImpedance(id="wire", resistance=188.0)``. Use ``material_id="pec"``
for a perfect electric conductor and ``"pmc"`` or ``resistance=inf`` for
a perfect magnetic conductor. The labels ``pec``, ``pmc``, ``interface``
and ``yee`` are reserved.

* A ``Plate`` that spans the invariant axis becomes a line segment. Each
  side has an independent wall state. This models an opaque sheet with no
  direct transmission across the segment.
* For imported Gmsh geometry, use the wall ID as the physical curve name,
  or map the curve with ``g.GmshGeometry(path, boundaries={"rim": "wire"})``.
  Supply only the regions where fields are solved. A wall on an interior
  edge separates the two retained regions.
* Keep the conductor inside the DGTD region and away from the absorbing
  layer. A DGTD subgrid still needs its exterior Yee interface.
* Each endpoint of a closed line ``EigenmodePort`` must meet a single
  PEC, PMC or impedance wall. Place open line endpoints in the interior
  with enough clearance for the wider verification windows.

Line-port endpoint conditions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An ``EigenmodePort`` line ending on a finite impedance wall uses its
complex impedance :math:`Z(f)` at every solve frequency. With the
:math:`\exp(i\omega t)` convention the outward flux term is
:math:`-i\omega E_w/Z` for TM or :math:`-i\omega ZH_w` for TE.
The ideal limits remain PEC and PMC. Stay inside the fit frequency band
of a dispersive wall. Lossy modes can have useful complex travelling-wave
coefficients while their power normalization is invalid.

For the flux and wall-state equations, see :ref:`dgtd-wall-theory`.
The :ref:`coupled update <dgtd-wall-verlet>` uses the same wall fit.

Output and verification
^^^^^^^^^^^^^^^^^^^^^^^

The HDF5 group ``/dgtd`` stores ``edge_names`` and ``edge_group`` to
identify the wall edges. The JSON dataset ``impedance_models`` records
the coefficients and fit information of each used law. The group
attribute ``impedance_sha256`` gives the corresponding model hashes.

Compare the calculated scattering width with a harmonic solution
in the :ref:`impedance cylinder example <dgtd-impedance-cylinder>`.

The regression tests in ``tests/dgtd/test_impedance2d.py`` also check
complex reflection from a plane termination, energy balance for several
wall edges on the same triangle, and isolation across a fitted plate.

.. _dgtd-execution:

Mesh size, field order and time stepping
========================================

Choose the frequency band and preview the mesh before committing to
a long run. Inspect the smallest elements at feed gaps and sharp edges.
They can set the stable time step even when most of the domain is coarse.

.. _dgtd-first-mesh:

Mesh generation
---------------

After defining the geometry, materials, feed and monitors, add
``DGTDMesh`` to the region. It specifies how finely Gmsh should divide
the field volumes into tetrahedra. The faces follow material interfaces
and metal walls. The monopole uses the ``coarse`` preset, a 7 GHz design
frequency and 20 points per circle for results up to 6 GHz. For a new model,
start with ``normal`` and set ``max_frequency`` to cover the analysis band.
Higher frequencies and slower-wave materials have shorter wavelengths
and need smaller elements.

.. _dgtd-geometry-order:

Geometry and field order
^^^^^^^^^^^^^^^^^^^^^^^^

The mesh size controls the spacing of the corners. The **geometry order**
controls how the edges and faces between those corners fit the CAD. For
example, a linear element spans a circular wall with a chord. A quadratic
element places a third node on the arc and bends the edge through that
node. The **field order** controls how many values of each field component
the solver advances inside a tetrahedron.

For native solids and ``.geo`` models, ``geometry_order="auto"`` follows
the field degree up to cubic. Both standalone domains and Yee subgrids
use this rule.

.. list-table:: Automatic geometry order for generated meshes
   :header-rows: 1
   :widths: 20 26 27 27

   * - Field order
     - Geometry
     - Nodes per tetrahedron
     - Nodes per triangle
   * - P1
     - Linear
     - 4
     - 3
   * - P2
     - Quadratic
     - 10
     - 6
   * - P3 through P6
     - Cubic
     - 20
     - 10

To study field convergence on a fixed quadratic geometry, keep
``geometry_order=2`` and vary ``field_order``. The following choice
uses ten geometry nodes and twenty values per field component in each
tetrahedron.

.. code-block:: python

   region.add(g.DGTDMesh(max_frequency=7e9, geometry_order=2))
   region.add(g.DGTDSolver(field_order=3))

Gmsh sizes and optimizes the corner mesh before placing the extra nodes
on the CAD. Straight elements retain the affine update. Curved elements
use the mapped volume and surface integrals and can require a shorter
time step. The coupling triangles on the six sides of a Yee subgrid
must stay affine. Check the mesh if a narrow gap or a tight bend produces
a folded tetrahedron. For generated meshes the mesher first tries to
restore a positive Jacobian with the boundary nodes fixed. A remaining
invalid element stops the build. Reduce the local size target or raise
``curvature_points`` to resolve the bend.

For a fixed ``.msh`` file, omit ``DGTDMesh``. The file determines the
geometry order at every field order. Each volume and its labelled surfaces
must use the same degree, and neighboring elements must share all nodes
along their common edges and faces. To require a particular file order,
use, for example, ``DGTDMesh(preset=None, geometry_order=2)``. A mismatch
raises an error. Use the original CAD to change the geometry order.

.. _dgtd-curved-cfl:

Mapped elements and the wave step
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A tetrahedron whose geometry nodes lie at
their affine positions uses the straight-element kernel, even in a
high-order mesh. For the remaining cells, gprMax integrates the volume
mass and derivatives with the local Jacobian of the map. The face
integrals use the physical surface area and outward normal at each
quadrature point. Applying the inverse volume mass to a face integral
distributes that flux over the receiving tetrahedron. These mapped
operators take additional memory and work on each curved cell.

Curvature can also shorten the stable step. Consider a curved element
:math:`K` and the straight tetrahedron :math:`A` with the same corners.
A narrow part of :math:`K` can produce a stronger boundary response or a larger field
gradient than the corner geometry suggests. For each shape, gprMax
computes two bounds over the scalar field space of degree :math:`p` on the
reference tetrahedron. The trace bound measures the field on all four
faces relative to the volume. The gradient bound measures its spatial
variation. In physical coordinates these are

.. math::

   T_K = \max_{u\ne 0}
     \frac{\int_{\partial K}|u|^2\,dS}{\int_K |u|^2\,dV},
   \qquad
   G_K = \max_{u\ne 0}
     \left(\frac{\int_K|\nabla u|^2\,dV}{\int_K |u|^2\,dV}\right)^{1/2}.

The empirical Courant estimate divides the straight-element wave step
by :math:`\max(1,T_K/T_A,G_K/G_A)`. The correction can only shorten
that estimate. Material loss, dispersion, absorbers, terminal loads and
the time integrator can impose further limits. Check convergence with
a smaller ``courant`` for strongly curved or poorly shaped cells.

Preview and mesh data
^^^^^^^^^^^^^^^^^^^^^

Follow the :ref:`monopole mesh preview <dgtd-monopole-preview>` to
inspect a feed in ParaView or Gmsh before running a transient.

Both ``DGTDDomain`` and ``SubGridDGTD`` write a VTKHDF unstructured grid
in global metres with ``geometry_only=True``. To see a PEC object inside
a PEC enclosure, use **Threshold** on ``CellRole`` with both limits set
to **1**. This selects the physical surface triangles. A value of **0**
selects volume tetrahedra and **2** selects the outer computational
boundary, including the Yee coupling surface of a subgrid. The gprMax
ParaView macro hides **Outer boundary** by default. Use its eye icon to
show the enclosure separately.

The macro overlays **DGTD wireframe** on the visible materials. This
layer extracts every tetrahedral edge from the VTKHDF file, including
interior edges. Toggle its eye icon to hide the mesh, or select it and
adjust **Opacity** and **Line Width** in the display properties. The
initial opacity decreases for denser meshes.

Native geometry retains the distinction between the domain boundary
and explicitly modelled walls. Imported subgrids use the resolved
``yee`` boundary assignment. For standalone Gmsh imports the exporter
recognises a complete axis-aligned box by checking the area covered on
all six bounding planes. Other imported surfaces remain visible as
physical surfaces. A wall coincident with a box face cannot be
distinguished from that face by this geometric check.

``CellDimension`` selects tetrahedra (3) or all labelled triangles (2).
``Material`` indexes the resolved material or boundary names in
``material_ids``. ``TagID`` preserves the original physical groups through
``geometry_tag_ids`` and ``geometry_tag_names``. The gprMax ParaView macro
creates named filters for these arrays.

The VTKHDF preview retains all geometry nodes. Quadratic meshes use VTK
quadratic tetrahedra and triangles, and cubic meshes use VTK Lagrange
cells. In ParaView, increase **Nonlinear Subdivision Level** to display
finer subdivisions of curved faces.

The geometry-only MSH contains the physical device and can be reimported
with the same scale and origin. When a port uses a matched guide, the solver
adds the backing tetrahedra after reading this mesh. The HDF5 output includes
the device and all auxiliary guides in global metres. To plot the device, use
the first ``dgtd.attrs["physical_tetrahedra"]`` entries of ``dgtd/tet``.
To plot one guide, use the zero-based ``first_tetrahedron`` and ``tetrahedra``
attributes under ``dgtd/matched_guides/portN`` to slice the same array.
On each DGTD ``eigenmode_ports/portN`` group, the ``Termination`` attribute
is ``"Matched"`` for an auxiliary guide and ``"Domain boundary"`` for a
physical feed.

In the HDF5 group ``/dgtd``, the attributes ``order`` and
``geometry_order`` record the field and geometry degrees. The attribute
``curved_tetrahedra`` counts the cells that need the mapped update.
``vertices`` contains every geometry node. ``tet`` and ``tri`` always
index the corner nodes. To reconstruct a curved element use ``tet10`` and
``tri6`` for quadratic geometry or ``tet20`` and ``tri10`` for cubic
geometry. Each row gives the zero-based indices into ``vertices`` for
one cell. The dataset attribute ``barycentric_nodes`` gives the reference
coordinates in the same order as the columns.

.. _dgtd-mesh-presets:

Mesh sizing presets
^^^^^^^^^^^^^^^^^^^

The preset's **elements per wavelength** sets the target size within a
material. The **interface factor** reduces that size at walls and material
jumps. **Growth** controls how quickly sizes recover away from them.
**Points per circle** controls how finely the mesh follows curvature.
These are sizing targets. A narrow gap can force Gmsh to use smaller elements.

.. list-table:: Physics-controlled presets for the default P2 field
   :header-rows: 1
   :widths: 36 18 18 14 14

   * - Preset
     - Elements per wavelength
     - Interface factor
     - Growth
     - Points per circle
   * - ``extremely_coarse``
     - 2
     - 0.90
     - 1.85
     - 8
   * - ``extra_coarse``
     - 2.5
     - 0.85
     - 1.70
     - 10
   * - ``coarser``
     - 3
     - 0.80
     - 1.60
     - 12
   * - ``coarse``
     - 4
     - 0.70
     - 1.50
     - 16
   * - ``normal`` (default)
     - 5
     - 0.60
     - 1.40
     - 24
   * - ``fine``
     - 6.5
     - 0.55
     - 1.35
     - 28
   * - ``finer``
     - 8
     - 0.50
     - 1.30
     - 32
   * - ``extra_fine``
     - 10
     - 0.45
     - 1.25
     - 40
   * - ``extremely_fine``
     - 12
     - 0.40
     - 1.20
     - 48

``very_fine`` and ``very_coarse`` are aliases for the corresponding ``extra_``
presets. Override ``elements_per_wavelength``, ``interface_factor``, ``growth_rate``
or ``curvature_points`` separately. ``min_size``, ``max_size`` and ``boundary_size``
are in metres. The monopole retains the coarse preset's wavelength target
and requests 20 points per circle to resolve the feed. Set ``max_frequency``
to the highest frequency of interest. Omit ``DGTDMesh`` when importing a fixed
``.msh``.

In a lossy medium you can also set ``elements_per_attenuation_length``.
For example, a value of 4 targets four edges over the distance in which a
wave's amplitude falls to 1/e. The smaller of this target and the wavelength
target determines the bulk size before the other size limits apply.
The material sizing record includes ``attenuation_length_m`` and
``limiting_scale``. An undamped Lorentz pole in the design band makes a
wavelength target undefined for that material. Use a fixed ``.msh`` or
specify the mesh sizes in a ``.geo`` file with ``DGTDMesh(preset=None)``.

For a refinement study, replace the ``DGTDMesh`` declaration inside
``add_monopole(region)`` with the one below. It limits the target near
material jumps and walls to 1 mm while allowing the bulk target to
follow the local wavelength.

.. code-block:: python

   region.add(g.DGTDMesh(preset="fine", max_frequency=7e9, boundary_size=0.001))

Solve
-----

With the mesh settings in place, ``g.run`` builds the model and advances
the electric and magnetic fields. ``TimeWindow(time=1.2e-9)`` records
1.2 ns of the monopole response. The solver chooses its internal time step from the mesh, material
properties and field order. Extending the time window gives a longer
record and more steps. If a changed antenna rings for longer, repeat the
run with a longer window and check that its spectrum has settled.

For a first run, you can omit ``DGTDSolver``. A standalone domain uses
P2 fields, with ten values per component and tetrahedron. On generated
meshes the default :ref:`geometry order <dgtd-geometry-order>` is then
quadratic. For a field convergence study, reuse a fixed ``.msh`` file
and vary ``field_order`` from 1 to 4.

The default ``time_integrator="auto"`` selects third-order Adams–Bashforth
with local time stepping (``"lts-ab3"``). A fine feed gap can then take
several steps while a larger tetrahedron in the surrounding air takes
one. The following declaration makes the standalone defaults explicit.

.. code-block:: python

   domain.add(g.DGTDSolver(field_order=2, time_integrator="lts-ab3", lts_levels=4))

The standalone solver assigns each tetrahedron the largest allowed step
from :math:`h,2h,4h,8h`, subject to its local stability limit. With four
levels (the default for LTS), these are :math:`\Delta t/8,\Delta t/4,\Delta t/2,\Delta t`
relative to the standalone output interval. A mesh can leave some levels
empty. Both sides of each TF/SF or modal launch sheet, the measurement
plane, the active backing PML and all terminal gaps use :math:`h`.
This applies to physical feed sections and matched extensions, hard and
resistive voltage sources, transmission lines and rational loads.
Set ``lts_levels`` from 1 to 4. One level gives uniform AB3. You can
also select ``time_integrator="ab3"`` or fourth-order Runge–Kutta
(``"rk4"``) for a uniform step. The default DG Courant factor is 0.25
for both AB3 methods and 0.75 for RK4. See :ref:`dgtd-curved-cfl` for
the geometric limit and :ref:`dgtd-subgrid-integrator` for a Yee host.

In the standalone HDF5 file, ``/dgtd`` records the fine step in
``integration_dt`` and the output interval in ``dt``. With
``lts_levels=L`` the output interval is :math:`2^{L-1}h` even if all
elements need the fine step. Set ``TimeWindow(time=...)`` to compare
the same physical duration across level counts. Reducing the number
of levels gives more frequent samples for a given fine step.

The ``lts_levels`` attribute records the configured limit for local
stepping. The ``element_time_stride`` dataset lists the actual step
multipliers in mesh order and ``slow_tetrahedra`` counts entries greater
than one. Compare the complex port amplitudes and ``time_loop_seconds``
with the RK4 result on the same mesh. A small slow group may save too
little work to cover the trace and history updates.

Both standalone and subgrid results store the resolved model in
``/dgtd``. Compare ``mesh_sha256``, ``order``, ``geometry_order`` and
``time_integrator`` first. The
``constitutive_axes_xyz`` attribute lists the three material laws and
their poles for each physical volume. The ``boundaries`` attribute maps
surface names to wall or interface IDs. For an impedance wall,
``impedance_sha256`` identifies its fitted model and the
``impedance_models`` dataset contains the coefficients. Changing a fit
can change the response even when the mesh and wall names are identical.
The ``testing/dgtd/compare_integrators.py`` script checks these attributes
and the physical recording window before comparing benchmark outputs.

For a broadband pulse, the standalone solver can check whether a longer
record still changes the measured spectrum. Set a generous maximum
``TimeWindow`` and add a convergence policy to the scene. In this
monopole example, the eigenmode port supplies its analysis band and the
NTFF monitor supplies its three radiation frequencies.

.. code-block:: python

   scene.add(g.Convergence(
       dft_tolerance=1e-3, energy_tolerance=1e-6, consecutive=3))

For a DGTD-only input, ``DGTDSolver(convergence=g.Convergence(...))``
also selects this policy. Use one form per scene. See :ref:`shared-convergence`
for frequency inference and the corresponding Yee outputs.

The solver checks two quantities. It compares the complex DFT at successive
checkpoints for the monitored receiver and terminal traces, port waves and
radiation surfaces. It also integrates electric and magnetic field energy
over the mesh and compares it to the highest energy observed at a checkpoint.
Both ratios must meet their tolerances for the specified number of consecutive
intervals after the drive has decayed. For dipoles and driven terminals,
an explicit stop time delays eligibility through the gate. Otherwise
the solver checks the applied Runge–Kutta stages and Adams–Bashforth
intervals, including pulses between recorded samples. The modal drive check
combines the spatial contributions of each launched mode before estimating
its decay. A weak delayed drive can therefore keep a run active.
A disabled generator leaves its passive load in place without extending
the gate. Each recorded receiver component, terminal voltage and current,
and incident and outgoing mode is checked independently. Hard-terminal
current uses completed samples through the preceding interval.

Passive networks must discharge their capacitor and pole states, even
when the terminal has no output request. Dispersive materials and
impedance walls must also decay. At each checkpoint gprMax compares
each stored state block's squared norm with its own previous maximum.
Use a fixed duration for an active network. A requested snapshot
delays stopping until its output time. The default check interval is one
period of the lowest positive monitored frequency. For a scene with only
receivers or lumped terminals, supply frequencies in Hz on the policy,
for example ``scene.add(g.Convergence(frequencies=(3e9, 4.5e9, 6e9)))``.

In the HDF5 file, ``Iterations`` gives the number of samples actually recorded.
``dgtd/convergence`` records the stop reason, requested and completed sample
counts, checkpoint times, field energy (``field_energy_J`` in 3D or
``field_energy_J_per_m`` in 2D) and both convergence ratios. The final
sample is checked even if it lies between regular checkpoints.
Port spectra and receiver histories use the completed record. A tapered NTFF
window keeps the weights defined by the requested maximum duration. For
bounded transients, a rectangular window makes the convergence comparison
particularly easy to interpret.

To run on CUDA, pass ``gpu=[0]`` to ``g.run`` for device zero.
See :doc:`accelerators` for installation and the :ref:`monopole
<dgtd-monopole-gpu>` for a complete call.

.. _dgtd-terminal-progress:

Reading the terminal output
---------------------------

Pass ``log_level=20`` to ``g.run`` for a summary of each model. Check the
physical bounds in metres, element count, geometry order, field order
and field degrees of freedom after meshing. A matched port may add
elements in its auxiliary guide.
The summary separates those elements from the physical domain. For a
study, the header identifies the active case and reports mesh reuse.

The standalone progress bar counts output samples, including the initial
fields at time zero. With local time stepping, one output interval can
contain several integration steps. The terminal shows the number of fine
steps per output interval and the maximum number over the requested run.
For example, an element with stride
``x4`` advances every four integration steps. The terminal lists how many
elements use each stride. In a coupled simulation the progress bar counts
Yee steps. Each DGTD region reports its own substeps per Yee half step.

When ``Convergence`` ends the run early, the bar closes at the completed
sample count. The summary compares that count with the requested window
and reports the last relative energy and change in the complex DFT.
The ``/dgtd/convergence`` group stores the check history. The
``time_loop_seconds`` attribute on ``/dgtd`` measures stepping time
separately from meshing and file output.

Use ``hide_progress_bars=True`` to keep the log without a live bar.
At log levels above 20, use ``show_progress_bars=True`` to request the
bar independently. Geometry previews and internal refinement pilots
have no transient bar. In a distributed solve only rank zero displays it.

.. _dgtd-domain-metal:

Running on Apple Silicon
------------------------

Install the Metal extra for Apple GPU support. In a source checkout,
use ``python -m pip install -e ".[metal]"``. Pass ``metal=True`` to ``g.run``
and leave ``DGTDSolver(backend="auto")`` at its default or select
``backend="metal"``. See the :ref:`monopole <dgtd-monopole-gpu>` and
:ref:`horn <dgtd-horn>` for both GPU options.

By default Metal advances DGTD fields in single precision with RK4, AB3 or
LTS-AB3. It supports P1 through P6 on straight and curved tetrahedra,
including dispersive materials, impedance walls, Cartesian PML, plane
waves, lumped terminals, rational networks and modal waveguide ports.
The GPU also computes refinement indicators, snapshot interpolation,
field energy, modal spectra and near-to-far-field integrals.

The CPU handles geometry, Gmsh meshing, waveform generation, final port
and study calculations and HDF5 output. Port modes default to CPU. Select
``mode_solver="metal"`` for the :ref:`GPU aperture solver <dgtd-cuda-modes>`.
Metal reduces energy, terminal spectra, modal spectra and radiation tiles
on the device. The CPU combines contributions from separate surface batches.

Check ``backend="Metal"`` and ``field_precision="single"`` in the
``/dgtd`` group of the output file. For double fields, pass
``metal=True, gpu_precision="double"`` to ``g.run``. This selects
``Metal+OpenMP``. The GPU uses integer operations to evaluate binary64
sums and products in triangular sparse operators, affine tetrahedral
volume terms and Runge–Kutta stages. The CPU shares those buffers for
face fluxes, curved elements, material histories, sources and diagnostics.
The cost of emulation and synchronization can exceed a CPU-only solve.
For a native FP64 reference, run the same mesh on CPU or CUDA.
See :ref:`dgtd-subgrid-metal` for a DG region inside a Yee grid.

.. _dgtd-mixed-precision:

Mixed field precision
---------------------

For a standalone CPU, CUDA or Metal solve, select

.. code-block:: python

   region.add(g.DGTDSolver(field_order=2, precision="mixed"))

The solver stores field values and Runge–Kutta residuals in FP32. Geometry,
material and aperture preparation, sparse operator coefficients, local
updates and modal projections use FP64 arithmetic. The default ``"native"``
uses double precision on CPU and CUDA. The mixed option is independent of
the Yee precision settings in ``g.run``. Distributed MPI solves
and DGTD subgrids keep their native precision. With ``metal=True``,
mixed storage selects the hybrid ``Metal+OpenMP`` operators. The
``operator_arithmetic`` attribute records the use of software binary64
on the GPU and FP64 on the CPU.

Mixed precision retains the usual integrator selection. For AB3 and
LTS-AB3 the 3D donor histories use FP32 unless required by dynamic walls.
Planar AB3 stores rate histories and evaluates them in FP64.

For planar runs the sparse operator reads FP32 state directly. On CUDA
and Metal, straight tetrahedra can also load FP32 fields directly for
Runge–Kutta stages and local time predictions. The Metal face and volume
kernels convert each input to binary64 before arithmetic. The AB3 fluxes
use the resulting FP64 interval means.

Check ``mixed_operator_buffer`` on the 3D ``/dgtd`` group before estimating
memory savings. A value of ``"none"`` identifies direct loads. A value of
``"double"`` indicates an additional FP64 field array for OpenMP or for
operators such as mapped elements, dispersive materials, PML, dynamic
walls, voltage constraints and radiation monitors. The ``field_precision`` and
``operator_precision`` attributes distinguish storage and arithmetic.
``final_fields`` is saved as FP32 for mixed solves.

Compare with a native solve on the same mesh, time step and integrator
before relying on small reflected fields or long resonant decays. Repeated
rounding can matter when a field increment is small relative to the stored
field. The CPU, CUDA and Metal comparisons in
``tests/dgtd/test_mixed_precision.py`` cover triangular and tetrahedral
transients, receiver traces and hard voltage constraints.

.. _dgtd-mesh-refinement:

Automatic mesh refinement
-------------------------

To refine a standalone domain or a DGTD subgrid, set
``mesh_refinement=True`` on its ``DGTDSolver``. You can keep the mesh
preset and size limits you already chose. For example, the
:ref:`inset-fed patch <dgtd-inset-refinement>` uses

.. code-block:: python

   # The preset sets the starting sizes across the model.
   region.add(g.DGTDMesh(preset="fine", max_frequency=10e9))
   # True adds one pilot to choose where to request smaller elements.
   region.add(g.DGTDSolver(mesh_refinement=True))

During ``g.run``, the solver builds the requested mesh and runs a short
P1 pilot on the ``extremely_coarse`` preset. The pilot keeps the production
geometry order, CAD and meshing frequency. By default it selects the
strongest 1% of eligible elements, excluding auxiliary guides and the main
DG absorbing layers. A standalone pilot uses RK4. A DGTD subgrid uses
LTS-Verlet on a separate copy of its Yee host, with the same host
excitation and time step.

* In 2D, the pilot tracks the peak gradient of the energy-scaled fields
  across all pilot samples, weighted by the square root of triangle area.
  On curved cells it integrates the squared physical gradient with the
  mapped area weights. A spatially uniform score shows no preferred
  location. A marked triangle at a wall places its target on the wall edge.
* In 3D, the pilot takes the RMS of the indicator over up to 33 field
  samples. The default indicator is magnetic divergence for a standalone
  domain and field gradient for a subgrid. Curved cells use physical
  volume weights for the mapped derivatives. Marks for a curved PEC
  edge or surface use the geometry nodes to follow the wall.
  The pass attribute ``unprojected_marks`` counts marked cells too far
  from the PEC target to contribute a size constraint. When the model
  also has remote dielectric features, choose
  ``indicator="gradient"`` to keep 3D targets at the marked cell centres.

Automatic pilot duration accounts for finite drive gates, sampled
waveform tables and an estimated diagonal transit through the slowest
material. Specify ``pilot_duration`` in seconds for delayed arrivals or
long ringdown. A 3D pilot or an hp pilot first checks the phase coverage
of its evenly spaced samples at known carrier and modal centre frequencies.
It staggers sample times when any phase would capture less than half
the carrier's mean square, when the carrier is unknown, or when drive
gates require additional samples. The HDF5 dataset
``mesh_refinement/pass_1/sample_steps`` records the selected zero-based
step numbers. Each later pass has its own group.

Gmsh regenerates the original CAD with local targets in addition to the
requested production sizes. The solver checks the resulting element count,
stable step and estimated work against the original mesh. It keeps the
last accepted mesh if the pilot has no localized signal, the proposed
mesh is unchanged or a budget is exceeded. The final simulation starts
from zero with the requested field order, time integrator, loads and
monitors. With fixed geometry, subsequent shots reuse that mesh.

The local scores identify field variation. Check convergence of the
quantity you need, such as a complex port response or a radiation pattern.
A short pilot can miss a delayed pulse or an unresolved feature. Increase
the pilot duration or resolution when needed. Use a named terminal gap
and a PML thickness in metres to hold these physical dimensions fixed.
Use a time window in seconds for equal-duration comparisons.

To change the defaults, replace the solver line above with this block.
The :ref:`monopole example <dgtd-monopole-refinement>` shows another
option for standalone models, adding ``DGTDMeshRefinement`` to the scene.
Choose one place to specify refinement.

.. code-block:: python

   # Run up to two 1 ns pilots. Each requests 0.7 mm elements
   # in the highest-ranked 1.5% of eligible cells.
   refinement = g.DGTDMeshRefinement(
       pilot_preset="coarse", pilot_duration=1e-9, max_passes=2,
       fraction=0.015, target_size=0.7e-3, max_work_ratio=2.0,
   )
   region.add(g.DGTDSolver(mesh_refinement=refinement))

Local refinement requires a mesh preset and geometry that Gmsh can
regenerate from native solids, a ``.geo`` file or a STEP model.
A fixed ``.msh`` file and CAD-only sizing cannot be refined. Geometry-only
previews show the requested mesh before the pilot.

In HDF5, ``/dgtd/mesh_refinement`` records the original mesh hash,
element count, smallest integration step, work limit and total
refinement time. Each ``pass_1``, ``pass_2``, … subgroup gives the
acceptance decision and reason. A completed pilot records its elapsed
wall time in ``pilot_seconds`` and stores the marked
cell centres in ``marked_centers`` and their ``scores``. Each row of
``targets`` gives the coordinates followed by the local size, all in
metres. An xy model stores (x, y, size) and a 3D model stores
(x, y, z, size). The mesh arrays directly under ``/dgtd`` belong to
the production solve.

.. _dgtd-mpi:

Distributed time stepping on CPUs and GPUs
------------------------------------------

Run a standalone DGTD scene with ``mpi4py`` and an MPI launcher.
Each rank advances its own elements. For a comparison with a serial
run, see :ref:`the lossy slab example <dgtd-mpi-example>`.

Choose ``DGTDSolver(time_integrator="rk4")`` and pass ``mpi=(2, 1, 1)``
to ``gprMax.run`` on each process. This divides the mesh into two groups
along x. Counts along x, y and z multiply to the number of participating
ranks. Use one partition along the invariant axis for a planar scene.
Set ``OMPThreads`` to the CPU threads available to each process.

For CUDA, give each rank the same list of visible device IDs. For example,
``g.run(scenes=[scene], mpi=(2, 1, 1), gpu=[0, 1])`` uses one GPU per
rank on a two-GPU node. Selection restarts on each node and cycles through
the list in local rank order. With ``gpu=True`` ranks cycle through all
visible devices. If the launcher exposes only one GPU to each rank, use
``gpu=[0]``. Ranks that share a device each need memory for their own
partition and CUDA context.

Rank zero builds the geometry, sorts element centres into balanced groups
and distributes the local operators. Ranks exchange neighbouring trace
values at every Runge–Kutta stage. Only entries needed by probes and
frequency transforms return to rank zero during ordinary time steps.
Snapshots and the final state collect all elements in the original mesh
order. The usual HDF5 result includes ``dgtd/mpi/element_rank`` for the
owner of each element and ``dgtd/mpi/halo_values`` for each rank's number
of incoming scalars per stage. Allow space on rank zero for the full mesh
and assembled output. For large selected absorption volumes, output
communication can account for a substantial share of run time.

For Metal, use ``g.run(scenes=[scene], mpi=(2, 1, 1), metal=True)``.
Each rank on the same Mac uses the default GPU and its own command
queue. Allow space for all partitions that share the device.

On CUDA and single-precision Metal each rank keeps its fields, material
histories and Runge–Kutta work arrays on the GPU. It packs face traces into host
buffers for MPI, so a GPU-aware MPI library is optional. Rank zero
evaluates the global probes on the CPU. The ``backend`` attribute on
``dgtd`` reports ``MPI+CUDA`` or ``MPI+Metal``. The ``cuda_device_ids`` or
``metal_device_ids`` attribute on ``dgtd/mpi`` lists the device for each rank.

For double precision on Apple Silicon, add ``gpu_precision="double"``
to the Metal call. Each rank exchanges double-precision traces and
shares its working arrays between OpenMP and the software binary64
kernels on the GPU. The output reports ``backend="MPI+Metal+OpenMP"``.

Use ``DGTDSolver(precision="native")``, fixed-duration RK4 and an affine
tetrahedral mesh (``geometry_order=1``) or a triangular mesh. The distributed solver
supports electric and magnetic dipoles, homogeneous lossless plane-wave
illumination, bulk poles, PML, receivers, snapshots, frequency-domain
NTFF, SAR and radiometry. It also supports standalone ``GPRStudy`` and
``PlaneWaveStudy`` cases. Ports, magnetic frills, layered illumination,
mixed precision, local time stepping, convergence stopping and coupled
subgrids require another execution mode. For independent scenes consider
the separate MPI task farm.

.. _dgtd-point-dipoles:

Dipoles, receivers and surveys
==============================

Place a ``HertzianDipole`` or ``MagneticDipole`` on a ``DGTDDomain`` or
``SubGridDGTD`` to drive the tetrahedral fields at a point in global metres.
In a coupled model, attach a dipole to the **region** for a DG source or
to the **scene** for a Yee source. Keep each source on its owning mesh for
the entire scan. For infinite lines on a triangular mesh see :ref:`dgtd-2d`.

Choosing the amplitude
----------------------

The DG waveform gives the current moment integrated over space. For a
``HertzianDipole`` this is the electric current times length in A m.
For example, 1 A along 5 mm corresponds to a waveform amplitude of
``0.005``. To match the moment of a Yee Hertzian dipole, multiply its
current amplitude by the Yee cell length along the polarisation axis.
A ``MagneticDipole`` uses a magnetic current moment in V m.
These values apply at every mesh size and field order.

Set ``polarisation`` to ``"x"``, ``"y"`` or ``"z"``. The waveform runs
from local time zero at the optional ``start`` time and is gated off after
``stop``. Both times are in seconds. On a full active interval RK4
evaluates the waveform at each stage. When a gate cuts a step, RK4 uses
the mean over that step so it can capture pulses between stages.
AB3 and Verlet also use interval means. Two-point Gauss quadrature
integrates only the active portion, then divides by the full interval
duration. This rule also applies to resistive voltage sources,
transmission lines and network drives. A hard source still constrains
the endpoint voltage. Source elements advance on the finest local time step.

Each source tests the element basis at its exact position and applies the
inverse physical mass matrix, including the Jacobian of a curved element.
On a shared face, edge or vertex the adjacent elements split the load
equally. Their constitutive laws must agree. Keep dipoles away from
material jumps, walls, PML elements and exterior faces. Place a receiver
away from the singular source to study convergence.

Receiver traces and reciprocity
-------------------------------

The default ``receiver_trace="lowest"`` samples the lowest-numbered
element at a shared face, edge or vertex. For a reciprocity check
with this default, place both the source and the receiver strictly
inside elements. At a shared location the dipole splits its load
among the neighbours, while the default receiver samples only one.

To use the same spatial weights when exchanging a dipole and a probe,
set ``receiver_trace="average"`` on the region's solver.

.. code-block:: python

    region.add(g.DGTDSolver(field_order=3, receiver_trace="average"))

This setting applies to ``Rx`` and ``RxArray`` on 2D and 3D DGTD meshes.
It takes the arithmetic mean of the field traces from all containing
triangles or tetrahedra.
At a shared point, averaging requires a homogeneous interior. The solver
rejects a shared location on a material jump, wall, domain boundary or
PML element. Snapshots and probes on the Yee grid keep their existing
sampling conventions.

Standalone scan
---------------

Use ``SrcSteps`` and ``RxSteps`` to move a transmitter and receivers
between shots. See the :ref:`moving dipole <dgtd-moving-dipole>` for a
three-shot scan and the :ref:`buried pipe survey <dgtd-pipe>` for a
B-scan.

The initial shot uses the declared points. Each successive shot adds one
increment to the previous positions. ``SrcSteps`` translates the dipoles,
while ``RxSteps`` translates every ``Rx`` and both ends of each ``RxArray``.
Omit either step to leave those objects fixed. A standalone scan uses
the exact displacement in metres. The step applies independently of
the tetrahedron size. Fixed geometry reuses the mesh and updates the
source and receiver interpolation for each shot.

.. _dgtd-shot-data:

Reading each shot
-----------------

The HDF5 group ``/dgtd/point_sources/src1`` records ``Position``,
``component``, ``waveform``, ``start``, ``stop``, ``normalization`` and
``units``. Its ``elements`` dataset lists the zero-based tetrahedron
indices. Subsequent dipoles use ``src2``, ``src3`` and so on.
Standalone receiver histories are under ``/rxs``. A coupled model writes
host probes to ``/rxs`` and subgrid probes to ``/dgtd/rxs`` for one subgrid
or ``/dgtd/<id>/rxs`` for :ref:`multiple subgrids <dgtd-multiple-subgrids>`.
Each 3D DG receiver group records ``ReceiverTrace`` as ``lowest`` or
``average``. Trace merging requires the same convention across shots.
Older files without this attribute use ``lowest``.
Use the component dataset's ``SampleInterval`` and ``TimeSampleOffset``
in seconds. Coupled DG probes record both electric and magnetic fields
on the host output clock, even when the solver takes multiple internal
steps between samples.
For a B-scan, see :ref:`dgtd-bscan-merge`.

Field probes and snapshots
--------------------------

See :ref:`dgtd-moving-dipole` for a moving magnetic dipole and
receiver arrays in a fixed mesh.

To examine the field at a feed, place an ``Rx`` at its physical coordinates in
metres. DGTD evaluates the element polynomial at that point. On a shared
face, edge or vertex the probe uses the lowest-numbered element by
default. For equal weighting in a homogeneous interior, set
``DGTDSolver(receiver_trace="average")`` as described in :ref:`dgtd-point-dipoles`.
To measure a field jump across a material interface, put one probe on
each side.

.. code-block:: python

   domain.add(g.Rx(p1=(0.002, 0, -0.004), id="feed", outputs=["Ex", "Hy"]))
   domain.add(g.RxArray(p1=(0.002, 0, -0.004), p2=(0.004, 0, -0.004),
                        dl=(0.0005, 0, 0)))
   domain.add(g.Snapshot(p1=(-0.005, -0.005, -0.005), p2=(0.005, 0.005, 0.005),
                         dl=(0.0005,) * 3, time=0.5e-9, filename="feed_fields",
                         outputs=["Ex", "Ez"], fileext=".vtkhdf"))

An ``RxArray`` records all six field components at regularly spaced points.
With a standalone ``Discretisation``, zero spacing on a varying axis
selects one reference cell. Otherwise specify a positive spacing there.
Receiver histories appear under ``rxs/rx1``, ``rxs/rx2`` and subsequent
groups in declaration order. The zero-based ``BuildIndex`` distinguishes
repeated names across runs with the same ``ReceiverLayout``. Check
``InPML`` before interpreting a field inside an absorbing layer.
Field datasets record ``Units`` in V/m or A/m. Electric and magnetic
fields have the same sample times. A snapshot samples the centres of the complete output cells
that fit between its bounds at the requested spacing. Values inside metal cutouts or outside the physical
mesh are NaN. Open the VTKHDF file from the run's ``_snaps`` directory in
ParaView, or select ``fileext=".h5"`` to read component arrays with h5py.

.. _dgtd-terrain:

Building soil, surface water and grass
--------------------------------------

A ground model has two parts. The **geometry** describes where the surface
and buried objects are. The **material law** describes how the electric
field responds in each part. The same shape filled with wetter soil can
produce a different travel time and a weaker echo because the material
stores and dissipates more electrical energy.

For a first model, start with a flat ``Box`` and one measured material.
Use a variable soil when the question involves changes in moisture,
surface texture or clutter. A random realization is a synthetic scenario.
A measured site needs measured parameters and a comparison against data.

Choosing soil materials
^^^^^^^^^^^^^^^^^^^^^^^

Use ``SoilPeplinski`` to assign a range of water fractions to a
``FractalBox``. The :ref:`ground preview <dgtd-ground-preview>` shows
how to create the region and inspect the resulting material assignments.

The material selection can also use ``MaterialList`` for a supplied
collection of media, ``MaterialRange`` for a range of bulk properties
or ``MaterialCrim`` for a mixture with a dispersive component. Use a
single material ID and ``n_materials=1`` to vary only the surface.

The generator builds a smooth spatial pattern from random numbers by
weighting the Fourier components with a power law. The exponent
``frac_dim`` changes the balance of large and small features. The positive
weights change how stretched these features are in each direction.
Neighbouring elements usually have similar moisture. Each triangle or
tetrahedron samples this pattern at its centre and gets one bulk law.
The bin boundaries follow the elements. The soil surface itself is fitted
by Gmsh.

Shape the surface
^^^^^^^^^^^^^^^^^

Use ``AddSurfaceRoughness``, ``AddSurfaceWater`` and ``AddGrass`` on the
same face of a ``FractalBox``. See the :ref:`surface declarations
<dgtd-ground-preview>` for a two-dimensional section.

* Roughness uses a separate random height pattern on one complete box
  face. The limits give absolute coordinates in metres. In 3D a
  triangulated surface joins the height samples. In 2D they form a
  broken line.
* The water level is an absolute coordinate within the roughness limits.
  Water fills depressions up to this level. Exposed high points remain dry.
* Each blade is a flat tapered inclusion extending into the soil. In 3D
  its horizontal orientation is chosen from the grass seed. The grass
  limits give absolute tip coordinates. With a flat surface at 10 cm,
  tips at 12.7 to 15.2 cm give blades 2.7 to 5.2 cm tall. Sites where
  the ground exceeds the maximum tip height are excluded. The roots
  extend up to one quarter of the blade height below it. In 2D each
  blade extends along the invariant axis. The built-in grass and water
  materials each have a Debye relaxation. Grass requires the positive
  side of the box.
* Keep the seeds and ``terrain_intervals`` fixed when refining the DG
  mesh. The default is eight roughness intervals per active direction
  and twice as many intervals in the moisture pattern. A new seed changes
  the arrangement. The DGTD and Yee generators use independent sampling,
  so matching seeds across solvers do not imply identical ground.
* Thin blades and small slivers left by water can control the stable time
  step and mesh cost. Inspect the geometry before a long simulation.
  In a subgrid, keep heterogeneous terrain clear of the coupling shell.
  See :ref:`dgtd-layers` for flat layers crossing that shell.

Illumination of a layered model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On CPU, CUDA and Metal, ``DiscretePlaneWaveAxial`` can cross several parallel
layers normal to the propagation direction. For example, with propagation
along x, use planes of constant x. Both sides of the total-field box must
agree on the same one-dimensional profile. A buried target or an irregular
surface can be entirely inside the box. Keep injection faces outside PML.
For an oblique wave use a single isotropic background and specify its
``material_id``.

The waveform specifies the incoming electric amplitude at the upstream
end. The first and last media extend away from the box. For lossy,
dispersive or layered illumination the solver evaluates the complex
impedance and propagation constant of each material, including its
electric poles. A reflection recursion accounts for multiple echoes.
An exponentially windowed inverse transform produces electric and
magnetic time histories at the mesh cuts. These are interpolated at each
field stage with the local first-arrival delay. This stores two histories
per distinct projected depth. A gated source must span at least one
waveform interval. Reduce the time step to check convergence for short
pulses. Incident-flux, scattering-width and RCS normalizations require
a uniform lossless reference medium.

Distinguishing objects made of one material
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Give a bulk solid a ``tag``, for example
``g.Box(p1=lo, p2=hi, material_id="sand", tag="sample")``.
Use names distinct from the material and wall IDs. In 3D the physical
volume name identifies the object, and the ``materials`` mapping gives its
material. In 2D the ``tri_tag`` and ``tri_tag_names`` datasets distinguish
objects that share a ``tri_group``. The preview also includes ``TagID``.
Use tags on filled volumes with one bulk material. Use the physical
surface groups to distinguish walls.

.. _dgtd-volume-dft:

Field spectra on a Cartesian grid
---------------------------------

Use ``DGTDVolumeDFT`` to map a few frequencies throughout a 3D
``DGTDDomain`` or ``SubGridDGTD``. Add the following observation to a
region covering the requested box. It records all six electric and
magnetic field components at 1 mm intervals.

.. code-block:: python

   region.add(g.DGTDVolumeDFT(
       p1=(0.010, 0.010, 0.010),
       p2=(0.030, 0.030, 0.020),
       shape=(21, 21, 11),
       frequencies=(0.5e9, 1.0e9),
       save_tetrahedra=True,
   ))

Both corners are included. Give global coordinates in metres and a point
count along each axis in x, y, z order. For a slice at z = 15 mm, set
both z coordinates to ``0.015`` and use ``shape=(21, 21, 1)``. Frequencies
are distinct, nonnegative values in Hz up to the temporal Nyquist limit.
Positive frequencies contribute to automatic mesh sizing.

The monitor sums the nodal fields on the receiver clock and then
interpolates each complex spectrum to the requested points. For any
field component :math:`F`, the result is

.. math::

   \widehat F(f) = \Delta t \sum_{n=0}^{N-1} F(n\Delta t)\,
                  \exp(-2\pi\mathrm{i} f n\Delta t).

A standalone domain uses the common time step across all local stepping
levels. A subgrid uses the host time step. The first sample is at zero.
If a convergence check stops the run early, :math:`N` counts only the
completed samples. The accumulator stores one complex value per selected
nodal component and frequency, so its size is independent of run duration.

Reading the HDF5 result
^^^^^^^^^^^^^^^^^^^^^^^

For a standalone domain, read ``/volume_dft/volume1``. Further requests
are numbered in declaration order. For a single subgrid, prepend
``/dgtd``. For several subgrids, prepend ``/dgtd/<id>``.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("model.h5", "r") as h5:
       volume = h5["volume_dft/volume1"]
       x, y, z = (volume[axis][:] for axis in "xyz")
       frequency = volume["frequency"][1]
       ez = volume["Ez"][1, :, :, 5]
       amplitude = np.ma.array(np.abs(ez), mask=~volume["valid"][:, :, 5])

* ``x``, ``y`` and ``z`` are one-dimensional axes in metres.
  ``frequency`` contains the requested bins in Hz, in the supplied order.
* ``Ex``, ``Ey``, ``Ez``, ``Hx``, ``Hy`` and ``Hz`` have axes
  ``(frequency, x, y, z)``. Their ``Units`` attributes are ``V s/m``
  and ``A s/m`` for electric and magnetic spectra respectively.
* ``valid`` and ``element_id`` have axes ``(x, y, z)``. Points outside
  the physical mesh, inside auxiliary guides or touching PML elements
  have ``valid=False``, element ID −1 and NaN spectra.
* The group attributes ``TimeOrigin``, ``SampleInterval`` and
  ``LastSampleTime`` use seconds. ``SampleCount`` gives :math:`N`.
  ``ComponentOrder``, ``AxisOrder``, ``ReceiverTrace`` and
  ``ForwardTransformKernel`` describe the sampling conventions.

Shared faces and element data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default, a point on a shared face takes the trace of the lowest
numbered containing tetrahedron. ``element_id`` stores its zero-based ID.
With ``DGTDSolver(receiver_trace="average")``, multi-element averages
use equal weights and ID −2. The ``traces`` subgroup lists each
contribution by ``point_index`` (flattened in C order), ``element_id`` and
``weight``. An average across a material jump or a wall is invalid.

Set ``save_tetrahedra=True`` to keep discontinuities for further analysis.
The ``tetrahedra`` group stores each physical element separately, including
elements between sample points. The selection excludes PML and auxiliary
elements and conservatively covers curved elements at the box boundary.
The six spectra have axes ``(frequency, element, node)``. Use
``element_id``, ``barycentric`` and ``coordinates`` to locate each field
node. ``field_order`` gives the degree of each element.
``geometry_barycentric``, ``geometry_nodes`` and the ``GeometryOrder``
attribute describe the element map even when the geometry and field
orders differ. Physical node coordinates are in metres.

.. _dgtd-feeds:

Antennas and feeds
==================

The :ref:`coaxial monopole <dgtd-antenna>`, :ref:`microstrip patch
<dgtd-microstrip>` and :ref:`WR-90 horn <dgtd-horn>` show how the
feed geometry affects the measured reflection and radiation pattern.

Choosing a feed
---------------

Choose the feed according to where you want to measure reflection. A
short antenna gap gives one voltage and one current. A cross section of
coax or waveguide can carry several modes, each with its own incident
and reflected waves. Moving the reference from the gap to a plane in
the feed line also includes propagation along the intervening line.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 30 42 28

   * - Feed method
     - Use it when
     - Reference
   * - :ref:`Transmission-line port <dgtd-line-feed>`
     - You know the line impedance and incident pulse.
     - Antenna gap
   * - :ref:`Voltage source <dgtd-voltage-feed>`
     - You know the generator voltage and series resistance, or want to prescribe the gap voltage.
     - Antenna gap
   * - :ref:`Network terminal <dgtd-network-feed>`
     - A circuit drives or terminates the gap.
     - Circuit connection
   * - :ref:`Eigenmode port <dgtd-eigenmode-port>`
     - You model the feed geometry and need the fields or scattering amplitudes of individual modes.
     - Guide cross section

Add the feed to the ``DGTDDomain`` or ``SubGridDGTD`` that contains
it. The examples below call that region ``region``. The HDF5 paths below start
at the file root for a standalone run and at ``/dgtd`` for
a subgrid. For illumination from outside the antenna, see
:ref:`dgtd-scattered-plane-wave`.

.. _dgtd-lumped-examples:

Compare lumped ports on the same contacts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two choices determine what a lumped port represents. **Geometry** sets
where current flows. **Circuit** sets how that current responds to the
voltage. For example, a transmission line can drive a regularized line,
a fitted current sheet or a meshed volume.

Download :download:`lumped_ports.py <../../examples/dgtd/lumped_ports.py>`
and run these commands from its directory. Each run places one port
between the same two 4 mm square PEC contacts in a 12 mm closed cavity.
The lower contact ends at :math:`z=4` mm and the upper one starts at
:math:`z=8` mm. Positive current flows along :math:`+z`. The script
writes one HDF5 file per combination.

.. code-block:: console

   python lumped_ports.py point voltage
   python lumped_ports.py line voltage
   python lumped_ports.py line tl
   python lumped_ports.py line network
   python lumped_ports.py sheet tl
   python lumped_ports.py cylinder tl
   python lumped_ports.py box network

**Change the geometry.** The first argument selects one of five
placements. All coordinates and radii in Python are in metres.

.. list-table::
   :header-rows: 1
   :widths: 16 37 47

   * - Geometry
     - What you supply
     - What DGTD models
   * - ``point``
     - Centre ``p1`` and ``polarisation="z"``
     - A regularized line. The design wavelength of 40 mm gives a 4 mm length and 0.4 mm automatic radius.
   * - ``line``
     - Endpoints ``p1``, ``p2`` and ``radius=0.0004``
     - The same line with fixed physical dimensions. Changing the band leaves those dimensions fixed.
   * - ``sheet``
     - ``DGTDSheetGap``, ``gap`` and ``polarisation``
     - A zero-thickness rectangle, 2 mm wide along x. Current flows along z between the two contact edges. DGTD fits triangles to the rectangle and evaluates the :ref:`flux on both sides <dgtd-sheet-theory>`.
   * - ``cylinder``
     - Tagged ``Cylinder``, ``gap`` and ``polarisation``
     - A meshed circular gap with 0.4 mm nominal radius. Linear geometry approximates its rim with facets.
   * - ``box``
     - Tagged ``Box``, ``gap`` and ``polarisation``
     - A meshed square gap of side :math:`\sqrt{\pi}\,0.4` mm. Its area matches the nominal circle. The current reaches farther at the corners.

.. literalinclude:: ../../examples/dgtd/lumped_ports.py
   :language: python
   :pyobject: placement

The first two runs should agree because they specify the same length,
direction and radius. The warning reports ``radius = 0.0004 m`` for
both. For a known physical contact, use the volume that fits the
hardware. Matching the area alone leaves different fringing fields.

**Change the circuit.** The second argument selects the drive. Here all
three circuits present a 50 Ω source with the same open-circuit voltage.
The voltage source takes the generator voltage directly. The matched
transmission line takes half that amplitude as its incident voltage.
The network uses a 0.02 S conductance and a separate excitation. You
can replace the conductance with a frequency-dependent load.

.. literalinclude:: ../../examples/dgtd/lumped_ports.py
   :language: python
   :pyobject: excite

**Check the result.** For current directed into the field, read
``Itotal`` under ``ports/port`` for the voltage source or ``tls/tl1`` for
the transmission line. Negate ``ports/port/Inetwork`` for the network.
The example checks :math:`V+50\,I=V_g` at every recorded time, using
:math:`V_g=2V_{\rm inc}` for the line. With the same line geometry,
all three circuits gave a peak current of 0.5050 mA over the first
12 ps in a CPU run. The cylinder gave 0.5055 mA and the box 0.5095 mA.
These are short transient checks in a cavity. For a radiating dipole
and mesh refinement see :ref:`dgtd-line-validation`.

.. _dgtd-terminal-geometry:

Choosing the feed geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^

``VoltageSource``, ``TransmissionLine`` and ``NetworkTerminal`` use the same
placement rules. Suppose the mesh labels the air between two conductors
``feed_gap``. The conductors face each other along :math:`z`. Define the
waveform once, then choose one of the three feeds below.

.. code-block:: python

   gap = dict(gap="feed_gap", polarisation="z")
   region.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=4.5e9))

For a volume gap DGTD computes :math:`V=-L\langle E_z\rangle` from the gap length
:math:`L` along the polarization axis and the volume average of the field.
The name selects the entire physical group. The polarisation selects
the direction across it. If you also supply ``p1`` or ``p2``, DGTD issues
one warning naming the ignored endpoints and uses the named group.
An empty or unknown name is an error. A named volume keeps the feed cross section fixed during refinement.
The output ``Position`` is the centroid of the selected region.

For a rectangular sheet, add :ref:`DGTDSheetGap <dgtd-args-sheet>`
with that tag instead of a volume. A sheet measures the electric
flux trace along the current direction, averaged over the width.
Its output attributes are ``GapSheetGroup``, ``FeedModel="sheet"``,
``FeedWidth``, ``FeedSheetArea``, ``FeedBounds``, ``FeedFlux`` and
``FeedFluxResistance``. The last value enters the numerical flux.
Use ``ReferenceImpedance`` for power waves.

If you know the endpoints but have no meshed gap, give the two centres
of the end faces in metres. For example, this feed is 2 mm long.

.. code-block:: python

   gap = dict(p1=(0.040, 0.040, 0.030), p2=(0.040, 0.040, 0.032))

In 3D, DGTD uses a **finite-radius line** for point and endpoint
placements. The segment must be nonzero and parallel to one coordinate
axis. DGTD infers ``polarisation`` and checks any value you supply.
Reversing the endpoints reverses the voltage and current references.
For a known radius of 0.5 mm, set it in metres on the terminal.

.. code-block:: python

   region.add(g.TransmissionLine(**gap, radius=0.5e-3, resistance=50,
                                 waveform_id="pulse"))

With just ``p1`` and ``polarisation``, DGTD centres the line on ``p1``.
The line points along the positive coordinate axis. Its length is **one
tenth of the free-space wavelength** at the design frequency, or
9.993 mm at 3 GHz. This placement requires a design frequency.

Omitting ``radius`` selects ``radius="auto"`` for both placements.
The starting radius is one hundredth of the free-space wavelength at
the design frequency. DGTD limits it to one quarter of the available
radial clearance at recognised contacts, domain walls and neighbouring
parallel feeds. An explicit ``DGTDMesh(max_frequency=...)`` sets the
design frequency. Otherwise DGTD uses the source band, normally four
times the carrier frequency for a standard waveform. A two-point
terminal without a band starts at one sixteenth of its length.
Changing a probe, DFT bin, mesh preset or pilot resolution leaves the
physical dimensions fixed.

.. warning::

   DGTD reports the radius used to regularize every 3D line port.
   The input impedance depends on this radius. For greater accuracy,
   especially near the contact, supply a physical volume feed using
   ``gap`` and ``polarisation``. Omit ``radius`` for a named gap.

DGTD projects the current onto the existing tetrahedra. It adds no
wire or feed solid to the CAD. Between suitable flat PEC contacts it
uses a wider numerical support and a passive circuit to recover the
terminal voltage. A direct disk projection applies at open ends.
Reserve room for the complete support within the region. See
:ref:`dgtd-line-theory` for the assumptions and limits of this model.
Use a named gap for a heterogeneous contact or when you need the local
fields inside the physical feed.

The terminal output records ``P1``, ``P2``, their midpoint as ``Position``,
``GapLength`` and the design frequency ``FeedFrequency`` when known.
For ``FeedModel="finite_radius"``, ``FeedRadius``, ``FeedRadiusAutomatic``
and ``FeedArea`` describe the physical current disk. ``FeedSupportRadius``
and ``FeedBounds`` describe the projection. ``FeedCompensation`` is
``"direct"`` or ``"foster"``. The latter includes ``FeedSeriesL``,
``FeedParallelL`` and ``FeedParallelC`` in SI units. These rules apply to
standalone 3D DGTD and DGTD subgrids. See :ref:`fdtd-volume-terminal` for
Yee feed options.

.. _dgtd-feed-physics:

Why a physical feed needs a cross section
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two points fix a path and give a direction for measuring voltage. They
do not specify the area carrying the current. Near a long, thin current
filament, Ampère's law gives :math:`H_\phi \simeq I/(2\pi r)`. The
magnetic energy per unit length in an annulus is then proportional to
:math:`\ln(r_{\rm outer}/r_{\rm inner})`. With no physical inner radius,
the computed field close to the source depends on how the mesh represents
the filament. An impedance measured at that same source can change even
when distant fields appear stable.

When the physical dimensions are known, use a **named volume**. For
example, in a vacuum gap between flat conductor faces use

.. code-block:: python

   region.add(g.Cylinder(p1=(0.040, 0.040, 0.030),
                         p2=(0.040, 0.040, 0.032),
                         r=0.001, tag="feed_gap", material_id="free_space"))
   gap = dict(gap="feed_gap", polarisation="z")

Fit the two end faces to the conductors. Preserve the material in the
gap and avoid cutting away metal. Use a tagged ``Box`` for a rectangular
contact, or an existing physical group for an imported mesh. The same
rule applies inside a 3D DGTD subgrid. Keep the whole feed away from the
subgrid boundary. For a 2D voltage terminal the corresponding region is
an area with the solver's extrusion convention.

For an axial prism of length :math:`L` and area :math:`A`, the voltage
and impressed current density use the same spatial weighting,

.. math::

   V = -\frac{1}{A}\int_{\Omega_g} E_z\,d\Omega,\qquad
   \mathbf J_{\rm imp} = \frac{I}{A}\,\hat{\mathbf z},\qquad
   -\int_{\Omega_g}\mathbf E\cdot\mathbf J_{\rm imp}\,d\Omega=VI.

For a uniform round current the magnetostatic field **inside** the
column varies as :math:`I r/(2\pi a^2)` and vanishes on the axis.
This local argument explains the regularisation. The full transient
also includes displacement current, conductor charges and fringing.

**Charge balance.** Current crosses the end faces with opposite outward
signs and has zero normal component on the sides of a straight prism.
The continuity equation :math:`\partial_t\rho=-\nabla\cdot\mathbf J`
still requires the terminal charges and any conductor return current
to balance. A line current can satisfy continuity with appropriate
endpoint charges. A finite area alone proves neither local charge
conservation nor a discrete Gauss law. The work identity above checks
the reciprocal coupling of the circuit and field.

For a tagged axial ``Cylinder`` with **linear** native DGTD geometry,
the mesher extrudes one inscribed polygon with ``curvature_points``
sides. This keeps side facets parallel to the current. A cylinder with
independently triangulated rings can have tilted side facets. Curved
native geometry and imported meshes retain their own geometry maps.
Hold the physical cross section fixed while refining the surrounding
mesh. Then check the circle resolution separately.

Small feeds can require fine elements and higher local field orders.
For standalone DGTD, use ``lts-ab3`` to reduce the impact on the global
step. For a DGTD subgrid, use ``lts-verlet`` to limit the extra work per
Yee step. These are the respective automatic choices. Both allow up to
four time levels. See :ref:`dgtd-feed-resolution` for the effect of
radius and order on accuracy and time steps, and :ref:`cst-feed-study`
for numerical tests and related methods.

.. _dgtd-line-feed:

Transmission-line port
^^^^^^^^^^^^^^^^^^^^^^

Use ``TransmissionLine`` to connect a matched, semi-infinite line
directly to the gap. The waveform gives the incident voltage
:math:`V^+` at the gap. The positive ``resistance`` sets the
characteristic impedance :math:`Z_0` in ohms.

.. code-block:: python

   region.add(g.TransmissionLine(**gap, resistance=50, waveform_id="pulse"))

The reflected voltage is :math:`V^-=V-V^+`. The current into the antenna
is :math:`I=(2V^+-V)/Z_0`. For example, a matched 50 Ω load returns no
wave, so the gap voltage equals the incident pulse.

The first line writes ``Vinc``, ``Iinc``, ``Vtotal`` and ``Itotal``
under ``tls/tl1``. To read its reflection spectrum from an open HDF5
file ``out`` for a standalone run, select the frequencies with adequate
incident signal and mesh resolution.

.. code-block:: python

   line = out["tls/tl1"]
   valid = line["valid_S11"][:].astype(bool)
   frequency = line["frequency"][:][valid]
   s11 = line["S11"][:][valid]

For a subgrid, use ``out["dgtd/tls/tl1"]``. Inspect ``source_valid``
and ``mesh_valid`` separately to see why a frequency was excluded.

When you specify ``start`` and ``stop`` on a transmission line, magnetic
frill or finite-resistance voltage source, the port also records
``Vgenerator_applied`` in volts. Each entry is the mean drive applied
over an integration interval. For a planar resistance this is a half-step.
The dataset's ``SampleInterval`` and ``TimeSampleOffset`` locate each
entry at the interval midpoint. The transform includes only intervals
completed by the final output sample.

``Vgenerator`` and ``Vinc`` retain their instantaneous output samples.
A short pulse can fall entirely between these samples. The incident
and total current spectra use the applied drive and the measured port
response so the pulse still contributes. Check the port attribute
``GeneratorSpectrumSampling="interval_mean"`` for this convention.
The incident signal and mesh validity masks still apply.

For lines, voltage sources and network port outputs, ``spectrum_limit=10``
stops the reported spectrum at the mesh limit for ten samples per shortest
wavelength. Change this number to select a different resolution. Use
``spectrum_limit="nyquist"`` to keep the full FFT including underresolved
frequencies. This leaves the resolution mask in place. Filter impedance
and admittance with ``valid_Zin`` and ``valid_Yin`` respectively.
A passive network can have a measurable impedance without a driven
reflection coefficient.

Magnetic frill on a PEC wall
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a monopole extending from a PEC plane in the positive axial direction,
use ``MagneticFrillSource`` on a standalone 3D RK4 or AB3 domain.
The following feed sits on the bottom face at z = 0, in air.

.. code-block:: python

   base = (0.015, 0.015, 0)
   region.add(g.ThinWire(p1=base, p2=(0.015, 0.015, 0.016), radius=0.002))
   region.add(g.MagneticFrillSource(
       p1=base, polarisation="z", waveform_id="pulse", zcoax=50
   ))

The wire or axial PEC cylinder sets inner radius :math:`a`. The model
assumes the coax has the same uniform lossless dielectric as the aperture.
It uses :math:`b = a \exp(2\pi Z_0 / \eta)` for the outer radius, where
:math:`\eta` is the intrinsic impedance of that dielectric. The whole
annulus must lie on the fitted PEC wall. The magnetic load uses the
azimuthal field to measure current, with voltage :math:`2 V^+ - Z_0 I`.
Each wall triangle sampled by the aperture uses a centered PEC flux.
The drive itself covers only the annulus. Refine the antenna mesh to
check convergence of the feed current.
Inspect ``frills/frill1`` for both radii, the line traces and S11.
Use ``frill1`` as the port ID for power normalization.

.. _dgtd-voltage-feed:

Voltage source
^^^^^^^^^^^^^^

Use ``VoltageSource`` when the specified waveform is the generator’s
open-circuit voltage :math:`V_g`. With a positive series resistance
:math:`R`, the current into the antenna is :math:`I=(V_g-V)/R`.

.. code-block:: python

   region.add(g.VoltageSource(**gap, resistance=50, waveform_id="pulse", id="feed"))

A 1 V generator with 50 Ω series resistance delivers 0.5 V to a matched
50 Ω load. To reproduce the preceding line drive with this source, double
the waveform amplitude and set :math:`R=Z_0`. This factor of two matters
when comparing absolute fields from the two feeds.

Set ``resistance=0`` to impose the gap voltage during the drive interval.
For this hard source, ``reference_impedance`` sets the wave decomposition
for reporting :math:`S_{11}` and defaults to 50 Ω. A finite-resistance
source uses its series resistance. Read ``Vgenerator``, ``Vtotal``,
``Itotal``, ``Zin`` and ``S11`` under ``ports/feed``. Apply ``valid_S11``
to the reflection spectrum. For a hard source, use ``time_current`` for
the current samples if the run ends before a final current evaluation.

.. _dgtd-network-feed:

Network terminal
^^^^^^^^^^^^^^^^

Use ``NetworkTerminal`` for a frequency-dependent feed or load. In this
example the antenna sees a 50 Ω resistor in parallel with a 1 pF
capacitor. ``RationalNetwork`` defines the admittance and
``NetworkTerminal`` connects it to the gap.

.. code-block:: python

   region.add(g.RationalNetwork(id="rc", conductance=1 / 50, capacitance=1e-12))
   region.add(g.NetworkTerminal(**gap, network_id="rc", id="feed"))
   region.add(g.NetworkExcitation(terminal_id="feed", waveform_id="pulse"))
   region.add(g.NetworkPort(terminal_id="feed", reference_impedance=50))

Omit ``NetworkExcitation`` to leave a passive termination on a second
feed. Include ``NetworkPort`` to record voltage, current and spectra
under ``ports/feed``. Its ``reference_impedance`` sets the reporting
reference. The resistor and capacitor in ``RationalNetwork`` determine
the physical load. ``Inetwork`` is positive into the circuit. The solver
uses the opposite current direction for ``Zin`` and the wave amplitudes
at the antenna. Check ``valid_S11`` before plotting reflection.

.. _dgtd-eigenmode-port:

Eigenmode port
^^^^^^^^^^^^^^

Use ``EigenmodePort`` to excite or measure guided modes. In 3D, the
port solves Maxwell's equations on a triangulated cross section.
In :ref:`2D <dgtd-2d>` the aperture is a line. In both cases the solver
projects the time-domain fields onto the resulting modes. When only
port 1, mode 1 is driven, its reflected amplitude divided by its incident
amplitude gives :math:`S_{11}`.

DGTD solves the aperture at each requested output frequency. The
:doc:`Yee tracking guide <eigenmode_tracking>` describes a different
procedure that interpolates between anchors. For DGTD, see
:ref:`dgtd-open-verification` and :ref:`eigenmode-port-output`.
For large apertures, see :ref:`dgtd-cuda-modes` for the optional CUDA and Metal
mode solvers and their memory requirements.

Coaxial feed in the monopole example
""""""""""""""""""""""""""""""""""""

The :ref:`monopole <dgtd-antenna>` uses a reference plane 6 mm below the ground disk.
The fundamental coaxial mode is transverse electromagnetic (TEM). Both
fields lie in the cross section. Integrating the electric field from pin
to shield gives the voltage. The voltage and modal power determine the
characteristic impedance of the line.

The following excerpt uses the monopole script’s ``point`` helper and
its own waveform. ``EigenmodeBand`` specifies the analysis frequencies.
The aperture extends just beyond the 4.6 mm bore radius to include every
rim triangle. ``direction="+"`` points along :math:`+z` toward the
antenna. ``EigenmodeExcitation`` launches mode 1 of port 1.

.. literalinclude:: ../../examples/dgtd/coaxial_monopole/monopole.py
   :language: python
   :start-at: frequencies = tuple
   :end-at: EigenmodeExcitation(
   :dedent: 4

The script sets ``PORT_Z_MM = -6`` and ends the coax bore and pin at
the reference plane. With ``matched=True`` the port continues that section,
places the source in the extension and terminates the far end in a PML.
Native CAD inserts the reference cut before meshing. An imported mesh
must already contain the cut. The :ref:`archived comparisons <dgtd-results>` used
a physically meshed feed extension and a dedicated absorber.

The script requests seven output frequencies from 3 to 6 GHz within a
band that extends to 18 GHz. Its mesh targets the 3–6 GHz comparison.
For a higher band, check the source spectrum, mesh resolution and the
number of propagating modes. A standalone eigenmode port supports RK4,
AB3 and LTS-AB3. A subgrid supports Verlet and LTS-Verlet.

.. _dgtd-coherent-drives:

Driving several modes
"""""""""""""""""""""

A port can launch several of its measured modes at the same time. Declare
one excitation per distinct ``(port, mode)`` pair. For example, to drive
two propagating modes already declared on port 1 in quadrature, use

.. code-block:: python

   region.add(g.EigenmodeExcitation(port=1, mode=1, power=0.5))
   region.add(g.EigenmodeExcitation(port=1, mode=2, power=0.5,
                                    phase_deg=90, plot_waveform=True))

Use a shared waveform ID or leave all drives on ``"auto"``. At positive
frequencies, a drive scales its own sheet by
:math:`A\exp(i\phi-2\pi i f\tau)`, with :math:`A` from ``amplitude`` or
the square root of ``power``, phase from ``phase_deg`` and delay from
``delay_s``. A delay changes the phase slope across a band. Choose the
time window to contain the delayed signal and its response. The padded
inverse transform discards samples outside that window. A requested PNG
shows the individual drive and its DFT. For simultaneous drives, filenames
include both the port and mode numbers.

Read the arrays under ``eigenmode_ports/portN``. Each row corresponds to a
requested mode and each column to a frequency.

* For one isolated incident channel :math:`j`, ``S`` contains
  :math:`b_i/a_j` for every measured channel :math:`i`. The same values
  and validity flags are in ``<output>_sparameters.csv``.
* For simultaneous drives, ``active_S`` contains :math:`b_i/a_i` on
  each excited channel. ``active_S_driven`` marks those rows. Undriven
  rows contain NaN. See also ``<output>_active_sparameters.csv``. Separate
  single-drive cases are needed to identify all columns of a network.
  An additional active dipole, plane wave or terminal in the same
  region, on the Yee host or on another subgrid also makes the port
  response a simultaneous-drive measurement. Passive loads and sources
  with zero waveform amplitude or zero study scale leave the isolated
  column available.
* Inspect ``coefficient_valid_S`` or ``coefficient_valid_active_S`` before
  using a ratio. Restrict power comparisons to ``power_wave_valid_S`` or
  ``power_wave_valid_active_S``. The raw complex ``incident`` and
  ``outgoing`` spectra remain available on every channel.
* For antenna normalization, incident power uses the driven modes only.
  Accepted power includes all propagating channels and their cross terms.
  The ``power_basis_valid`` mask separates transporting modes from
  evanescent diagnostics. Check ``power_matrix_valid`` before using
  ``power_matrix`` and ``electric_cross_power_matrix``. A failed
  verification on a transporting channel invalidates that power calculation.

.. _dgtd-open-verification:

Checking modal convergence and open guides
"""""""""""""""""""""""""""""""""""""""""""

Use ``EigenmodePort(..., verification="full")`` to repeat each modal
solve after bisecting each line segment or splitting each triangle into
four mapped children. The solver checks the original fields against the
refined basis using the physical mass matrix. For repeated roots the
check compares the subspaces. This verification leaves the time-domain
mesh and the launched profiles unchanged.

For a bound mode of an open dielectric guide, choose an interior aperture
across the guide and set ``open_aperture=True``. The solver checks the
finite window with temporary PEC truncation in the modal problem. It
also solves on two concentric windows of 1.25 and 1.5 times the width
in each transverse direction. Keep the largest window outside the PML
and inside the domain. Native CAD inserts the cuts. An imported mesh
must already have conforming partitions. The volume mesh has no wall
on the artificial rim. Supply a suitable domain termination and, if
needed, a separate ``launch_offset``. Keep ``matched=False`` on an open
aperture. This procedure tests transverse confinement of
bound modes. It cannot recover radiation continua or leaky resonances.

In the simulation or mode-field file, ``verification/passed`` is ordered by
frequency and then requested mode. Inspect ``mesh_overlap``,
``mesh_beta_drift`` and the corresponding ``padding_25_`` and
``padding_50_`` datasets for failed checks. Drift is
:math:`|\Delta\beta|/\max(|\beta|, k_0)`. When modes form a group, the trial solve must recover
the same multiplicity. The solver checks the worst drift after matching
the complex propagation constants and the relative change in the
propagation operator on aligned subspaces. The larger value is reported.
Together these checks distinguish a change of basis from a split pair of
roots. Edge fractions measure the largest fraction of electric or magnetic squared norm on the outermost
elements. Adjust ``verification_overlap``, ``beta_drift_tolerance`` and
``edge_fraction_max`` via ``tracking_config``. Failed checks clear the
power validity mask. Verification solves count towards ``max_solves``.

Aperture mesh and modal order
"""""""""""""""""""""""""""""

Each triangle in the port aperture inherits the permittivity, permeability and electric and magnetic conductivities
of the adjoining volume. Continue the feed's cross section, material
distribution and conducting sidewalls through the backing. At an
impedance wall the aperture solver evaluates the surface admittance at
each frequency. The time-domain guide uses the assigned surface law.

The port solves a two-dimensional finite element problem before the DGTD
time loop starts. With the default P2 volume, the transverse field uses
second-order Nédélec elements and the longitudinal component uses continuous
P2 elements. The default port order is one for P1 volumes and two for
P2 through P6. For a port convergence study, keep the volume mesh and
order fixed and set ``element_order`` on the port. Choose an integer from
one through the smaller of four and the volume order. On P1 through P4
volumes, ``"match"`` follows the volume order.

The port inherits its geometry from the volume mesh. Keep the aperture
in a single plane, including all its edge and face nodes. Its outline can
follow a curved wall. For example, a P3 volume with the default generated
geometry gives a cubic representation of a coaxial rim and a second-order
modal field. To vary the shape approximation independently, set
``geometry_order`` on ``DGTDMesh``.

On curved triangles the solver maps the transverse Nédélec functions
with the covariant Piola transformation, which preserves tangential line
integrals. It projects the resulting fields onto the DG trace using the
physical area element. The port also uses this area element to compute
modal power and tracking overlap. Impedance walls use the arc length
along the mapped rim.

Launching a higher mode in WR-90
""""""""""""""""""""""""""""""""

For example, a WR-90 guide has a 22.86 mm by 10.16 mm bore. For a straight
guide along +z with its reference plane at 30 mm, the following declarations
measure the first two modes and launch the second. The 15–16 GHz band is above
the first two modal cutoffs in an air-filled guide. The backing extends toward
smaller z. Set the DG mesh size to resolve the transverse field variation as
well as propagation in the guide.

.. code-block:: python

   region.add(g.EigenmodeBand(id="guide", fmin=15e9, fmax=16e9, points=5))
   region.add(g.EigenmodePort(port=1, direction="+", modes=(1, 2),
                              p1=(0, 0, 0.030), p2=(0.02286, 0.01016, 0.030),
                              matched=True))
   region.add(g.EigenmodeExcitation(port=1, mode=2, waveform="auto"))

Matched ports
"""""""""""""

With ``matched=True``, DGTD extrudes the reference triangles behind
the port, copies their material assignments and extends the conducting rim.
Each prism is split into tetrahedra. The extension connects to the device
only at the aperture. It contains a uniform launch section followed by a
Cartesian PML. For the WR-90 port above you can also specify each setting
explicitly. The enclosing port supplies its number.

.. code-block:: python

   region.add(g.EigenmodePort(
       port=1, direction="+", modes=(1, 2),
       p1=(0, 0, 0.030), p2=(0.02286, 0.01016, 0.030),
       matched={"length_cells": 30, "pml_cells": 12, "source_clearance_cells": 6},
   ))

.. note::

   DGTD rejects separate ``VirtualWaveguide`` declarations. When migrating
   from FDTD, move the settings into ``matched`` on the corresponding
   ``EigenmodePort``. The legacy FDTD Python and hash declarations will be
   removed in gprMax 5.0. See :ref:`legacy-virtual-waveguide`.

Each axial layer has the median corner-to-corner edge length of the
triangular aperture. The extrusion repeats all geometry nodes, so the
launch and reference cuts have identical transverse maps.
The example places the source 12 layers behind the reference plane and six
layers ahead of the PML. For an imported mesh, put the aperture on existing
triangular faces. With native solids, the mesher inserts the reference plane.
On an exterior conducting end face, the aperture opens into the matched
guide. Its longitudinal walls retain the conductor law assigned to the rim.

The port may coincide with a material change. No straight length is
required in the physical model. Direction ``"+"`` takes material and
wall laws from the increasing-coordinate side of the aperture, and
``"-"`` takes them from the decreasing-coordinate side. A taper can start
at the aperture, including on an imported STEP part. Material on the
detached side does not define a separate incident medium. Keep any
physical junction you want to measure on the device side of the cut.

Use ``matched=False`` for a port on an internal plane of the physical model.
The domain now determines what happens to outgoing waves. For an absorbing
end use a domain PML or a fitted ``PMLSlab``. A PEC end reflects. Optionally
set ``launch_offset`` in metres and extrude the same material cross section
from the reference plane through the launch plane. DGTD checks
all three constitutive axes, conductivities and dispersion poles. Two
material names can describe the same law. If the two cuts have different
triangulations, DGTD projects the reference fields onto the launch cut.
Their areas and coverage must agree. Use a matched guide if independent
meshing gives the cuts different approximations of a curved rim.

The integration step accounts for the peak damping of every port PML, including
undriven ports. A thinner absorber can shorten the standalone time step
or increase the number of DG steps per Yee half step.

Tracking modes and choosing polarizations
"""""""""""""""""""""""""""""""""""""""""

Both Yee and DGTD ports default to ``tracking="auto"``. DGTD uses this
method for both line and triangular ports. Every requested measurement
frequency gets a finite-element solve. Automatic source anchors also
cover the significant sampled spectrum of the drive. A single explicit
anchor fixes the launch profile while the receiving modes are still
solved at every measurement frequency. When specifying several anchors,
include the ends of the significant spectrum if it extends beyond the
measurement band. A geometry preview uses the same drive spectrum when
the time window is long enough. For a shorter preview, check
``mode_tracking`` attribute ``DriveSpectrumChecked`` before using the
exported frequencies to plan a transient.

Two checks can insert additional frequencies.

* The squared normalized overlap of the electric and magnetic fields
  tracks the identity of each mode. Both solvers scale the magnetic field
  by the free-space impedance. DGTD integrates these products over the
  aperture. An ambiguous match or a score below ``tracking_overlap=0.8``
  triggers a new solve between the two frequencies.
* At the arithmetic midpoint, the solver interpolates the fields and
  effective index, then checks the Maxwell equations with the materials
  and wall impedances evaluated there. It solves at the midpoint only if
  the residual exceeds ``midpoint_tolerance=3e-4``. A mode must carry
  forward power at both ends of the interval to enter this check.
  Intervals wholly outside the measurement band use ten times the tolerance.

Set ``tracking_config={"midpoint_refinement": False}`` on ``EigenmodePort``
to record the residuals without adding solves for interpolation error.
The overlap check stays active. ``max_solves`` limits additional adaptive
and verification solves. Required initial frequencies do not use this
budget. A loss of mode identity always stops the build.

The launch and ``EigenmodeFieldOutput`` use the complete set of solved
frequencies. S parameters remain on the original ``EigenmodeBand`` bins.
Each port's ``mode_tracking`` group records ``requested_frequencies``,
``adaptive_frequencies``, ``insertion_reasons`` and ``final_frequencies``
in the results and the mode file. For N final frequencies, the N−1
intervals have ``midpoint_residuals``, ``midpoint_tolerances`` and a
``midpoint_tested`` mask per requested mode. A NaN residual means that no
mode qualified. The attributes ``MidpointRefinementEnabled``,
``NativeSolveCount`` and ``VerificationSolveCount`` describe the run.

At the lowest frequency mode 1 has the largest real part of the squared
propagation constant. As frequency increases, the solver compares the fields
on the aperture. It follows the space spanned by a pair of modes before
matching individual modes. This matters in a circular guide, where two
different linear combinations of the TE11 pair can describe the same field.
The HDF5 array ``tracking_frequency`` includes any intermediate solves.
An undriven matched port uses the same auxiliary PML.

For a square or circular guide with a transverse pair, set
``mode_polarizations="y"`` on a z-normal port to label the pair by the
directions +y and −x of its integrated transverse electric field.
For example, on a square air-filled guide with conducting sidewalls,
the following port uses the full volume order and requires fourfold
symmetry of the aperture. The two corners enclose the square cross section.

.. code-block:: python

   region.add(g.EigenmodePort(port=1, direction="+", modes=(1, 2),
                              p1=(0, 0, 0), p2=(0.02286, 0.02286, 0),
                              element_order="match", symmetry="C4v",
                              mode_polarizations="y", matched=True))

DGTD accepts ``mode_polarizations`` for a transverse-vector doublet of
an aperture with rotational order :math:`n \geq 3`. For Cnv this is
the E1 representation (called E in C3v and C4v). For Cn the two modes
must share a repeated root and have conjugate rotation characters
:math:`m=+1,-1`. The integrated transverse electric fields must span two
independent directions. The solver also checks how all six field components
transform under the aperture rotation and any selected mirror.

For example, a circular guide can carry both TE11 and TE21. A shared
polarization direction selects the TE11 axes while TE21 keeps its angular
basis. A request targeting only TE21 raises a polarization error. Declaring
a pair with ``degenerate`` still requires the same polarization checks.

The default ``symmetry="auto"`` checks rotations and reflections of the
conducting rim, wall laws and material tensors at the solved frequencies.
It checks triangle connectivity and high-order geometry nodes separately.
For example, a rim with 32 identical segments
may have a mesh with only eightfold symmetry. The triangulation can then
give two polarizations slightly different propagation constants. When the
fields transform as a pair, the solver represents the requested polarization
as a combination of both modes. Each keeps its own phase and attenuation
between the launch plane and the reference plane.

For a single mirror, use automatic detection or require ``symmetry="Cs"``.
The mirror can be at any angle in the port plane. At each frequency the solver
tests its action on the full electric and magnetic fields. Within a repeated
root it selects even and odd channels when both parities are present. A mirror
can also give two modes the same parity. A mirror alone does not imply equal
propagation constants. Modes with distinct roots keep their individual
eigenfields under Cs. For Cs, C1, C2 and C2v, omit ``mode_polarizations``
and select the desired channel by its mode index. Setting ``symmetry=None``
also disables polarization selection.

For rotation-only symmetry, specify, for example, ``symmetry="C3"``.
The allowed finite planar groups are C1, Cs, Cn and Cnv for integer n ≥ 2.
An explicit group selects that subgroup of the aperture. Automatic detection
counts the vertices at maximum radius about the rim-vertex centroid and tests
only rotation orders dividing that count. Each possible mirror maps a chosen outer
vertex to a vertex in that same set, including itself.
The detector checks the DG face geometry at its original order, independently
of the FEM field order. A rim represented by a regular polygon has finite
rotational symmetry.

The search window uses the relative separation of the effective indices.
It defaults to ``1e-3`` for first-order ports and ``1e-5`` for higher
orders. For example, if a mesh check on a symmetric square guide shows
a relative split of ``3e-5`` that decreases with refinement, add
``tracking_config={"cluster_gap": 1e-4}`` to the port above. This expands
the list of candidate pairs. The field symmetry check still applies and
the eigenpair residual tolerance remains ``1e-7``.

Use ``degenerate=(1, 2)`` to require that the two requested modes form an
eligible group. If the port rejects the pair, check the cross section,
material axes and mesh resolution. A real material asymmetry can split
the modes even when the mesh is symmetric. To follow the split modes
individually, omit the polarization and group declarations and use
``symmetry=None``. Exactly repeated roots still use a reproducible basis.

Reading modal fields and scattering coefficients
""""""""""""""""""""""""""""""""""""""""""""""""

To inspect the modes on their triangular cross section, add the following
request and run with ``geometry_only=True``. In ``feed.modes.h5``,
``ports/1/vertices`` and ``triangles`` define the corner mesh, and ``barycentric``
locates the samples on the reference triangle. For quadratic and cubic
geometry, ``sample_coordinates`` gives the mapped Cartesian locations in
metres, indexed by triangle, local sample and coordinate. The arrays
``geometry_nodes`` and ``geometry_barycentric`` record the physical geometry
nodes and their reference positions. Each ``fields/Ex/values`` array
is indexed by frequency, mode, triangle and local sample. The other
Cartesian components use the same layout.

Both the field file and the simulation output record ``CrossSectionFEMOrder``
and ``CrossSectionGeometryOrder`` at the port. The ``modal_basis`` subgroup
stores the candidate modes at each
output frequency, including partners needed for a single requested channel.
``native_beta_rad_per_m`` contains the propagation constants and
``native_from_channel`` maps channel amplitudes to native mode amplitudes.
When ``channel_is_eigenmode`` is false, a channel uses several propagation
constants. Use this transform and the native roots for phase translation.
The datasets ``aperture_symmetry_group`` and ``mesh_symmetry_group``
give the finite group at each frequency. ``mirror_point_m`` and
``mirror_angle_rad`` specify the selected line in the transverse coordinates
(y,z), (z,x) or (x,y) for an x-, y- or z-normal port. The angle is measured
from the first axis towards the second. The point and angle are NaN when
the group has no mirror. For each channel, ``mirror_parity`` is +1 for even,
−1 for odd, and 0 for an unverified or inapplicable label.
For Cn, ``angular_index`` gives :math:`m` in the eigenvalue
:math:`\exp(2\pi i m/n)` of the positive rotation acting on a field. For Cnv
it gives the smaller of :math:`m` and :math:`n-m`. A value of −1 denotes an unverified or inapplicable rotational label.
Explicit ``mode_polarizations`` retain their requested orientation and may
combine channels of opposite parity.

The usual ``beta_rad_per_m`` dataset lists the native roots at the selected
indices. Check ``span_overlap``, ``individual_overlap``, ``native_residual``
and the power validity flags before interpreting a closely spaced pair.

.. code-block:: python

   region.add(g.EigenmodeFieldOutput(filename="feed", ports=(1,)))

The HDF5 arrays under ``eigenmode_ports/port1`` have one row per requested
mode and one column per frequency. In the WR-90 example, ``S[0]`` measures reflection
from incident mode 2 into mode 1, and ``S[1]`` measures reflection into mode 2.
Excite one port and one mode per run to build successive network columns.
Read ``beta_rad_per_m`` for phase and attenuation, ``tracking_overlap`` for
branch continuity, and ``coefficient_valid_S`` before interpreting a complex
ratio. Use ``power_wave_valid_S`` when interpreting its squared magnitude as a
power fraction. A lossy guide can have a well-defined complex reflection
coefficient and appreciable reactive modal flux. At those frequencies use
the complex coefficient for phase and amplitude comparisons. Leave out
frequencies with a false power flag when reporting reflected power or gain.
The ``mode_impedance`` array reports the transverse field impedance in ohms.
For a two-conductor TEM mode, ``line_impedance`` gives the circuit impedance
used to renormalize coaxial reflection to a specified reference such as 50 Ω.

.. _dgtd-cuda-modes:

GPU mode solves for DGTD ports
-------------------------------

Set ``mode_solver="metal"`` or ``mode_solver="cuda"`` on a DGTD
``EigenmodePort`` to solve the frequency-domain aperture problem on the
GPU. The ``metal`` and ``gpu`` arguments to ``g.run`` control time
stepping separately. The default aperture solver is
``"cpu"``, including when time stepping runs on a GPU. Both the scalar
line problem in 2D and the mixed vector problem in 3D support this option.
The :doc:`FDTD port <eigenmode_port>` uses the same solver with its own
Yee cross-section matrices.

Installation and use
^^^^^^^^^^^^^^^^^^^^

On macOS, the Metal aperture solver uses the default Metal device. It stores
each real and imaginary component as a pair of single-precision values and
keeps the original residual checks in double precision on the CPU. Its
precision is independent of the time-domain setting ``gpu_precision``.

.. code-block:: bash

   python -m pip install ".[metal]"
   python -m pytest tests/dgtd/test_metal_port_modes.py tests/dgtd/test_cuda_port_modes.py tests/dgtd/test_port_dielectric.py -k metal

For CUDA, use the same PyCUDA installation as for CUDA time stepping. The CUDA toolkit
must provide ``nvcc`` and a loadable cuSPARSE library with the generic
``SpSV`` interface. The port solver needs no separate finite-element package.
From a gprMax checkout, install the CUDA extra and run the port tests.

.. code-block:: bash

   python -m pip install ".[cuda]"
   python -m pytest tests/dgtd/test_cuda_port*.py tests/dgtd/test_port_dielectric.py --gpu-device 0

The mode solver follows the time stepper's CUDA device selection. Otherwise
it uses the current PyCUDA context or device 0 if there is no context.
It restores the caller's context on exit. Use ``CUDA_VISIBLE_DEVICES`` to
limit the visible devices. Missing libraries and failed solves raise errors.

In an existing waveguide model, supply the port on a meshed aperture and
keep the usual band, tracking and termination settings. For example,

.. code-block:: python

   region.add(g.EigenmodeBand(id="guide", fmin=9e9, fmax=11e9, points=9))
   region.add(g.EigenmodePort(
       port=1, direction="+", modes=(1,),
       p1=(0, 0, 0), p2=(0.02286, 0.01016, 0),
       element_order=2, matched=True, mode_solver="cuda",
   ))

At each frequency SciPy factors one shifted sparse matrix on the CPU.
gprMax uploads the two triangular factors and their permutations once.
CUDA reuses cuSPARSE solve plans. Metal applies the sparse triangular
factors with one SIMD group per right-hand side. Both reuse the factors
across Arnoldi steps, restarts and candidate expansions. The GPU stores the transverse basis, applies the
operator, reorthogonalizes each new vector and forms the refined trial
loads. The GPU recovers several candidates together before returning the
block of fields. The CPU solves the small projected problems, checks
the residuals of the recovered mixed fields, constructs physical fields
and assigns mode labels. Large line-mode overlap matrices can use either GPU backend.
Sparse triangular solves expose different amounts of parallel work on
different meshes. Even after GPU warm-up the CPU can be faster.
Compare several frequencies on the intended mesh and hardware before
selecting the solver for a long sweep.

Inspect ``CrossSectionModeSolver``, ``CrossSectionModeAlgorithm``, ``CrossSectionUnknowns`` and
``CrossSectionTransverseUnknowns`` in the port output to confirm the
solver, algorithm, mixed dimension and transverse vector length. A repeated eigenvalue
can produce a different basis for the same subspace. Compare propagation
constants, field subspaces and normalized observables.

Why the basis can be smaller
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Shen, Zha and Podilchak, *CUDA-Accelerated Refined Arnoldi Solver for
Periodic Electromagnetic Structures*, use a quadratic pencil for the
periodic 3D field. For their companion form, applying the shift-invert
operator to :math:`[v_1;v_2]` can be done by solving

.. math::

   (A_0 + \sigma A_1 + \sigma^2 A_2) w_1
     &= -(A_1 + \sigma A_2) v_1 - A_2 v_2, \\
   w_2 &= v_1 + \sigma w_1.

This halves the dimension of that sparse factorization. A general
quadratic problem can still have twice as many roots as field unknowns.
Representing both blocks in a shared orthonormal field basis is one way
to reduce Krylov storage.

For a straight DGTD aperture the propagation dependence is known.
With transverse electric field and scaled longitudinal potential the
eigenvalue is already :math:`\lambda=(\beta L)^2`. The mixed matrices are

.. math::

   A=\begin{bmatrix}K&0\\G^T&Q\end{bmatrix},\qquad
   B=\begin{bmatrix}M&G\\0&0\end{bmatrix}=J R,\qquad
   J=\begin{bmatrix}I\\0\end{bmatrix},\quad R=[M\;\;G].

For :math:`S=A-\sigma B`, the GPU solver iterates on transverse loads with
:math:`T=R S^{-1}J`. Given :math:`Ty=\mu y` with :math:`\mu\ne 0`, recover
:math:`x=S^{-1}Jy` and :math:`\lambda=\sigma+1/\mu`. Substitution gives
:math:`Ax=\lambda Bx`. This retains the longitudinal constraint even when
:math:`Q` is singular and avoids a dense Schur complement. The sparse
factorization has the original mixed dimension and the basis has only
the transverse dimension. The residual criterion uses the full equations,

.. math::

   \frac{\|Ax-\lambda Bx\|_2}{\|Ax\|_2+|\lambda|\,\|Bx\|_2}
       \leq \mathrm{residual\_tolerance}.

The usual cutoff checks, weak Gauss diagnostics and mode tracking still
apply. The port model assumes a uniform guide along the propagation axis.
A periodic Bloch cell requires its own volume formulation.

For up to 90 transverse unknowns, the GPU applies the shifted solves
and the CPU diagonalizes the full reduced matrix. Larger cuts use
restarted block Arnoldi. Given :math:`T V_m = V_{m+p} \bar H`, each
refined Ritz vector minimizes :math:`\|(\bar H-\mu \bar I)y\|_2` over
unit vectors :math:`y`, where :math:`\bar I` is the identity padded with
zero rows. The smallest right singular vectors give the coefficients
of the trial loads :math:`V_m y`. A repeated root uses independent
singular vectors so that both polarizations remain available.

Lossy guides can have a dominant mode far from the real axis. The sparse solvers
centre their searches over the material loss range and expand the set of
candidates when the current search radius is too small. Expansion reuses
the sparse factorization and stops with an error if the workspace limit
prevents coverage.

A reactive impedance wall can support a mode concentrated near the wall
whose propagation constant lies well outside the bulk range. On a line
aperture, the GPU solver uses the endpoint terms in the weak form to
enlarge the search interval. On a vector aperture, all iterative solvers
estimate transverse decay at the rim and allow for localization near two
walls at a corner. For strong inductive loading, a small projection of
the constrained operator on the CPU also estimates distant roots. These
estimates guide the choice of shift. Each returned eigenpair still has to
pass the full residual check. A small residual alone cannot establish that
the search found every higher-ranked mode. Check mode order and field
localization as the aperture mesh is refined.

Multiport and array studies
---------------------------

See :ref:`study-dgtd` for measured excitation files, dipole scans,
plane-wave sweeps, terminal source switching and voltage-port studies.

For a two-feed antenna, define both ``EigenmodePort`` objects on the same
domain and add one ``EigenmodeExcitation``. Pass that excitation to an
``EigenmodeStudy``. Each case drives one port and records all outgoing and
incident waves. At each frequency the study solves :math:`S A=B`, where
the columns of :math:`A` and :math:`B` contain those measured waves.
Use a common frequency list for the ports and the far-field transform.

.. code-block:: python

   # The domain already contains ports 1 and 2 and a far-field cut "ff/cut".
   drive = g.EigenmodeExcitation(port=1, mode=1, waveform="auto")
   domain.add(drive)
   cases = [g.StudyCase(f"drive{p}", [g.ObjectState(drive, port=p, mode=1)])
            for p in (1, 2)]
   state = g.ArrayState("quadrature", [g.ModalWeight(1, 1),
                                       g.ModalWeight(2, 1, phase_deg=90)])
   book = g.ArrayCodebook([state], embedded_far_fields=[g.EmbeddedFarFieldSpec("ff", "cut")])
   study = g.EigenmodeStudy(cases, codebook=book)
   g.run(scenes=[scene], study=study, outputfile="array")
   response = study.result.evaluate_array_state(state)
   print(response.frequency[response.valid], response.active_reflection[response.valid])

Include one case for each declared port and mode. The aggregate file
``array_study.h5`` stores the complex matrix as ``S[frequency, output, input]``.
The power-wave validity masks identify usable bins. The embedded complex
fields retain their relative phases, so another set of scan weights can be
evaluated from the same study.

.. _dgtd-scattering:

Plane waves, absorbers and radiation
====================================

.. _dgtd-scattered-plane-wave:

Plane-wave excitation for scattering
------------------------------------

Place a total-field/scattered-field (TF/SF) box around the object to
illuminate it from a prescribed direction. Inside the box, the solver
advances the total electric and magnetic fields. Outside, it advances the
scattered fields. A closed NTFF surface outside the six injection faces
therefore measures scattering directly. This example illuminates a target
centred at (81, 81, 81) mm and records its bistatic radar cross section
(RCS) at two frequencies. Use a larger domain that leaves room outside
the NTFF surface for the absorbing layer.

.. code-block:: python

   region.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
   region.add(g.DiscretePlaneWaveAngles(
       p1=(0.045,) * 3, p2=(0.117,) * 3, theta=70, phi=35, psi=90,
       waveform_id="pulse"))
   region.add(g.NTFFSurface(p1=(0.030,) * 3, p2=(0.132,) * 3, id="scatter"))
   region.add(g.NTFFFrequencyTransform(surface_id="scatter", id="band",
                                        frequencies=[3e9, 4e9]))
   region.add(g.NTFFFarField(transform_id="band", id="cut", theta=[40, 70, 100],
                             phi=[35, 35, 35], outputs=["rcs", "Etheta", "Ephi"]))

The incident electric field follows the selected waveform at the upstream
corner of the box. For a uniform lossless medium the solver delays that
waveform at each surface point by the propagation time. Keep both sides
of each injection face in the same local material and clear of the PML.
For the axial illumination of layered soils and lossy or dispersive
materials on CPU, CUDA and Metal see :ref:`dgtd-terrain`. For RCS use a uniform
lossless isotropic background. Scatterers can use the DG volume and wall materials
described in :ref:`dgtd-geometry`. When building native geometry, Gmsh inserts the six
rectangles before meshing. An imported mesh must already resolve them as
interior triangle faces. The uniform lossless TF/SF source works with every
time integrator available on its region on CPU, CUDA and Metal.
The output ``ntff/scatter/frequency/band/far_field/cut/fields/rcs`` is
in square metres. Its normalization uses the incident spectrum evaluated
at the centre of the TF/SF box with the same window as the surface fields.
Use one plane-wave excitation per RCS run. The closed NTFF box must strictly
enclose the physical scatterers, including conducting sheets and the faces
of excluded PEC, PMC and impedance solids. Keep its integration elements
clear of the domain absorber and any port backing PML.

Both frequency and direct-time observations must strictly enclose
each active TF/SF box. A wave with zero amplitude or zero study
scale retains its original declaration index and is skipped when
choosing an incident reference. If illumination uses a layered or
dispersive profile, you can request raw fields on a suitable exterior
surface. RCS and planar scattering width require a single homogeneous,
lossless reference wave. Symmetry-completed surfaces cannot supply an
RCS reference. Their ``rcs_valid`` entries are false when present.

Read the Boolean array ``rcs_valid`` in the transform group before plotting.
The default incident spectral power floor is −40 dB relative to the peak
over the sampled source record. Set ``rcs_incident_floor_db`` on
``NTFFFrequencyTransform`` or ``KSIRFrequencyTransform`` to override the
``DGTDSolver`` value for one transform. For example, use
``rcs_incident_floor_db=-30`` to accept incident power at or above 0.1%
of the peak. A request for a single weak frequency uses
the same full-band reference. Invalid RCS values are NaN. The transform
also records ``incident_relative_power_db``. Each RCS far-field group holds
``rcs_co`` and ``rcs_cross`` in square metres. The co-polar axis is the
incident electric polarization projected into the observation plane. Along
the incident electric axis, the incident magnetic polarization fixes the
cross-polar axis. The two components sum to total RCS.

The incident mask measures illumination bandwidth. To measure numerical
scattering at a deep null, repeat the run with the target replaced by the
background material and compare both polarizations at the same angles.
The :ref:`sphere driver <dgtd-sphere>` accepts ``--empty`` and records the maximum residual RCS
in each cut pair for every valid frequency.

Absorbing boundaries
--------------------

Add ``PMLThickness`` to a standalone domain to place a **perfectly
matched layer** (PML) around its exterior. Outgoing waves lose amplitude
as they cross the layer. Its thickness is part of the box dimensions
specified by ``DGTDDomain``.

The :ref:`monopole <dgtd-antenna>` uses a 60 mm box with a 9 mm
exterior layer on all six sides. That leaves 21 mm of physical space
on each side of the antenna origin. A six-entry ``thickness_m`` can set
different depths in the order :math:`x_-,y_-,z_-,x_+,y_+,z_+`.

.. code-block:: python

   domain.add(g.PMLThickness(thickness_m=0.009))

To give the top layer a depth of 12 mm in a different model, replace the
scalar with ``(0.009, 0.009, 0.009, 0.009, 0.009, 0.012)`` and check the
clearance from the sampling surface. Specifying metres keeps the absorber
depth fixed when refining the mesh. A matched port has its own absorber in
the auxiliary guide.

.. _dgtd-pml-profiles:

Grading an absorber
^^^^^^^^^^^^^^^^^^^

The native 2D and 3D solvers use Cartesian UPML. The default cubic taper
works with a physical depth in metres. To change the taper, add a
``PMLCFS`` to the DG domain. Omitting ``profile_id`` sets its global
profile. Choose ``constant`` or a polynomial from ``linear`` through
``octic``. The ``forward`` direction increases conductivity towards
the terminating wall. The ``reverse`` direction puts the highest
conductivity near the entrance. A smooth rise from zero usually gives a
smaller reflection from the discretized layer.

.. code-block:: python

   domain.add(g.PMLFormulation("UPML", id="feed"))
   domain.add(g.PMLCFS(
       profile_id="feed",
       alphascalingprofile="constant", alphascalingdirection="forward",
       alphamin=0, alphamax=0,
       kappascalingprofile="constant", kappascalingdirection="forward",
       kappamin=1, kappamax=1,
       sigmascalingprofile="quartic", sigmascalingdirection="forward",
       sigmamin=0, sigmamax=None,
   ))
   domain.add(g.EigenmodePort(
       port=1, p1=(0, 0, 0), p2=(0.02286, 0.01016, 0), direction="+", modes=1,
       matched={"pml_profile": "feed"},
   ))

Put the matched port's profile
on the DG region that owns it, including in a coupled run. A named guide
can use a different taper from the exterior.

``sigmamin`` and ``sigmamax`` are in S/m. The corresponding stretch rate
is :math:`\sigma/\epsilon_0`. With zero minimum and automatic maximum
(``None``), changing polynomial order preserves the integral of the
continuous damping profile. Stronger damping may reduce the time step.
DGTD accepts one term per profile, with :math:`\alpha=0` and
:math:`\kappa=1`. Shifted or multipole RIPML belongs to the Yee solver.

Fitted interior slabs
^^^^^^^^^^^^^^^^^^^^^

A standalone domain may also place a one-axis absorber inside the
physical region. This example creates a load open at ``x=0.030`` m,
with its strongest damping at ``x=0.045`` m. The slab is filled by the
materials already present.

.. code-block:: python

   domain.add(g.PMLSlab(
       p1=(0.030, 0.015, 0.015), p2=(0.045, 0.045, 0.045),
       maximum_face="xmax", profile_id="feed", id="load",
   ))

Native CAD imprints the entrance and adds PEC plates on the four sides
and far end. In 2D use an infinite upper extent along the invariant
axis. The planar slab then has two sides and one far end. For imported
Gmsh geometry or a supplied mesh use ``build_pec=False``, supply the
enclosure and ensure that facets conform to the slab bounds. Exposed
sides can cause reflection or instability. Slabs must fit wholly in the
physical mesh and cannot overlap each other or another PML. Keep probes,
sources and measuring surfaces clear of all absorbing elements. Check
the mesh resolution in the direction of damping and compare a thicker
or more finely meshed slab when measuring small reflections.

HDF5 stores custom profiles under ``dgtd/pml``. For this example
``dgtd/pml/slabs/load/elements`` identifies the triangles or tetrahedra
in the absorber. Each terminated modal port stores its resolved grading
under ``pml``.

.. _dgtd-ntff-flux:

Far field
---------

The monopole example uses a near-to-far-field (NTFF) transform to
calculate its radiation pattern from fields on an ``NTFFSurface``.
Each active rectangle of the box must follow interior mesh faces. With
native solids and STEP geometry, gprMax fits the rectangles during mesh
generation. For imported Gmsh geometry,
partition the air at the observation box before meshing. The
:download:`horn CAD file <../../examples/dgtd_subgrid/horn/dgtd_horn.geo>`
shows how to add an interior shell. If a fixed mesh lacks matching
triangles, the error identifies the face and its covered area.

Each triangle contributes once. At each synchronized sample the solver
matches the nodes on both sides and forms equivalent electric and
magnetic currents. Let :math:`\mathbf n` point out of the box, let
:math:`\langle u\rangle` denote the arithmetic mean of the two traces
and let :math:`[u]=u_\mathrm{inside}-u_\mathrm{outside}`. With local wave
impedance :math:`Z` the standalone upwind currents are

.. math::

   \mathbf J^* = \mathbf n \times \langle\mathbf H\rangle -
                  \frac{[\mathbf E_t]}{2Z}, \qquad
   \mathbf M^* = -\mathbf n \times \langle\mathbf E\rangle -
                  \frac{Z[\mathbf H_t]}{2}.

Only tangential field jumps contribute. A DGTD subgrid uses the
centered currents, retaining the two cross products alone. In 2D the
same choice of trace supplies the scalar and its normal derivative on
each contour edge.

Place the closed ``NTFFSurface`` in a homogeneous, lossless region between
the antenna and the exterior absorber. Put every active point source
strictly inside the box, including driven network terminals. Check
the full source path when scanning. A source on the box is ambiguous.
The monopole's box has a half-width
of 18 mm, leaving 3 mm to the inner PML edge. The example inserts a vacuum
box of half-width 20 mm before adding the conductors. This partitions the
mesh so that the tetrahedra on both sides of the observation surface
stay clear of the absorber.

``NTFFFrequencyTransform`` samples the surface fields. ``NTFFFarField``
specifies angular cuts and field components. Here :math:`\phi=0^\circ` and
:math:`\theta` runs from the positive to the negative antenna axis.

.. literalinclude:: ../../examples/dgtd/coaxial_monopole/monopole.py
   :language: python
   :pyobject: add_radiation_cut

To request a second cut at :math:`\phi=90^\circ` from the same surface
transform, add a second far-field object with its own ID. Both cuts then
use the same phase origin and frequency samples.

.. code-block:: python

   theta = np.arange(0, 181, 5)
   region.add(g.NTFFFarField(id="cut_yz", transform_id="ff", theta=theta,
                             phi=np.full(theta.shape, 90.0), outputs=("Etheta", "Ephi")))

The equivalent-current transform accumulates four tangential components
per face node and frequency. CUDA uses complex doubles and Metal uses
compensated complex single-precision sums. For a P2 triangle with six
nodes, either backend uses 384 bytes per frequency for these sums.
Additional angular cuts share the same transform. The frequency group
records the spatial ``trace``, ``sample_count``, ``sampling_interval``,
``sampling_offset`` and ``accumulator_bytes``. This byte count excludes
mesh data, projection buffers and other device allocations.

For 3D directivity or efficiency requests, the far-field group includes
``radiated_power``, ``maximum_directivity``, ``maximum_directivity_dbi`` and
the corresponding ``maximum_directivity_theta`` and
``maximum_directivity_phi`` angles in degrees. As in FDTD, the peak at
each frequency includes the spherical quadrature and the directions in
that request. A peak can lie outside the plotted cut. Only the quadrature
contributes to radiated power. Its orders and the enclosure radius are
stored as attributes. A zero-power pattern has no defined peak or angles.

.. _dgtd-radiation:

Time histories, finite-distance receivers and saved surfaces
------------------------------------------------------------

A tetrahedral domain or subgrid can place several radiation requests on
the same box. Keep it clear of sources, absorbing layers and walls. For
a homogeneous exterior, enclose every scatterer and material contrast.
For a layered exterior, the material on the box and outside it must follow
the declared stack. A face may cross layer interfaces but should never
lie along one.

An equivalent-current frequency transform with an explicitly omitted
face warns about incomplete radiation data. An external feed must lie
beyond an omitted face and fit within its transverse bounds. Keep the entire
line support or named gap on the same side of the opening. Symmetry images and a specified terminating PEC plane provide
their own closure.

In this example a source near the origin radiates into a homogeneous
background. Coordinates are global metres. The finite-distance receiver
can be beyond the simulation mesh.

.. code-block:: python

   domain.add(g.NTFFSurface((-0.02,) * 3, (0.02,) * 3, "box"))
   domain.add(g.NTFFTimeFarField(65, 0, "box", id="pulse"))
   domain.add(g.KSIRFrequencyTransform("box", "scan", [3e9, 4e9],
                                       save_surface_dft=True))
   domain.add(g.KSIRFrequencyRx((0.12, 0, 0), "scan", outputs=["Ez"]))
   domain.add(g.KSIRTimeRx((0.12, 0, 0), "box", outputs=["Ez"],
                            time_origin="first_arrival"))
   domain.add(g.KSIRFarField(65, 0, "scan", id="cut", outputs=["Etheta"]))

The Kirchhoff surface integral (KSIR) uses the arithmetic mean of each
field and the mean of its two normal derivatives. The solver
differentiates each element polynomial separately and uses the same
outward box normal on both sides, including on curved elements. The
frequency group reports ``normal_derivative_jump_rms``, the area-weighted
root mean square of the difference for each frequency and field
component. With ``save_surface_dft=True``, inspect
``surface_dft/normal_derivative_jump`` for the signed difference at every
quadrature point. Large jumps indicate where to check mesh convergence.

Place every receiver strictly outside a closed box. For points very close
to a face, check convergence under mesh refinement because the Green
function varies rapidly. Use ``KSIRFrequencyRxArray`` and
``KSIRTimeRxArray`` for Cartesian samples or ``KSIRFrequencyRxSpherical``
and ``KSIRTimeRxSpherical`` for radius and angles relative to the box
origin. Finite-distance outputs keep the physical spreading and delay.
``NTFFTimeFarField`` and its array variant report range-normalized
waveforms using the equivalent currents on the closed surface.

The fields share the DG output clock. With CUDA or native Metal, the GPU
projects both traces and, for KSIR, their outward derivatives.
It keeps a short history and deposits delayed contributions into the
receiver or far-field time bins, including layered far fields. The host
reads the completed signals. Allow time for the pulse
to cross the box and for any internal reflections to decay. Check
``terminal_decay_ok`` in the output before interpreting the final samples.

Under ``ntff/box`` the example writes ``time_far_field/pulse``,
``time/rx1``, ``frequency/scan/receivers/rx1`` and
``frequency/scan/far_field/cut``. Each contains a ``fields`` group.
Time series use receiver or direction as the first dimension and time as
the second. Add each receiver's ``time_origins`` offset to ``times``
when using ``first_arrival``. Frequency results have shape
``(frequency, point)`` or ``(frequency, direction)``. Prefix paths
with ``dgtd/`` for a DG region coupled to a Yee host.

Checking antenna power
^^^^^^^^^^^^^^^^^^^^^^

For gain or efficiency, associate every measured port, including passive
loads, with ``NTFFAntennaPorts`` or ``KSIRAntennaPorts`` and use a rectangular
window. Use one ``NetworkPort`` per excited network terminal. Exclude
additional dipoles, plane waves and external drives from this calculation.
Raw far fields and directivity can be requested independently.

The far-field group's ``port_power`` arrays identify each port and give
its incident and signed accepted powers at the transform frequencies.
A passive load can absorb power and thus contribute negative accepted
power. Only active feeds contribute external incident power. Inspect
``mesh_valid``, ``terminal_valid`` and ``source_valid`` before comparing
``gain_valid`` and ``realized_gain_valid``. The incident reference includes
the peak of each driven terminal's stored spectrum, even for a single
requested frequency. When a gated feed stores ``Vgenerator_applied``,
the antenna and absorption calculations use that history and its fine
sample times to include pulses between output samples. The solver evaluates each
terminal's wavelength resolution at the requested frequencies, including
between native FFT bins. A near-zero net accepted power can invalidate
gain while realised gain remains defined.

With ``save_surface_dft=True`` on a closed homogeneous box, the frequency
group stores ``net_surface_power`` in W s². This is the integral of the
real outward Poynting flux from the sampled field phasors, including
their common pulse-transform scale. The far-field group reports
``radiated_minus_surface_power`` when it integrates the pattern, and
``port_power/surface_minus_accepted_power`` when it computes gain or
efficiency. On a lossless antenna these differences help locate a
power imbalance. Test longer records and mesh refinement. In a lossy
antenna the region inside the box can absorb part of the accepted power.

Layered radiation
^^^^^^^^^^^^^^^^^

Specify layers from the positive to the negative end of the chosen axis.
For an air region over a dielectric called ``soil``, a mesh interface at
``z=0`` and a box straddling the interface, use the following declarations.

.. code-block:: python

   domain.add(g.NTFFLayeredBackground("ground", "z", ["free_space", "soil"], [0.0]))
   domain.add(g.NTFFLayeredFrequencyTransform("box", "pattern", "ground", [3e9]))
   domain.add(g.NTFFFarField([20, 160], 0, "pattern",
                              outputs=["Etheta", "exterior_power", "exterior_maximum"]))
   domain.add(g.NTFFLayeredTimeTransform("box", "transient", "ground"))
   domain.add(g.NTFFLayeredTimeFarField(20, 0, "transient", id="up"))

Use positive frequencies, isotropic material IDs and lossless observation
half-spaces. Finite layers can include loss or dispersion in frequency
transforms. Both sides of each triangle must lie in the same local
layer. The upwind current uses its complex impedance at each frequency.
The direct time transform requires a lossless nondispersive
stack and propagating paths. Its ``impulse_tolerance`` and
``max_impulses`` bound the internal reflection calculation. Avoid exact
grazing directions. A single terminal ``"pec"`` can close either end of
the stack. Only a surface face coincident with that termination can be
omitted. Observe on the open side. Two-sided power, efficiency and maxima
require two open half-spaces. The ``exterior_regions`` summaries use
the total radiated power for directivity. RCS requires a homogeneous
incident background.

Reevaluating the angular grid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``save_surface_dft=True``, choose new directions or a new phase
origin after a run. Frequencies are fixed by the saved transform.
For a coupled simulation with a single DG region, pass ``"dgtd/ntff/scan"``.
With multiple regions, include the region ID, for example
``"dgtd/right/ntff/scan"``. Older 3D DGTD files may need an explicit
``origin`` in metres.

.. code-block:: python

   result = g.evaluate_saved_surface_dft("run.h5", "scan", [15, 45], [0, 90])
   ez = result.range_normalized_fields["Ez"]  # two frequencies, four directions

The result contains Cartesian E and H for the Cartesian product of the
angles in degrees. A 3D equivalent-current, KSIR or layered transform uses
the range factor :math:`r\exp(+j k r)` with the observation wave number.
The 2D cylindrical transform uses :math:`\sqrt{r}\exp(+j k r)` and
requires directions in the active plane. The other features in this
section require a tetrahedral model.

Completing a symmetry-reduced box
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In a standalone 3D model, declare each physical reflection plane on
the outer domain face. For instance, if the simulated region begins at
``x=0``, the following box represents an antenna with PMC symmetry.

.. code-block:: python

   domain.add(g.SymmetryBoundary(face="x0", type="pmc"))
   domain.add(g.NTFFSurface((0, -0.02, -0.02), (0.03, 0.02, 0.02), "half"))
   domain.add(g.NTFFFrequencyTransform("half", "full", [3e9]))

The symmetry face replaces the PML there. For imported meshes, label
the planar boundary with the same PEC or PMC condition. At most one
reflection plane per coordinate axis is allowed. Choose the source and
geometry for the required field parity. For a PEC reflection the normal
electric and tangential magnetic components are even. A PMC reflection
reverses those parities.

The solver automatically completes any NTFF box touching the declared
plane. Leave ``omit_faces`` empty. This example extends the effective box
to ``x=-0.03``, with its default origin at ``x=0``. Place finite-distance
receivers outside that completed box. Saved surface DFTs include all
images and the transform records ``symmetry_image_count``. A full-pattern
gain calculation counts a copy of each reduced-domain port in every image.
RCS normalization needs a full model. For a layered transform, use
reflection planes perpendicular to the material interfaces.

.. _dgtd-hp:

Local field order and hp refinement
===================================

Use smaller elements (h) to fit a short geometric feature or resolve a
rapid field variation. Use a higher polynomial degree (p) on larger
elements that still have a smooth but under-resolved field. Keep the
geometry order (q) fixed when comparing field orders on a curved boundary.

For a model whose ``DGTDDomain`` or ``SubGridDGTD`` is named ``region``,
replace its mesh and solver declarations with these settings to
compare against a uniform P3 reference.

.. code-block:: python

   import gprMax as g

   region.add(g.DGTDMesh(preset="normal", max_frequency=3e9, geometry_order=2))
   region.add(g.DGTDSolver(
       field_order=3,
       hp_refinement=g.DGTDHPRefinement(min_order=2, refine_fraction=0.35),
   ))

This chooses P2 or P3 on the original mesh. Add
``mesh_refinement=True`` to the same solver to allow local remeshing.
The two decisions share one short P2 pilot per pass. Use only
``mesh_refinement=True`` for the original P1 pilot and uniform production
degree. Neither pilot advances the production clock. The final mesh and
degrees stay fixed throughout the transient.

A pilot samples up to 33 field states. It measures the energy lost by
projecting P2 fields onto P1 in each physical cell, and the jumps of
tangential electric and magnetic fields on shared faces. The jump
integral uses physical edge lengths in 2D and face areas in 3D, with
mapped tangents and normals on curved elements. gprMax divides each
cell's sum by its perimeter or surface area. Normal field jumps at
dielectric interfaces do not enter this jump term. A large
unresolved fraction flags a cell for possible h refinement. Among
smoother cells, the selection favors a large inradius relative to the
local wavelength and a strong residual. Results transfer to the
nearest pilot element of the same material. Quiet or unsampled regions
use the optical size estimate. The scores are heuristics. Check the
quantity of interest against a finer reference over the same physical
time and frequency band.

The :ref:`buried-pipe comparison <dgtd-hp-examples>` measures how
the minimum field order affects the received echo.

.. _dgtd-hp-settings:

DGTDHPRefinement
----------------

``hp_refinement=True`` is shorthand for ``g.DGTDHPRefinement()``.
``field_order`` sets the maximum polynomial degree. Standalone CPU,
CUDA and Metal runs accept P1 through P6. Yee subgrids support P1 through P4.
Use the following controls to adjust the policy.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 25 16 59

   * - Argument
     - Default
     - Meaning
   * - ``min_order``
     - ``None``
     - Automatic selection uses P2 for a P3 through P6 ceiling and P1 otherwise. Explicit maps allow P1 by default.
   * - ``refine_fraction``
     - ``0.2``
     - Fraction of unprotected cells eligible for promotion to the maximum degree, rounded up. A frequency constraint can raise more cells.
   * - ``smoothness_threshold``
     - ``0.1``
     - Maximum unresolved energy or jump fraction for promotion. Higher values allow less smooth cells to receive a higher order.
   * - ``max_dof_ratio``
     - ``1.0``
     - Upper bound on active field unknowns divided by those of the uniform maximum order on the same mesh. The budget includes protected cells. It excludes auxiliary histories and workspace.
   * - ``resolve_frequency``
     - ``None``
     - Optional positive frequency in Hz for automatic selection. Require ten polynomial intervals per wavelength using local edge lengths and material properties at this frequency. Check other frequencies separately in dispersive media.
   * - ``pilot``
     - ``True``
     - Set to ``False`` for geometry and wave-speed ranking alone. A separately requested mesh refinement still uses its P1 pilot.
   * - ``orders``
     - ``None``
     - Integer vector in physical mesh order, or a callable returning that vector. Supplying it disables automatic degree selection. Use a callable if the mesh may change.
   * - ``protect``
     - ``None``
     - Optional callable returning one boolean per physical element. True forces the maximum degree, including for explicit maps.
   * - ``selector``
     - ``"legacy"``
     - Keep the original optical-size and residual ranking or choose ``"cost"`` for estimated squared error reduction per unit of work. The latter requires automatic orders.
   * - ``max_work_ratio``
     - ``None``
     - For ``selector="cost"``, a positive fraction up to one of the estimated uniform maximum-degree work on this mesh. Omit it to match the legacy work estimate.
   * - ``cost_profile``
     - ``None``
     - Measured compact CUDA or Metal profile for affine, native-precision 3D runs. Match the file to RK4 or LTS-AB3. Requires ``selector="cost"``.
   * - ``auto_lts_levels``
     - ``False``
     - For a calibrated LTS-AB3 run, pick the cheapest predicted time-tier limit up to ``lts_levels`` after allocating degrees.
   * - ``neighbor_weight``
     - ``None``
     - Nonnegative multiplier on mixed-order face transfers. The default is one with a profile and zero otherwise. Set one without a profile to count trace arithmetic.
   * - ``work_reference``
     - ``"legacy"``
     - Set ``"arithmetic"`` to match the original cost selector under the new prices and include its map among the candidates. Use this instead of an explicit work ratio.
   * - ``pilot_cache``
     - ``None``
     - Directory for reusable forward pilot energies across independent solves. Requires automatic orders and an enabled pilot.
   * - ``pilot_group``
     - ``None``
     - Explicit name for a representative pilot shared across different excitations. Requires a cache directory. Omit for exact reuse.
   * - ``goal``
     - ``None``
     - With ``selector="cost"``, weight the estimate for ``"receivers"``, ``"ports"``, ``"s_parameters"`` or ``"all"`` (receivers and ports).
   * - ``goal_radius``
     - ``None``
     - Positive length in metres controlling the spread of observation sensitivity. The default is twice the median longest physical element edge.
   * - ``goal_strength``
     - ``8.0``
     - Positive multiplier for the normalized observation sensitivity. The largest multiplier on the squared error estimate is one plus this value.

Both callbacks receive an array of shape ``(K, 3)`` containing mapped
element centres in metres. In a 2D model the invariant coordinate is
zero. For example, to choose the degree explicitly and protect a feed
neighbourhood in the xy plane, use

.. code-block:: python

   import numpy as np

   def order_map(xyz):
       return np.where(xyz[:, 0] < 0.04, 2, 3)

   def near_feed(xyz):
       return np.linalg.norm(xyz[:, :2] - [0.03, 0.05], axis=1) < 0.01

   policy = g.DGTDHPRefinement(orders=order_map, protect=near_feed)
   region.add(g.DGTDSolver(field_order=3, hp_refinement=policy))

The solver reserves the maximum degree on Yee contacts, virtual
guides, absorbing layers and selected boundary or port cells. The
standalone planar solver projects voltage terminal rows and their
current lifts together. An infeasible degree budget or frequency floor
raises an error. When reducing an automatic map to meet a budget, the
solver demotes lower priority cells first. The separate
``DGTDMeshRefinement.max_work_ratio`` limits estimated work per physical
second, accounting for local step levels. If this rejects a candidate
mesh, the pilot still chooses p on the last accepted mesh.
Use ``indicator="auto"`` for a joint field pilot.

On a fixed imported ``.msh`` use the p policy alone. For CAD models,
including STEP solids, a joint pilot can request a new conforming mesh.
For a scan with ``geometry_fixed=True``, the first shot determines the
mesh and order map. Protect the whole scan path or select a map from a
representative run if the first shot illuminates only part of the scene.
Keep terrain seeds fixed. A remesh can reassign heterogeneous material
bins because the cell centres move.

Choosing orders by estimated error reduction
--------------------------------------------

For a standalone model, start with a matched comparison on the same
mesh. Keep the pilot, order limits and promotion fraction identical.

.. code-block:: python

   policy = g.DGTDHPRefinement(
       selector="cost", min_order=2, refine_fraction=1 / 3,
   )
   region.add(g.DGTDSolver(field_order=6, hp_refinement=policy))

This policy first computes the legacy map including protected elements,
the wavelength floor and the DOF limit. Its predicted work sets the budget.
To set a different budget, add ``max_work_ratio=0.30`` to the hp policy.
This example then allows 30% of estimated uniform P6 work, including
mandatory cells. A very tight budget can be infeasible. The separate
mesh policy limits the growth in work, cell count and step count from
the starting mesh. A proposed remesh that cannot meet the hp work limit
is rejected. An infeasible starting mesh raises an error.

The error estimate uses the first omitted Taylor term for a smooth wave.
The phase across half the longest edge comes from ``resolve_frequency``
when supplied. Otherwise, the longest optical transit time sets a scale
of one radian. The squared term is weighted by element volume or area.
Pilot data additionally weight it by the local residual energy density
and the fraction attributed to smooth fields. A background weight of
1% of mean residual density retains some coverage outside a pulse.
A completely quiet pilot uses geometry alone. With joint remeshing,
rough cells are ranked by estimated benefit of halving h, discounted
where a degree increase offers a cheaper improvement.

The selector tries several global step limits. At each one it ranks
successive degree increases by the estimated reduction in squared error
per extra unit of work. Work counts volume derivatives, face lifts and
updates per simulated second, using local time tiers where applicable.
It recomputes the actual limiting clock of each trial map before checking
the budgets. The feasible map with the lowest estimated error wins.
The legacy map is also a candidate if it fits.

The search is greedy. Both error and work are estimates. Check a receiver
trace or the field against a reference, especially near a sharp front.
The work model omits pilot and setup time, backend padding, auxiliary
histories, host time-step rounding and device overhead. A lower estimate
can still give a slower run, particularly with expanded field storage.

GPU calibration and mixed faces
--------------------------------

To measure native RK4 kernels on the GPU you intend to use, run
the calibration driver from the repository root. Choose a quiet device
and repeat after changing hardware or the compact Maxwell kernels.

.. code-block:: console

   python -m testing.dgtd.hp_refinement.optimization.calibrate --gpu 0 --output runs/hp/device.json

The JSON profile contains timings for P1 through P6, an overhead for
each active degree, and the incremental cost of each directed trace
transfer. Inspect the accompanying validation CSV before relying on
the predicted times. Tiny batches are particularly sensitive to launch
overhead. The command above times FP64 kernels using CUDA graphs.
On Apple GPUs replace ``--gpu 0`` with ``--metal`` to measure FP32 kernels
using GPU timestamps on completed command buffers. Each profile identifies
its backend and device. Reading a profile on a CPU allows a numerical
cross-check of the selected space.

.. code-block:: python

   region.add(g.DGTDSolver(
       field_order=6, time_integrator="rk4",
       hp_refinement=g.DGTDHPRefinement(
           selector="cost", cost_profile="runs/hp/device.json",
           work_reference="arithmetic", refine_fraction=1 / 3,
           pilot_cache="runs/hp/pilots",
       ),
   ))

This setting computes the previous arithmetic-based map from the same
pilot, prices it using the measured profile and retains it as a fallback.
The selected map meets its predicted work budget without increasing the
estimated error. Check the actual timing and accuracy separately.
Use a profile only with compact-compatible physics. Leave it unset for
planar, curved, mixed-precision and coupled problems. LTS-AB3 uses a
separate profile as described below.

For a hardware-independent alternative, set ``neighbor_weight=1``
and omit the profile. The selector prices a change on both sides of
each shared face at the receiving cell's update frequency, including
different local time tiers. It can move work towards cells that match
their neighbours. The time integrator and numerical flux are unchanged.
HDF5 records ``mixed_faces``, ``legacy_mixed_faces``, ``face_work`` and
``face_work_total`` when this term is active. With a profile, work has
units of microseconds per simulated second. ``launch_work`` includes
one fixed cost per active degree at each RK stage for RK4.

Calibrated LTS-AB3
------------------

Generate the profile on the target GPU. The driver measures Maxwell
kernels, history updates and trace exchange in isolation and then
validates them on complete AB3 schedules. For Metal, replace ``--gpu 0``
with ``--metal`` in this command.

.. code-block:: console

   python -m testing.dgtd.hp_refinement.lts.calibrate_lts --gpu 0 --output runs/hp/lts.json

.. code-block:: python

   region.add(g.DGTDSolver(
       field_order=6, time_integrator="lts-ab3", lts_levels=4,
       hp_refinement=g.DGTDHPRefinement(
           selector="cost", min_order=2, refine_fraction=1 / 3,
           cost_profile="runs/hp/lts.json", work_reference="arithmetic",
           auto_lts_levels=True,
       ),
   ))

The model charges one Maxwell launch for each active degree on each
tier. History prediction and advancement run at the tier's rate.
Slow donors predict at the fast rate. Fast donors accumulate at that
rate and publish at the slow rate. The model counts a donor node only
once per receiving tier, even when several faces share that node.
Setting ``neighbor_weight=0`` disables the degree transfer increment.
Exchanges across time tiers still count.

The degree selector prices the nominal CFL schedule. It includes
new or retired launches and tier changes when repricing a candidate.
The production solver then rounds the time step to fit the requested
window and pins sources to the fine clock. With ``auto_lts_levels=True``
it compares every cap from one through ``lts_levels`` on that schedule.
It may shorten local steps when avoiding extra launches is cheaper.
The fine step, output times and degrees stay fixed. A cap of one
updates every cell on the fine clock. Equal estimates keep the larger cap.
The estimate covers steady stepping. RK startup, auxiliary physics,
the pilot, compilation and output can affect the measured runtime.

The ``hp`` HDF5 group stores ``predicted_stride``, ``history_work``,
``exchange_work`` and ``element_launch_work`` for the nominal allocation.
The array ``level_work`` gives the estimated microseconds per simulated
second for caps 1 through the configured maximum at the rounded clock.
The attributes ``selected_lts_levels`` and ``scheduled_work`` describe the
chosen cap. Inspect ``dgtd/element_time_stride`` for the actual strides.
Compare both field and probe error, especially near a point source.

Pilot reuse and observation goals
---------------------------------

Set ``pilot_cache`` to reuse a compatible forward pilot across independent
runs. The solver rebuilds the pilot mesh and operator to check compatibility,
then skips the pilot time integration on a hit. It stores energy summaries,
recomputes h marks and orders for the current objective, and starts the
production solve from zero. The pass metadata include ``pilot_cache_hit``,
``pilot_cache_same_excitation``, ``pilot_advance_seconds`` and
``pilot_saved_seconds``. A callable without a stable sample table or
an independently evolving additional Yee subgrid can bypass reuse.
Use a fresh directory after changing the pilot implementation.

Exact reuse includes the excitation. To use one representative shot
across several source positions or drives, give them the same explicit
``pilot_group`` name. Run the intended representative first. Mesh,
material, load and timing checks still apply. Validate the most distant
shots against fresh pilots because the representative may miss a feature.
With ``geometry_fixed=True`` the existing first-shot degree map remains
fixed for the scan.

To concentrate work around a measurement, enable the appropriate goal
on the DGTD region containing that measurement.

.. code-block:: python

   policy = g.DGTDHPRefinement(
       selector="cost", goal="receivers", goal_radius=0.025,
       neighbor_weight=1, pilot_cache="runs/hp/pilots",
   )

The selector forms a source from the observation rows or modal cuts
and solves the adjoint of a scalar screened diffusion model on the
cell graph. Material transmission and loss affect how sensitivity
spreads through the mesh. The resulting weight acts on both p gains
and h marks. Inspect ``goal_seed`` and ``goal_weight`` under ``hp`` and
``hp_goal_weight`` in the pilot report. The S-parameter goal uses
reference-plane support and impedance-weighted voltage sensitivities.
This approximation omits Maxwell phase, modal conversion and frequency
cancellation. Check the actual waveform or complex S-parameter against
a reference, especially near a resonance.

Higher orders in smooth regions
--------------------------------

For a wave crossing a large homogeneous region on a graded mesh, try
P5 with P6 on the largest smooth elements. To reproduce a geometry-only
selection on a mesh already known to carry a smooth field, use

.. code-block:: python

   region.add(g.DGTDSolver(
       field_order=6,
       hp_refinement=g.DGTDHPRefinement(
           min_order=5, refine_fraction=1 / 3, pilot=False,
       ),
   ))

Leave the pilot enabled if smoothness is unknown. Compare the result
with uniform P4 and P5 runs over the same physical time. Each P6
tetrahedron carries 84 nodes, compared with 56 for P5 and 35 for P4.
The local step limit also falls as the degree rises. A region full of
tiny protected elements, including PML or feed cells, can set the
cost of the entire run. Geometry still uses at most cubic maps. The
port eigenproblem supports orders up to four. Select ``element_order="auto"``
or an explicit order up to four on a P5 or P6 model.

See the :ref:`graded cavity <dgtd-hp-examples>` for the effect of
placing P6 on the largest tetrahedra.

When updating an existing source checkout, rebuild the Cython extensions
with ``python setup.py build_ext --inplace --force`` before using P5 or P6.

Storage, performance and diagnostics
-------------------------------------

Both sides of a mixed interface share the same physical geometry and
flux. Let :math:`B` interpolate a local polynomial onto the maximum-order
nodes and :math:`M` be the physical element mass matrix. The restriction

.. math::

   R = (B^T M B)^{-1} B^T M

is the mass adjoint of the inclusion. The compact planar operator is
:math:`R A B`. The expanded form projects the rate with :math:`B R`
after source and material contributions. The two forms agree for
fields in the selected polynomial space. Local stability limits are
computed after choosing degrees and before assigning time tiers.

* Standalone 2D time stepping uses a compact sparse operator and compact
  field storage. Assembly still constructs the maximum-order operator.
* Standalone native-precision CUDA and Metal runs on affine tetrahedra store the
  active fields, rates, RK residual and any AB predictors and histories
  at their local degree. Each degree uses its own reference tables. Across
  a degree change, the neighbour trace is oriented and transferred onto
  the receiving face by interpolation or mass projection. The linear
  affine flux and this projection commute. PML and incident sheets
  retain the maximum degree. Dipoles, probes and terminal rows use the
  same local space as the associated fields.
* Mapped cells, eigenmode ports, far-field surfaces, snapshots, SAR,
  radiometry and convergence monitoring use expanded tetrahedral fields.
  Native CUDA and Metal pack RK residuals and AB histories in these cases
  when there are no dynamic walls. CPU tetrahedra, coupled regions,
  mixed precision and dynamic wall histories use expanded fields.
* CPU, CUDA and Metal support the policy in single-process runs.
  :ref:`Several coupled regions <dgtd-multiple-subgrids>` share one pilot
  per pass. Distributed domain decomposition requires uniform degree.
  Allow for pilot, assembly and transfer costs when
  measuring runtime. Fewer active unknowns need not reduce elapsed time.

Geometry-only output shows provisional ``FieldOrder`` and
``OrderProtected`` cell arrays in VTKHDF. Boundary facets have order zero.
This preview skips the field pilot and any remeshing. In the solution
file inspect ``hp`` under the DGTD output group. For a standalone run use

.. code-block:: python

   import h5py

   with h5py.File("model.h5") as f:
       hp = f["dgtd/hp"]
       print(np.unique(hp["orders"][:], return_counts=True))
       print(hp.attrs["storage"], hp.attrs["dof_ratio"])

``node_offsets`` counts active nodes before each element and includes
the final total. ``priority``, ``smoothness`` and ``protected`` describe
the selection. Higher ``smoothness`` values indicate a less resolved
field. Explicit policies leave both score arrays at zero.
``final_fields`` always uses the maximum-order interpolation nodes.
``order_floor`` and ``order_ceiling`` record the allowed range.
``min_order`` and ``max_order`` are the actual extremes.

For ``selector="cost"``, compare ``predicted_work``, ``legacy_work`` and
``uniform_work`` with ``work_budget``. The ratio ``work_ratio`` uses uniform
work as its denominator. The corresponding ``predicted_error``,
``legacy_error`` and ``uniform_error`` are dimensionless ranking estimates
on this mesh. Compare them only for a common pilot and normalization.
The arrays ``legacy_orders``, ``element_work``, ``squared_error`` and
``gain_per_work`` give cell-level diagnostics. The last array estimates
the benefit of one further degree before eligibility and budget checks.
``priority`` normalizes it by the largest value. VTKHDF preview adds
``LegacyOrder`` and ``EstimatedWork``. Reused scans preserve the original
selection and record ``current_element_work``, ``current_work``,
``current_uniform_work``, ``current_work_ratio`` and ``current_over_budget``
for the new shot. A moving dipole can change the time tiers.

``active_dofs`` and ``full_dofs`` count field components. The planar
output also records sparse operator bytes and auxiliary DOFs. Where
packed CUDA histories are available, ``volume_bytes`` and
``full_volume_bytes`` compare the volume vectors with a uniform
maximum-degree allocation. These include ``history_bytes`` and
``full_history_bytes``. In compact mode ``maxwell_table_bytes`` counts
geometry, index and operator tables, including the face transfer data
reported as ``transfer_bytes``. In expanded mode ``transfer_bytes``
counts the history transfer tables. Compact AB runs also report
``tier_bytes`` for step indices and ``register_bytes`` for fine-to-coarse
integrals. These counters exclude material, absorber, monitor and
driver allocations.
A field pilot adds residuals, jump fractions and sample locations to
``mesh_refinement/pass_1`` and any subsequent passes.

.. _dgtd-examples:

Examples
========

.. contents:: In this section
   :local:
   :depth: 2

Run the ``examples.*`` commands from the directory containing ``examples/``.
Use a source checkout or create a writable copy once.

.. code-block:: console

   python -m gprMax.examples copy dgtd-work
   cd dgtd-work

Commands using ``testing/`` reproduce validation or performance studies
and require the root of a source checkout.

.. _dgtd-planar-pulse:

Measure travel time between two probes
--------------------------------------

Run this script with gprMax and Gmsh installed. It launches a line
source in air at x = 30 mm. The probes are 10 and 30 mm from the
source. Each outer absorbing layer is 10 mm deep. The infinite upper
z coordinate selects the invariant direction. TM places the electric
field along that direction.

.. code-block:: python

   from math import inf
   import gprMax as g
   import h5py
   import numpy as np

   s = g.Scene()
   s.add(g.DGTDDomain(p1=(0.080, 0.060, inf)))
   s.add(g.DomainMode("TM"))
   s.add(g.TimeWindow(time=0.85e-9))
   s.add(g.DGTDMesh(max_frequency=16e9, geometry_order=1))
   s.add(g.PMLThickness(thickness_m=0.010))
   s.add(g.Waveform(wave_type="ricker", amp=1, freq=4e9, id="pulse"))
   s.add(g.HertzianDipole(p1=(0.030, 0.030, inf),
                          polarisation="z", waveform_id="pulse"))
   for x in (0.040, 0.060):
       s.add(g.Rx(p1=(x, 0.030, inf), outputs=["Ez"]))
   g.run(scenes=[s], outputfile="planar", hide_progress_bars=True)

   with h5py.File("planar.h5", "r") as out:
       for name in ("rx1", "rx2"):
           ez = out["rxs/" + name + "/Ez"]
           peak = np.argmax(np.abs(ez[:]))
           time = ez.attrs["TimeSampleOffset"] + peak * ez.attrs["SampleInterval"]
           print(name, "time of peak |Ez| (ps)", time * 1e12)

**Check the delay.** Light in air takes about 67 ps to travel the extra
20 mm. A CPU run placed the peaks near 363 and 431 ps. Use their
difference because the pulse has a nonzero time delay. Near fields
and the changing pulse shape can shift the maxima. For a precise
velocity estimate, compare phase or correlate the traces after
isolating the direct wave.

**Check the absorbing layer.** Extend the recording after the pulse
has passed. A steadily growing field in passive air is a warning sign.
Refine the mesh through the layer and compare the late trace before
using a long record. A stable short run alone cannot verify the
absorber.

**Try TE.** Change the mode to ``"TE"``, replace ``HertzianDipole``
with ``MagneticDipole`` and replace ``Ez`` with ``Hz`` in both the
receiver and the reader. This changes the source units and polarization.
Compare delays before comparing amplitudes.

.. _dgtd-buried-cylinder:

A buried conductor beneath a soil interface
-------------------------------------------

This comparison uses a different shot from the :ref:`first A-scan
<dgtd-ascan>`. The transmitter and receiver are 100 mm apart and 40 mm
above the soil. The source launches a 1 GHz pulse. A disk in this plane
represents a cylinder extending along the invariant direction.

.. code-block:: python

    from math import inf

    import gprMax as g

    scene = g.Scene()
    scene.add(g.DomainMode(mode="TM"))
    scene.add(g.TimeWindow(time=3e-9))
    scene.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))

    dg = g.DGTDDomain(p1=(0, 0, 0), p2=(0.36, 0.36, inf))
    # Fit the cylinder with cubic edges and let a pilot choose local sizes.
    dg.add(g.DGTDMesh(max_frequency=2e9, geometry_order=3))
    dg.add(g.DGTDSolver(field_order=3, mesh_refinement=True))
    dg.add(g.PMLThickness(thickness_m=0.045))
    dg.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.18, inf), material_id="soil"))
    dg.add(g.Cylinder(p1=(0.18, 0.105, 0), p2=(0.18, 0.105, inf),
                      r=0.02, material_id="pec"))
    dg.add(g.Waveform(wave_type="ricker", amp=1, freq=1e9, id="pulse"))
    dg.add(g.HertzianDipole(p1=(0.13, 0.22, inf), polarisation="z", waveform_id="pulse"))
    dg.add(g.Rx(p1=(0.23, 0.22, inf), outputs=["Ez"]))
    scene.add(dg)
    g.run(scenes=[scene], outputfile="cylinder_tm")

For TEz change ``DomainMode`` to ``"TE"``, use a z-directed
``MagneticDipole`` and request ``Hz``. The source represents an infinite
line. Its amplitude is the transverse integral of the impressed current.
The load uses the inverse physical triangle mass and is shared between
incident elements at a common edge or vertex. Keep the drive away from
walls, material discontinuities and the PML.

.. _dgtd-cylinder-comparison:

Reproducing the cylinder comparison
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

From the directory containing ``examples/``, run the TE case and the
comparison across solvers.

.. code-block:: console

    python -m examples.dgtd.buried_cylinder.dgtd_cylinder_2d --solver subgrid --mode TE
    python -m examples.dgtd.buried_cylinder.dgtd_cylinder_2d --compare --output cylinder_2d

Append ``--gpu 0`` for CUDA or ``--metal`` for Apple Silicon.
The three Yee cells between the subgrid and lower PML allow ``"compact"``
matching. Add ``--interface-matching none`` to run the geometric control.
The comparison subtracts a separate background run for each discretization,
including the empty subgrid in the coupled control. It aligns the physical
coordinates of the Yee cell-centred Hz samples and accounts for the
magnetic half-step. For the axial electric drive the same amplitude works
on both grids. The axial magnetic Yee dipole moment is the integrated DG
strength multiplied by the invariant cell spacing.

The script extends the 3 ns demonstration to 4.6 ns and uses the ``fine``
mesh preset for the standalone reference. It keeps P3 fields, Q3 geometry
and adaptive mesh refinement. In TE the physical source and receiver
positions move by 2.5 mm along both x and y to align with the 5 mm grid's
cell centres. The comparison reports
relative L2 differences for 1 mm FDTD, 5 mm FDTD and the 5 mm Yee grid with
a P2 Q2 DGTD subgrid. The difference plots use the peak absolute reference
echo for each polarization. The analytic infinite-cylinder test in
``tests/dgtd/test_ports2d.py`` provides a separate check in free space.

.. _dgtd-moving-dipole:

Move a magnetic dipole and two probes
-------------------------------------

This example moves a magnetic dipole and a pair of probes together
through a 20 mm air-filled PEC cavity. Gmsh meshes the box once for
the scan.

.. code-block:: python

   import gprMax as g

   scene = g.Scene()
   scene.add(g.TimeWindow(time=0.5e-9))
   scene.add(g.Waveform(wave_type="ricker", amp=1.0, freq=6e9, id="pulse"))
   scene.add(g.SrcSteps((0.0011, 0, 0)))
   scene.add(g.RxSteps((0.0011, 0, 0)))
   box = g.DGTDDomain((0, 0, 0), (0.02, 0.02, 0.02))
   box.add(g.DGTDMesh(preset="coarser", max_frequency=6e9))
   box.add(g.MagneticDipole((0.007, 0.01, 0.01), "x", "pulse"))
   box.add(g.RxArray((0.012, 0.01, 0.01), (0.015, 0.01, 0.01), (0.003, 0, 0)))
   scene.add(box)
   g.run(scenes=[scene], n=3, geometry_fixed=True, outputfile="cavity")

Inspect ``cavity1.h5`` through ``cavity3.h5`` using the
:ref:`per-shot metadata <dgtd-shot-data>`. The three source positions
are 7.0, 8.1 and 9.2 mm along x.

.. _dgtd-pipe:

Locate a buried pipe
--------------------

Run from the directory containing ``examples/``. Use a fresh output
directory for each run. A single transmission gives an A-scan. Moving
both antennas along a line gives a B-scan. The 1.5 GHz pulse illuminates
a conducting pipe whose crown lies 60 mm below the soil surface.

.. code-block:: console

   python -m examples.dgtd.buried_pipe.run --single --output runs/centre
   python -m examples.dgtd.buried_pipe.run --output runs/pipe

Use ``trace.png`` to identify the positive return in the 1.65–2.40 ns gate.
The second command saves the centre trace in ``center_trace.csv`` and the
picks for all nine shots in ``picks.csv``.

.. figure:: ../../examples/dgtd/buried_pipe/results/scan.png
   :alt: Standalone triangular mesh survey with centre trace and nine-position radargram

   Standalone DGTD. The earliest gated return occurs at a midpoint of
   180 mm, directly above the pipe. Its crest arrives at 1.850 ns.

Subtract the delay to the peak of the source pulse before interpreting
the time as travel time. Compare with the :ref:`same pipe in a DGTD
subgrid <dgtd-subgrid-pipe>`. The two models use different spatial sampling
and time integration. Compare the arrival and position first. Refine
the meshes before comparing absolute amplitudes.

.. _dgtd-ground-preview:

Inspect a soil surface with water and grass
-------------------------------------------

With the DGTD dependencies and Matplotlib installed, run this command
from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.dgtd.ground.dgtd_ground --seed 42 --output ground

Open ``ground.png`` to see the actual triangle assignments written to
``ground.h5``. This short run illustrates the geometry. It has reflective
walls and a four-sample time window. For a radar trace, choose a pulse,
absorbing boundaries and a time window long enough for the return.

The example uses five material bins with volumetric water fractions of
7, 11, 15, 19 and 23 percent. These are the midpoints of equal intervals
spanning 5 to 25 percent. The Peplinski model converts texture, density and
moisture into the electrical parameters of each bin.

For this texture and density, the real part of the soil's relative
permittivity at 1 GHz rises from 6.01 in the driest bin to 16.20 in
the wettest. A pulse generally travels more slowly in the wetter
patches. The model also changes the conductivity and includes a
frequency-dependent response for water. The colours show which law
each element uses. They do not indicate the strength of a radar echo.

The following declarations build the soil in the
:ref:`ground model <dgtd-terrain>`. Keep the seed fixed when comparing
mesh settings.

.. code-block:: python

   from math import inf
   import gprMax as g

   region = g.DGTDDomain((0, 0, 0), (0.40, 0.18, inf))
   region.add(g.DGTDMesh(max_frequency=1.3e9, max_size=0.006, terrain_intervals=32))
   region.add(g.SoilPeplinski(
       id="soil", sand_fraction=0.50, clay_fraction=0.20,
       bulk_density=1.5, sand_density=2.66,
       water_fraction_lower=0.05, water_fraction_upper=0.25,
   ))
   region.add(g.FractalBox(
       id="ground", p1=(0, 0, 0), p2=(0.40, 0.10, inf), mixing_model_id="soil",
       n_materials=5, frac_dim=1.5, weighting=(1, 1, 1), seed=42,
   ))

Apply the roughness, water and grass to the upper face of the same box.

.. code-block:: python

   face = dict(p1=(0, 0.10, 0), p2=(0.40, 0.10, inf), fractal_box_id="ground")
   region.add(g.AddSurfaceRoughness(
       **face, frac_dim=1.3, weighting=(1, 1), limits=(0.082, 0.118), seed=43,
   ))
   region.add(g.AddSurfaceWater(**face, depth=0.099))
   region.add(g.AddGrass(
       **face, frac_dim=1.5, limits=(0.127, 0.152), n_blades=15, seed=44,
   ))

.. _dgtd-step-preview:

Preview a probe-fed STEP assembly
---------------------------------

Install the :ref:`STEP reader <dgtd-step>` before running these previews.

From the directory containing ``examples/``, choose a solid assembly,
sheet model or coupled TE cross-section.

.. code-block:: bash

   python -m examples.dgtd.step_assembly.dgtd_step --output patch
   python -m examples.dgtd.step_assembly.dgtd_step --sheets --output thin
   python -m examples.dgtd.step_assembly.dgtd_step --coupled --mode TE --output section

The example uses ``PROBE_FED.stp`` and ``materials.csv`` from
``gprMax/toolboxes/STEPtoVoxel/examples/patch_antenna``. Its materials are
illustrative. To build the complete antenna in a standalone air box use

.. code-block:: python

   from pathlib import Path
   import gprMax as g

   folder = Path(g.__file__).parent / "toolboxes/STEPtoVoxel/examples/patch_antenna"
   scene = g.Scene()
   scene.add(g.TimeWindow(iterations=2))
   region = g.DGTDDomain((0.020, 0.020, 0.020), (0.044, 0.044, 0.028))
   region.add(g.STEPGeometry(
       folder / "PROBE_FED.stp", folder / "materials.csv",
       origin=(0.032, 0.032, 0.024), cache_dir=".mesh-cache",
   ))
   region.add(g.DGTDMesh(max_frequency=12e9, max_size=0.002, geometry_order=2))
   region.add(g.DGTDSolver(field_order=2, time_integrator="rk4"))
   scene.add(region)
   g.run(scenes=[scene], outputfile=Path("patch"), geometry_only=True)

Open ``patch.dgtd.vtkhdf`` in ParaView to check the placement in metres.
``patch.dgtd.msh`` contains the named physical groups and placed coordinates
in millimetres. To reuse this fixed mesh with ``GmshGeometry`` use
``length_scale=1e-3`` and leave its origin at zero. Supply the material
definitions separately and use the same exterior boundary conditions.

Inspect ``patch.dgtd.step.json`` before a long run. It records the part IDs,
material priorities, bounds, marker positions, CAD area or volume by
material, element count and smallest Gmsh Jacobian determinant in SI units.
``min_det_jac_element`` is a Gmsh tag. ``limiting_cell_index`` indexes the
solver's element array from zero. These can identify different cells.
``integration_dt_s`` is the selected fine step. In a subgrid, multiply
``substeps_per_half_step`` by two to obtain the fine steps per Yee period.
Time-domain output includes ``step_assembly`` (JSON) and ``step_cache_hit``
on the ``/dgtd`` group.

.. _dgtd-impedance-cylinder:

Measure scattering from an impedance cylinder
---------------------------------------------

Illuminate a cylinder with a pulse and compare its 1.1 GHz scattering
width in metres with a cylindrical harmonic solution at five observation
angles. The analytic solution uses the same :ref:`wall impedance
<dgtd-impedance2d>` at that frequency, including the fitted frequency
dependence for copper.

.. code-block:: console

    python -m examples.dgtd.impedance_cylinder.dgtd_impedance_2d --mode TM --output cylinder_resistive
    python -m examples.dgtd.impedance_cylinder.dgtd_impedance_2d --mode TE --coupled --output cylinder_coupled
    python -m examples.dgtd.impedance_cylinder.dgtd_impedance_2d --mode TM --copper --output cylinder_copper

The first two cases use a constant 188 Ω wall. The third fits copper.
Compare the simulated and analytical widths printed for each angle.

.. _dgtd-sphere:

Measure the scattering from a conducting sphere
-----------------------------------------------

The PEC sphere driver uses an axial wave travelling along +x with electric
polarization along +z. Its 40 mm TF/SF box encloses the 32 mm diameter
sphere. A concentric 42 mm NTFF box records the scattered field for
comparison with :ref:`Mie theory <dgtd-mie-reference>`.

Run these commands from the workspace containing ``examples/``. The
solver saves the complex fields and the shared plotter compares both
principal cuts with the Mie series at 3.5 GHz.

.. code-block:: console

   python -m examples.dgtd.pec_sphere.run_dgtd --output runs/sphere
   python -m examples.dgtd.pec_sphere.plot_rcs runs/sphere/dg_p2_coarse.h5

Open ``runs/sphere/rcs.png``. Zero degrees points along the incident wave.
The last sample is backscatter. For the same sphere surrounded by a Yee
grid, see :ref:`dgtd-subgrid-plane-wave`.

.. figure:: ../../examples/dgtd/pec_sphere/figures/rcs.png
   :alt: Two cuts through the standalone sphere scattering pattern

   Standalone DGTD samples the upwind flux just outside the plane-wave
   injection surface. On the 8,083-element P2/Q2 mesh, the relative
   :math:`L^2` errors against Mie theory at 3.5 GHz were 0.182% in the
   H plane and 0.186% in the E plane.

.. _dgtd-sphere-orders:

Comparing field and geometry orders
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../testing/dgtd/pec_sphere/figures/meshes.png
   :alt: The same conducting sphere represented by three Yee grids and by three fitted DG surface meshes.

   The same geometry decision is visible on a sphere. The top row shows
   sections through occupied Yee cells. The bottom row shows the triangular
   surface of the excluded metal volume. The panels show the effect of
   changing the surface resolution. The :ref:`fixed-spacing study
   <dgtd-mie-reference>` uses these straight-sided meshes for both P1 and
   P2 fields. For scattering errors with curved elements, see
   :ref:`solver-sphere-comparison`.

From the directory containing ``examples/``, run the command below for
P2 fields on quadratic geometry with an 8 mm bulk mesh cap. It writes
``runs/pec_sphere/dg_p2_8mm.h5``. Pass ``--geometry-order 1`` with a new
``--output`` directory for a straight-sided control. To vary only the field
order, keep ``--geometry-order`` fixed for both runs.
The :download:`DGTD sphere driver <../../examples/dgtd/pec_sphere/run_dgtd.py>` sets
up the source and geometry. The :download:`sampling code <../../examples/dgtd/pec_sphere/sampling.py>`
defines both observation planes and reads the RCS in square metres.
For a DGTD subgrid inside a Yee host, see :ref:`dgtd-subgrid-plane-wave`.

.. code-block:: console

   python -m examples.dgtd.pec_sphere.run_dgtd --size-mm 8 --gpu 0

The order study in ``testing/dgtd/pec_sphere`` starts from the coarse mesh
preset and runs P1 through P4. Each run uses the default refinement pilot
and LTS-AB3 with up to four levels. Add ``--linear-controls`` for Q1 controls
and ``--no-refinement`` to hold the corner mesh fixed. Use a fresh output
directory for each study and omit ``--gpu 0`` for OpenMP.

.. code-block:: console

   python -m testing.dgtd.pec_sphere.run_orders --modes standalone --gpu 0 --output runs/pec_sphere/orders
   python -m testing.dgtd.pec_sphere.plot_orders --mode standalone --runs runs/pec_sphere/orders --output runs/pec_sphere/figures

Check ``manifest.json`` for completed cases, field and geometry orders,
the number of curved cells, local step counts, solve time and RCS error
against Mie theory. The companion study in ``testing/dgtd/subgrid_pec_sphere``
compares the same geometry choices in a Yee host.

.. figure:: ../../testing/dgtd/pec_sphere/figures/orders.png
   :alt: Angular RCS errors and local step populations for field orders one through four

   Over seven frequencies from 2 to 5 GHz, the RMS angular RCS error
   fell from 5.323% at P1/Q1 to 0.264% at P2/Q2. On the same 8,096-element
   cubic mesh, P3/Q3 gave 0.143% and P4/Q3 gave 0.056%. The right panel
   counts tetrahedra at each occupied step size.

Download the :download:`mesh counts, errors and timings <../../testing/dgtd/pec_sphere/results/orders.csv>`
and the :download:`angular RCS samples and Mie reference <../../testing/dgtd/pec_sphere/results/orders_rcs.csv>`.

.. _dgtd-line-validation:

A dipole with a line or volume feed
-----------------------------------

How much does the discrete port change antenna impedance? The same
50 mm dipole is driven first through a :ref:`regularized line
<dgtd-line-theory>` and then through a fitted cylinder. Both rods
are perfect electric conductors with 4 mm square cross sections and
a length of 23 mm. A 4 mm vacuum gap separates the rods. Both
excitations have a nominal radius of 0.5 mm. The full antenna is
referenced to 50 Ω.

Run :download:`run.py <../../examples/dgtd/dipole/run.py>` twice, then
compare the two CSV files with
:download:`plot.py <../../examples/dgtd/dipole/plot.py>`. From a source
checkout use the following commands. Omit ``--gpu`` for a CPU run.
Append ``--gpu 0`` to each simulation command to select a CUDA device.

.. code-block:: console

   python -m examples.dgtd.dipole.run line --feed line --level 0
   python -m examples.dgtd.dipole.run volume --feed volume --level 0
   python -m examples.dgtd.dipole.plot line.csv volume.csv --output dipole.png

**The discrete port.** A PEC symmetry plane through the gap at
:math:`z=0` reduces the problem to the positive half. Current is the
same in both halves. Each half has half the voltage and sees 25 Ω.
The incident Ricker pulse on the half model has amplitude 0.25 V and
centre frequency 2.5 GHz. This gives a 1 V open-circuit drive for the
full dipole.

.. literalinclude:: ../../examples/dgtd/dipole/run.py
   :language: python
   :start-at: domain.add(g.Waveform
   :end-at: domain.add(g.TransmissionLine
   :dedent: 4

For ``line`` the two points run from the symmetry plane to the PEC
contact. The regularization radius is explicit so the band cannot
change the physical feed. The support radius is 1.8 mm. For ``volume``
the Gmsh model cuts a cylinder out of the air and labels it ``feed``.
The cylinder contains the same vacuum as its surroundings. Quadratic
geometry follows its circular rim. The terminal measures the field
over that physical group.

**Read the impedance.** Transform the terminal voltage and current
at the same frequencies and times. The stored voltage is for one
half of the antenna. Use the following relations for the full dipole.

.. math::

   Z_{\rm in}(f)=2\frac{\widehat V_{\rm total}(f)}
                           {\widehat I_{\rm total}(f)},\qquad
   S_{11}(f)=\frac{Z_{\rm in}(f)-50\,\Omega}{Z_{\rm in}(f)+50\,\Omega}.

The script checks the source equation on every sample and evaluates
the DFT at 25 MHz intervals from 1 to 5 GHz, subject to the saved mesh
frequency limit. The plot uses common frequencies only. Each run uses
P2 fields, four-level LTS-AB3, a 0.25 Courant factor, 30 mm of air from
the rod to the absorber and a 12 mm PML. The record is 3.5 ns long.

**Refine both meshes.** Repeat with ``--level 1`` and ``--level 2``,
giving each output a new name. The maximum size falls from 6 to 4.75 to
3.75 mm. Local targets around the line support are 0.94, 0.70 and
0.52 mm. The cylinder uses 0.43, 0.33 and 0.25 mm at the feed to
resolve the smaller physical disk. The radius and terminal endpoints
stay fixed.

.. list-table:: Full dipole input impedance at 2.5 GHz
   :header-rows: 1
   :widths: 12 22 22 22 22

   * - Level
     - Line elements
     - Line (Ω)
     - Volume elements
     - Volume (Ω)
   * - 0
     - 14,081
     - 65.239 + j4.450
     - 14,350
     - 62.393 + j4.658
   * - 1
     - 26,415
     - 62.519 + j3.924
     - 27,021
     - 62.035 + j3.982
   * - 2
     - 52,054
     - 61.827 + j3.539
     - 52,669
     - 61.673 + j3.539

.. figure:: ../../examples/dgtd/dipole/dipole.png
   :alt: Resistance, reactance, reflection and complex reflection difference for a regularized line and a fitted cylinder.
   :align: center

   The two finest runs. The last panel plots the magnitude of the
   complex difference, retaining sensitivity to phase.

Across the 41 samples from 2 to 3 GHz, the largest relative impedance
difference between the two models fell from 5.72% on level 0 to
0.34% on level 2, using the volume feed as the denominator.
The last refinement changed the line impedance by at most 1.45%
and the volume impedance by 1.17%, each relative to its finer
result. The largest absolute difference in complex :math:`S_{11}`
between the two finest feeds was 0.00194 or less. Extending the DFT
window from 3 to 3.5 ns changed complex :math:`S_{11}` by less than
0.00018 on all six DGTD meshes.
These checks describe this antenna and band. They do not establish
an accuracy bound for other contacts. When the gap is known, a fitted
volume also resolves the local fields that the compact port smooths.

Download the level 2 :download:`line data <../../examples/dgtd/dipole/results/line.csv>`
and :download:`volume data <../../examples/dgtd/dipole/results/volume.csv>`
to reproduce the plot without solving. For a Yee comparison using the
same physical contacts, see :ref:`dgtd-dipole-yee`.

.. _dgtd-dipole-yee:

Mesh sensitivity of a voxelized cylinder
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The optional Yee check uses the native FDTD ``TransmissionLine``
with a tagged cylindrical gap and the same rods, vacuum gap, nominal
radius and 50 Ω full-antenna reference. Each run has 16 mm of air and
a 6 mm PML. The DFT uses the first 3.5 ns of a 4 ns record. For Yee
the electric voltage samples on either side of a half-step are averaged
to match the terminal current time. The PEC symmetry plane and voltage
scaling are the same as in the DGTD example.

.. list-table:: Native Yee volume port at 2.5 GHz
   :header-rows: 1
   :widths: 25 25 25 25

   * - Grid step (mm)
     - Cells
     - Resistance (Ω)
     - Reactance (Ω)
   * - 0.5
     - 866,304
     - 61.820
     - 0.086
   * - 0.25
     - 6,930,432
     - 61.507
     - 2.479
   * - 0.2
     - 13,536,000
     - 61.454
     - 3.551
   * - 1/6
     - 23,390,208
     - 61.417
     - 1.806

The grid represents the circle with whole voxels. Refining changes
which edges carry current. The resistance settled much faster than
the reactance. The last change in complex impedance reached 3.17%
over 2–3 GHz, so the finest Yee curve remains mesh sensitive. The
close reactance agreement on the 0.2 mm grid alone would overstate
the accuracy of this comparison.

The :download:`mesh study <../../examples/dgtd/dipole/results/refinement.csv>`
lists complex impedance and reflection at all 41 comparison frequencies.
Use :download:`the validation driver <../../testing/validation/dipole_feeds.py>`
from a source checkout to repeat the six DGTD and four Yee simulations.
The example README explains how to run these one at a time.

.. _dgtd-antenna:

A coax-fed monopole with a radiation pattern
--------------------------------------------

The example models a coaxial feed passing through a metal ground disk.
Its centre conductor extends 12 mm above the disk to form the monopole.
The two outputs are the reflection at the feed from 3 to 6 GHz and the
radiation pattern at 3, 4.5 and 6 GHz. Run the baseline first, then
:ref:`refine the mesh <dgtd-monopole-refinement>` and check how much
the reflection changes.

The :ref:`standard installation <installation-pypi>` includes Gmsh for
DGTD meshing on x86-64 Linux and Windows and on Intel and Apple Silicon
Macs. Run the baseline on the CPU from the directory containing
``examples/``.

.. code-block:: console

   python -m examples.dgtd.coaxial_monopole.monopole

You can also
:download:`download monopole.py <../../examples/dgtd/coaxial_monopole/monopole.py>`
and run ``python monopole.py`` in its directory. Either command writes
``monopole.h5`` to the working directory. To see the mesh before running
the time steps, use the :ref:`mesh preview <dgtd-monopole-preview>`.

Read the script from ``make_scene()``. It sets the recording time and the
outer box. ``add_monopole(domain)`` puts the conductors, source, measuring
surface and mesh settings into that box. Finally, ``g.run`` builds the
mesh and advances the fields. Within ``add_monopole``, ``region`` is the
domain passed in. All gprMax coordinates are in metres. The helper
``point(x, y, z)`` accepts drawing coordinates in millimetres measured
from the centre of the ground disk and translates them into global metres.

.. literalinclude:: ../../examples/dgtd/coaxial_monopole/monopole.py
   :language: python
   :start-at: import numpy

To inspect this run, go to :ref:`dgtd-read-monopole`. To build your own
model, first define the materials. Draw each solid or sheet and assign
its material by ID. Add the feed, the absorbing layers and the surfaces
where you want to record fields. With those features in place,
``DGTDMesh`` sets the element sizes and ``g.run`` calls Gmsh to mesh the
geometry before the time integration begins. The earlier sections on
materials and meshing use this model for their code fragments.

.. _dgtd-monopole-preview:

Check the coaxial mesh
^^^^^^^^^^^^^^^^^^^^^^

Save a :ref:`geometry preview <dgtd-first-mesh>` for Gmsh and ParaView
without advancing any fields.

.. code-block:: console

   python -m examples.dgtd.coaxial_monopole.monopole --geometry-only --output monopole_preview

Open ``monopole_preview.dgtd.vtkhdf`` in ParaView and click **Apply**.
Choose **Surface With Edges** and use **Slice** through the feed axis.
Alternatively, open ``monopole_preview.dgtd.msh`` in Gmsh.
Look for a continuous ring of vacuum elements around the pin at
the port and an opening into the air above the disk, as in the monopole
mesh figure. A closed opening or a missing ring indicates a geometry or
material assignment to fix before solving.

.. figure:: ../../images_shared/dgtd_coax_monopole_mesh.png
   :alt: Axial sections of the straight coax mesh and the finite-ground monopole mesh. Orange segments mark the reference planes.

   Sections through the physical meshes. Orange lines mark the port
   reference planes. The matched guides beyond those planes are omitted.
   In the left panel the annulus carries the wave between the two ports.
   In the right panel the annulus opens at the ground disk and the mesh
   continues into the radiation region. The white conductors contain
   no field elements.

.. _dgtd-monopole-refinement:

Refining the monopole mesh
^^^^^^^^^^^^^^^^^^^^^^^^^^

Keep ``monopole.h5`` as a reference. Build a fresh copy of the scene
and add ``DGTDMeshRefinement`` before calling ``g.run``. This keeps the
same feed, coarse mesh preset, P2 fields and 1.2 ns recording window.
Run both snippets in the directory containing ``monopole.h5``.
If you downloaded only the example file, use
``from monopole import make_scene`` instead.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import make_scene

   scene = make_scene()
   # One pilot marks the top 1% and limits estimated work to twice the baseline.
   scene.add(g.DGTDMeshRefinement(
       fraction=0.01, max_passes=1, max_work_ratio=2.0,
   ))
   g.run(scenes=[scene], outputfile="monopole_refined")

These are the defaults for one pass. A short P1 simulation ranks the
tetrahedra by the RMS divergence of the magnetic field, excluding the PML
and the auxiliary matched guide from the ranking. The top 1% guide local
sizing in Gmsh. With ``max_work_ratio=2.0``, the solver rejects a mesh
that more than doubles the element count, the number of fine steps per
second of simulated time or the estimated work. The final simulation
starts with zero fields. A geometry-only preview skips the pilot.

To run on the first CUDA device, add ``gpu=[0]`` to ``g.run`` in both
the baseline and refined runs.

Check the decision and compare the reflection at 6 GHz on both meshes.
The port stores additional frequencies for mode tracking, so select the
frequency by value and check the validity flags.

.. code-block:: python

   import h5py
   import numpy as np

   for name in ("monopole", "monopole_refined"):
       with h5py.File(name + ".h5", "r") as out:
           mesh = out["dgtd"]
           if "mesh_refinement" in mesh:
               trial = mesh["mesh_refinement/pass_1"]
               print("Pass 1", trial.attrs["reason"])
               if trial.attrs["accepted"]:
                   print("Marked", len(trial["marked_centers"]), "of", trial.attrs["eligible"])
                   print("Local target in metres", trial["targets"][0, 3])
           port = out["eigenmode_ports/port1"]
           i = np.flatnonzero(np.isclose(port["frequency"][:], 6e9)).item()
           if not (port["power_wave_valid_S"][0, i]
                   and port["coefficient_valid_S"][0, i]):
               raise ValueError(f"Invalid reflection at 6 GHz in {name}")
           s11_db = 20 * np.log10(abs(port["S"][0, i]))
           print(name, mesh.attrs["physical_tetrahedra"], out.attrs["Iterations"],
                 f"{s11_db:.3f} dB")

On an NVIDIA TITAN RTX with Gmsh 4.15.2, the pilot marked 28 of
2,800 eligible tetrahedra and set a 2 mm local size on nearby conductor
surfaces. The solver accepted this mesh. Both runs used 12,240 additional
tetrahedra in the matched guide.

.. list-table:: Matched monopole over 1.2 ns
   :header-rows: 1

   * - Mesh
     - Physical tetrahedra
     - Output samples
     - Stepping time
     - :math:`S_{11}` at 6 GHz
   * - Baseline
     - 22,118
     - 15,779
     - 304.08 s
     - −8.146 dB
   * - One pass
     - 22,076
     - 16,793
     - 294.94 s
     - −8.150 dB

Local refinement changed the mesh around the conductors. Remeshing the
whole domain gave 42 fewer physical tetrahedra, yet the smaller stable
step required 6.4% more samples. The pilot and remeshing took another
21.30 s. These timings are single runs on a shared machine.

Across the :download:`seven samples at the native port impedance <../../examples/dgtd/coaxial_monopole/results/monopole_refinement.csv>`
from 3 to 6 GHz, the largest change in reflection magnitude was
0.0041 dB at 6 GHz. This measures sensitivity to one refinement pass.
Check the radiation pattern separately if it determines your design.

To reproduce the mesh sections and CSV from a source checkout, keep
the two monopole outputs in the repository root. Run the
:ref:`through-line control <dgtd-coax-reference>` and then the
:download:`plotting script <../plots/coaxial_monopole.py>`.

.. code-block:: console

   python -m examples.dgtd.coaxial_monopole.run_dgtd --through
   python -m docs.plots.coaxial_monopole

Increase ``fraction`` to mark more of the pilot mesh or set ``target_size``
in metres to control the local size. Increase ``max_passes`` to repeat
the procedure. If a candidate exceeds ``max_work_ratio``, the solver
keeps the last accepted mesh. The ratio limits estimated work, so time
the complete run including the pilot when comparing costs. See
:ref:`dgtd-mesh-refinement` for the indicators and per-pass diagnostics.

.. _dgtd-monopole-gpu:

Run the monopole on CUDA or Metal
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following call runs the :ref:`monopole <dgtd-antenna>` on CUDA
with its default P2 solver. Use the CUDA installation described in :doc:`accelerators`.
On CPU, omit ``gpu=[0]``. To try
P3 on the same quadratic geometry, set ``geometry_order=2`` in the
existing ``DGTDMesh`` declaration and add
``domain.add(g.DGTDSolver(field_order=3))`` inside ``make_scene`` before
returning the scene.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import make_scene

   g.run(scenes=[make_scene()], outputfile="monopole_cuda", gpu=[0])

On Apple Silicon, install the :ref:`Metal extra <dgtd-domain-metal>`.
Use ``metal=True`` for a single-precision run.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import make_scene

   g.run(scenes=[make_scene()], outputfile="monopole_metal", metal=True)

.. _dgtd-results:

Antenna reflection and radiation patterns
-----------------------------------------

Start with the :ref:`monopole <dgtd-antenna>`. To inspect the archived
data before running a full model, use ``python -m examples.dgtd.coaxial_monopole.plot``
from the directory containing ``examples/``. The first calculation below
uses your own HDF5 output.

.. _dgtd-read-monopole:

Inspect the monopole output
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The run writes the port response and radiation cuts to ``monopole.h5``.
For reflection, read the complex :math:`S_{11}` at frequencies where the port
has a propagating mode and enough incident signal for a meaningful ratio.
Check both ``power_wave_valid_S`` and ``coefficient_valid_S``. For radiation, read
the two polarization components, combine their magnitudes and scale each
angular cut to its own peak.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("monopole.h5") as out:
       mesh = out["dgtd"]
       print(mesh.attrs["order"], mesh.attrs["geometry_order"], mesh.attrs["time_integrator"])
       print(mesh.attrs["tetrahedra"], mesh.attrs["curved_tetrahedra"], mesh.attrs["mesh_sha256"])
       port = out["eigenmode_ports/port1"]
       freq = port["frequency"][:]
       keep = (freq >= 3e9) & (freq <= 6e9)
       keep &= port["power_wave_valid_S"][0, :].astype(bool)
       keep &= port["coefficient_valid_S"][0, :].astype(bool)
       keep &= np.isfinite(port["S"][0, :])
       s11 = port["S"][0, :][keep]
       print(np.column_stack((freq[keep] / 1e9, 20 * np.log10(abs(s11)))))
       transform = out["ntff/box/frequency/ff"]
       cut_freq = transform["frequencies"][:]
       cut = transform["far_field/cut"]
       theta = cut["theta"][:]
       field = np.hypot(abs(cut["fields/Etheta"][:]), abs(cut["fields/Ephi"][:]))
       pattern = field / field.max(axis=1, keepdims=True)

The supplied example requests seven reflection samples and a ``pattern``
array of shape ``(3, 37)``. A CUDA run of this example with automatic
mode tracking used 22,118 physical tetrahedra and 12,240 in the matched
guide. It recorded 15,779 samples over 1.2 ns. All seven requested
frequencies passed both validity checks, with :math:`S_{11}` of −8.146 dB
at 6 GHz. The exact mesh and time step may vary with the Gmsh version.

The separate :download:`monopole benchmark <../../examples/dgtd/coaxial_monopole/run_dgtd.py>`
uses a matched coaxial feed and :ref:`mesh refinement <dgtd-monopole-refinement>`.
The accepted mesh has 22,076 physical tetrahedra and 12,240 in the matched
guide. The run recorded 16,793 samples. The near-to-far-field transform
used the upwind flux across 924 interior faces. At 6 GHz the reflection
is −8.15 dB at the numerical port impedance and −8.16 dB at 50 Ω.
The latter corresponds to 15.3% of the incident power returning to the
feed, since the reflected power fraction is :math:`|S_{11}|^2`.

If a requested frequency is missing, inspect its validity flag, the incident
pulse spectrum and the modal propagation constant in ``beta_rad_per_m``.
An evanescent mode or weak incident signal can invalidate a power ratio.
Mode tracking can add samples outside the measurement band. For example,
the 18 GHz sample in this benchmark fails the power check. All seven
requested frequencies from 3 to 6 GHz pass both masks.

To view the pattern from the arrays above, plot one curve per frequency.
Zero dB marks the strongest direction of each cut. This plot compares
pattern shape. Absolute gain requires a power normalization.

.. code-block:: python

   import matplotlib.pyplot as plt

   for f, amplitude in zip(cut_freq, pattern):
       plt.plot(theta, 20 * np.log10(np.maximum(amplitude, 1e-6)), label=f"{f/1e9:g} GHz")
   plt.xlabel("Polar angle from +z (degrees)")
   plt.ylabel("Normalized field magnitude (dB)")
   plt.ylim(-40, 1)
   plt.legend()
   plt.show()

The printed reflection uses the numerical port impedance. The archived
comparison below uses a common 50 Ω reference for all three solvers. COMSOL uses
quadratic Nédélec fields and cubic geometry. A boundary mode analysis
at 6 GHz supplies the fundamental TEM mode of the coax to its Numeric
waveguide port. The gprMax solvers compute their own port modes.
gprMax FDTD maps the same conductor dimensions to a 0.5 mm Yee grid.
The FDTD comparison drivers for the monopole, patch and horn retain
:ref:`the legacy guide declaration <legacy-virtual-waveguide>` to reproduce
the archived reference models. For a new model, use ``matched=True``
on ``EigenmodePort``.
The Yee driver uses 1–18 GHz for automatic tracking. A mode ambiguity
below 1 GHz can then be trimmed from the lower spectral guard while
retaining broadband coverage of every comparison frequency.
Across seven frequencies, the largest differences from COMSOL in
:math:`|S_{11}|` expressed in dB are 4.55 dB for FDTD and 0.065 dB for
DGTD. Each radiation cut is normalized to its own maximum. At 3, 4.5
and 6 GHz the relative :math:`L^2` errors in linear cut amplitude are
14.59%, 27.14% and 9.31% for FDTD and 0.173%, 0.257% and 0.176% for DGTD.
The :download:`mesh comparison <../../examples/dgtd/coaxial_monopole/results/summary.json>`
records three adaptive refinements at 6 GHz and checks at all three
radiation frequencies.

.. figure:: ../../examples/dgtd/coaxial_monopole/figures/monopole_s11.png
   :alt: Magnitude and unwrapped phase of monopole S11 from 3 to 6 GHz.

   Monopole :math:`S_{11}` at the 50 Ω feed plane. The seven frequencies
   are identical for COMSOL, gprMax FDTD and gprMax DGTD.

.. figure:: ../../examples/dgtd/coaxial_monopole/figures/monopole.png
   :alt: Normalized monopole patterns from COMSOL, gprMax FDTD and gprMax DGTD.

   Normalized electric-field magnitude in the :math:`\phi=0^\circ`
   plane at 3, 4.5 and 6 GHz.

Inspect the :download:`complex reflection samples <../../examples/dgtd/coaxial_monopole/results/monopole_s11.csv>`,
:download:`angular samples <../../examples/dgtd/coaxial_monopole/results/monopole_patterns.csv>`
and :download:`exported COMSOL reflection and field samples <../../examples/dgtd/coaxial_monopole/results/comsol_monopole_cut.csv>`.

.. _dgtd-microstrip:

A microstrip patch antenna on a finite substrate
------------------------------------------------

The :download:`microstrip model <../../examples/dgtd/microstrip_patch/run_dgtd.py>`
adds a lossy dielectric substrate between a finite PEC ground plane and a
rectangular PEC radiator. A coaxial probe connects to the radiator through
the substrate. COMSOL and gprMax DGTD build the antenna from the same
:download:`solid dimensions <../../examples/dgtd/microstrip_patch/geometry.json>`.
gprMax FDTD maps those dimensions to a 0.5 mm Yee grid. The feed
cross-sections show how the three solvers represent the circular bore.
All three solvers excite the fundamental coaxial mode. COMSOL uses
a Numeric waveguide port with a boundary mode analysis at 3.7 GHz.
We convert the reflected wave ratios to a common 50 Ω reference.
The pilot refined the P2/Q2 model from 42,104 to 46,877 tetrahedra,
including 5,922 curved elements. The LTS-AB3 solve used four local
step sizes over 5 ns.

To view the saved comparisons, run
``python -m examples.dgtd.microstrip_patch.plot``. Open
``figures/microstrip_patch/mesh.png`` to inspect the feed, then check
``reflection.png`` and ``patterns.png``. To regenerate the results, run
both solvers and plot their outputs. Omit ``--gpu 0`` for CPU runs.

.. code-block:: console

   python -m examples.dgtd.microstrip_patch.run_dgtd --gpu 0
   python -m examples.dgtd.microstrip_patch.run_fdtd --gpu 0
   python -m examples.dgtd.microstrip_patch.plot --runs runs/microstrip_patch

.. figure:: ../../examples/dgtd/microstrip_patch/figures/mesh.png
   :alt: Antenna plan and the COMSOL, gprMax FDTD and gprMax DGTD port cross-sections.

   The feed lies at the cross in the top view. The circles in the three
   port views mark the specified radii of the pin and shield bore.
   The COMSOL view joins the corner vertices of the cubic mesh.
   The DGTD view traces the quadratic edges of the solved mesh.

.. figure:: ../../examples/dgtd/microstrip_patch/figures/reflection.png
   :alt: Input reflection for COMSOL, gprMax FDTD and gprMax DGTD across 3 to 5.5 GHz.

   The solvers report reflection at the same feed plane and 50 Ω
   reference impedance. The lowest sampled reflection is −35.36 dB at
   3.700 GHz in COMSOL, −20.93 dB at 3.700 GHz in gprMax FDTD and
   −28.39 dB at 3.725 GHz in gprMax DGTD. Over all 23 frequencies
   the RMS difference in complex reflection from COMSOL is 0.0761
   for gprMax FDTD and 0.0972 for gprMax DGTD.

COMSOL used 145,023 tetrahedra after three refinements at 3.7 GHz.
Repeating six samples on the preceding mesh gave a maximum change
in complex :math:`S_{11}` of 0.00084 near the minimum and a change of
0.01170 at 5.5 GHz.
The :download:`mesh comparison <../../examples/dgtd/microstrip_patch/results/summary.json>`
lists each check.

.. figure:: ../../examples/dgtd/microstrip_patch/figures/patterns.png
   :alt: Principal-plane radiation patterns from all three solvers at three frequencies.

   Total far-field magnitude in the xz and yz planes. Each pair of cuts
   shares a normalization at a given frequency. At 3.75 GHz the relative
   :math:`L^2` difference from COMSOL over both cuts is 1.69% for gprMax
   FDTD and 0.45% for gprMax DGTD. The
   :download:`angular samples <../../examples/dgtd/microstrip_patch/results/patterns.csv>`
   contain eleven frequencies. The
   :download:`complex reflection samples <../../examples/dgtd/microstrip_patch/results/s11.csv>`
   include the finer sweep around resonance.

.. _dgtd-patch-2450:

Check time and mesh convergence on a 2.45 GHz patch
---------------------------------------------------

The separate :download:`2.45 GHz model <../../examples/dgtd/patch_2450/run.py>`
uses :download:`the same geometry <../../examples/dgtd/patch_2450/geometry.json>`
for a PEC patch on a lossless substrate and a copper patch on a lossy
substrate. Both use a matched coaxial feed. The model records 51 uniform
reflection samples from 1.715 to 3.185 GHz. Two additional samples allow
power normalization at exactly 2.205 and 2.695 GHz. The far field uses
the upwind trace at both frequencies and at 2.45 GHz. The volume monitor
records complex electric and magnetic fields at 2.45 GHz.

.. code-block:: console

   python -m examples.dgtd.patch_2450.run copper --gpu 0
   python -m examples.dgtd.patch_2450.run copper --passes 1 --gpu 0
   python -m examples.dgtd.patch_2450.report runs/patch_2450/copper_p1_pass0.h5 runs/patch_2450/copper_p1_pass1.h5 --output runs/mesh

In an exploratory P1/Q1 calculation the copper transient met the stopping
criteria after 11.082 ns. A longer run on the same mesh to 16.914 ns
changed complex reflection by at most 0.0000443. One accepted refinement
pass changed it by 0.0115. For PEC the corresponding mesh change was
0.0890. All sampled minima remained at 2.4206 GHz with 29.4 MHz spacing.
The time checks alone do not establish spatial convergence.

The exploratory solves used fast feed checks. On a separate subdivided
aperture the P1/Q1 squared overlap of 0.985416 fell below the full
verification threshold of 0.999. Both P2/Q2 transients with
``--order 2 --verify-feed`` passed the full feed checks at all 53
frequencies with minimum squared overlap 0.999788. The PEC case
converged in time at 13.411 ns and the copper case at 11.662 ns.

.. figure:: ../../examples/dgtd/patch_2450/figures/comparison.png
   :alt: P2/Q2 patch reflection and normalized pattern cuts with and without material losses

   At 2.4794 GHz both models reached their lowest sampled 50 Ω
   reflection, −24.35 dB for PEC and −20.22 dB for copper. This is
   two frequency intervals above the P1/Q1 minima. At 2.45 GHz the
   ratio of radiated to accepted power was 96.66% for PEC and 71.73%
   for copper. The lossless model still has a 3.34% power deficit.

See the :download:`run instructions <../../examples/dgtd/patch_2450/README.md>`
and :download:`comparison script <../../examples/dgtd/patch_2450/report.py>`
for the raw spectra, time history and validity checks.

.. _dgtd-inset-refinement:

Refine the mesh around an inset feed
------------------------------------

Compare a fine mesh with the same model after :ref:`automatic refinement
<dgtd-mesh-refinement>`. Two narrow slots flank the feed strip. Check
where the pilot adds resolution and how the local changes affect the
smallest stable time step.

.. figure:: ../../examples/dgtd/mesh_refinement/figures/pilot.png
   :alt: Inset-fed patch, pilot marks and selected open PEC edges

   The pilot found both inner ends of the feed slots. The dashed boxes
   count hits after the solve.

.. figure:: ../../examples/dgtd/mesh_refinement/figures/mesh.png
   :alt: Original and automatically refined meshes around the two slots

   In this archived example the local element count more than tripled.
   The entire mesh grew by 5.7% and the smallest step decreased from
   0.0314 to 0.0186 ps.

To repeat the comparison on CUDA, run both commands from the
directory containing ``examples/``.

.. code-block:: console

   python -m examples.dgtd.mesh_refinement.run_dgtd --gpu 0
   python -m examples.dgtd.mesh_refinement.plot --runs runs/mesh_refinement

.. _dgtd-horn:

Check a WR-90 horn
------------------

The standalone driver in ``examples/dgtd/horn/run_dgtd.py`` defines a
22.86 × 10.16 mm air-filled rectangular feed and a 30 mm linear flare ending
at a 42 × 32 mm aperture. The dominant mode propagates along +z,
with its E-plane in yz and H-plane in xz. The DGTD eigenmode port solves the aperture on its triangular mesh
and uses a matched guide for termination. These commands run the broadband 3 ns models and
store complex feed reflection from 8 to 12 GHz and full-sphere patterns at
8, 9, 10, 11 and 12 GHz. Omit ``--gpu 0`` for Cython/OpenMP.

.. code-block:: console

    python -m examples.dgtd.horn.run_dgtd --gpu 0 --output runs/horn
    python -m examples.dgtd_subgrid.horn.dgtd_horn --gpu 0 --hybrid --output horn_five_band_hybrid
    python -m examples.dgtd.horn.run_fdtd --gpu 0 --output runs/horn

On Apple Silicon, run the standalone and embedded DGTD horns with Metal.

.. code-block:: console

    python -m examples.dgtd_subgrid.horn.dgtd_horn --metal --output horn_metal
    python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --metal --output horn_hybrid_metal

The standalone and embedded models fit the PEC walls with Gmsh triangles.
The embedded model couples the DG air box to a 2 mm Yee host. The full Yee
reference uses 0.635 × 0.635 × 1 mm cells and a staircase flare. Its open
aperture at the last axial cell is 41.91 × 31.75 mm. Its legacy
``VirtualWaveguide`` clears the feed-width column behind the port.
In the DG and FEM models
the finite feed has a PEC back and exterior air behind it. These differences
matter when comparing a deep reflection minimum or a rear radiation null.

The archived Yee reference uses automatic tracking with midpoint
refinement. The solver added 16 mode solves and kept 24 propagating
anchors. All 41 reflection samples passed the coefficient and power
checks. The lowest sampled :math:`S_{11}` occurs at 8.4 GHz in all three
solvers, with −40.61 dB for FDTD, −40.20 dB for DGTD and −39.34 dB for
COMSOL.

The COMSOL RF reference uses quadratic Nédélec fields, cubic geometry
and a spherical PML. Adaptive refinement at 8.4 GHz sets the mesh for
the ten-frequency sweep. The comparison uses absolute directivity and
the common feed reference plane. See ``examples/dgtd/horn`` for the 5°
cuts, complex reflection, mesh checks and solve times.

See :ref:`dgtd-subgrid-horn` to measure radiation on the surrounding
Yee mesh. For coaxial feeds, compare the :ref:`monopole <dgtd-results>`
and :ref:`microstrip patch <dgtd-microstrip>`.

.. _dgtd-mpi-example:

Distribute a lossy slab simulation across two ranks
---------------------------------------------------

A pulsed dipole illuminates a conductive slab. With an MPI runtime and
``mpi4py`` installed, run the serial case and a :ref:`distributed solve
<dgtd-mpi>` on the same mesh.

.. code-block:: console

   python -m examples.dgtd.mpi.dgtd_mpi --output serial
   mpiexec -n 2 python -m examples.dgtd.mpi.dgtd_mpi --output sample

For two GPUs on a single node run

.. code-block:: console

   mpiexec -n 2 python -m examples.dgtd.mpi.dgtd_mpi --output sample_gpu --gpu 0 1

Compare ``rxs/rx1/Ez`` in ``serial.h5`` and ``sample.h5``. Inspect
``dgtd/mpi/element_rank`` in ``sample.h5`` to see how the two ranks
divide the tetrahedra.

.. _dgtd-hp-examples:

Compare local field orders in a pipe survey and a cavity
--------------------------------------------------------

Use :ref:`hp refinement <dgtd-hp>` to vary the polynomial degree
across a mesh. The first comparison checks the echo from a buried pipe.
The second checks field accuracy and cost in a smooth cavity mode.

.. figure:: ../../testing/dgtd/hp_refinement/ground/results/ground.png
   :alt: P2 and P3 triangles around a pipe and the background-subtracted receiver signal

   A 1.5 GHz buried-pipe experiment with a 1.60 to 2.50 ns receiver gate.
   Keeping at least P2 reduced the relative echo error from 13.93% to
   0.90% against the same P4 reference. The P2–P3 run used 11,892 active
   field unknowns. Uniform P3 used 13,680 and gave a smaller error of
   0.19%. The P3 cells around the outside cover the absorbing layer.

Reproducible cavity, scattering, antenna and ground experiments are in
``testing/dgtd/hp_refinement``. The buried-pipe figure can be regenerated
from the repository root with

.. code-block:: console

   python -m testing.dgtd.hp_refinement.ground.run --output runs/pipe --cases hp_floor
   python -m testing.dgtd.hp_refinement.ground.plot_ground runs/pipe/hp_floor_present.h5

.. figure:: ../../testing/dgtd/hp_refinement/high_order/results/high-order.png
   :alt: Field error and CUDA time for uniform and locally promoted orders on a graded cube

   In a smooth cavity mode on 1,296 tetrahedra, both mixed maps had
   508,032 field unknowns. Putting P6 on the largest third reduced the
   relative field error from 5.72 × 10⁻⁷ to 7.48 × 10⁻⁸ and took 377 RK
   steps instead of 513. Uniform P6 had lower error and used 653,184
   unknowns. The timings exclude setup and file output.

.. _dgtd-subgrid-api:
.. _dgtd-api-reference:

DGTD API reference
==================

Use this section to look up a Python command, check which grid owns it and
choose its arguments. For a first model, start with :ref:`dgtd-migration`,
then see :doc:`DGTD` or :doc:`DGTD_subgrid`. The :doc:`input_api` describes
commands shared with FDTD.

.. contents:: Commands by task
   :local:
   :depth: 1

Read the command tables
-----------------------

In a **standalone** model, use the **3D DG** or **2D DG** column. Add
one ``DGTDDomain`` to the scene. Put the time window and other run
settings on the scene. Add imported geometry directly to the domain.

In a **coupled** model, read two columns. **Yee host** covers commands
on the main scene, including ``Domain`` and each ``SubGridDGTD``. Use
**3D subgrid** or **2D subgrid** for objects inside that subgrid.
Call ``subgrid.add(...)`` to place a source or receiver on the fitted mesh.
Coordinates alone do not change which grid owns the object.

* **Yes** means the command applies to this grid. **Check** means that
  options, geometry, device support or source placement can restrict it.
* **Option** means to pass the object as an argument to another command.
  **Ignored** means that the setting has no effect on this grid. Use
  ``strict=True`` to turn ignored settings into errors.
* **No** means the solver rejects that placement. A dash means that
  the column does not apply, for example to a whole-model operation.

Select a command name for its arguments. The tables below each group
explain details specific to DGTD. The :download:`complete command map
<_includes/solver_api.csv>` also lists restrictions, accepted keywords
and signatures for all three configurations, including standalone FDTD.
Use global coordinates in metres and times in seconds unless a command
specifies other units.

What happens if I omit the mesh and solver?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For generated geometry, gprMax selects the ``normal`` mesh preset and
infers a design frequency from the model. If a measured waveform has
no known band, supply ``DGTDMesh(max_frequency=...)`` in Hz. See
:ref:`solver-units` for the role of a reference spacing. A supplied
``.msh`` file keeps its mesh.

.. list-table:: Defaults for a generated mesh in a single process
   :header-rows: 1
   :widths: 30 20 30 20

   * - Region
     - Field order
     - Time integrator
     - Courant factor
   * - ``DGTDDomain``
     - P2
     - ``lts-ab3``
     - 0.25
   * - ``SubGridDGTD``
     - P2
     - ``lts-verlet``
     - 0.75

Both use up to four levels of local time stepping and quadratic geometry at P2.
The :ref:`migration examples <solver-migration>` show where to override
these defaults. For :ref:`distributed standalone DGTD <dgtd-mpi>`,
select ``time_integrator="rk4"`` and native precision. In 3D, use
straight tetrahedra (``geometry_order=1``).

Preview a configuration
^^^^^^^^^^^^^^^^^^^^^^^

This complete example checks the mesh and field settings for an
80 mm closed cavity. The source and receiver are 40 mm apart. The
mesh targets a band up to 6 GHz. The pulse has a characteristic
frequency of 2 GHz.

.. code-block:: python

   import gprMax as g

   scene = g.Scene()
   scene.add(g.TimeWindow(time=2e-9))
   scene.add(g.PMLThickness(0))
   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=2e9, id="pulse"))

   region = g.DGTDDomain((0.08, 0.08, 0.08))
   region.add(g.DGTDMesh(max_frequency=6e9))
   region.add(g.DGTDSolver(field_order=3))
   region.add(g.HertzianDipole((0.02, 0.04, 0.04), "z", "pulse"))
   region.add(g.Rx((0.06, 0.04, 0.04), outputs=["Ez"]))
   scene.add(region)

   report = scene.validate(strict=True)
   print(report.settings["DGTDMesh"])
   print(report.settings["DGTDSolver"])

Look for ``geometry_order=3`` and ``field_order=3``. The automatic
geometry order follows the field order up to cubic. This check creates
no mesh or output files. To inspect the actual elements, run
``g.run(scenes=[scene], outputfile="cavity", geometry_only=True)``.
For a coupled preview, see the :ref:`subgrid example <solver-commands>`.

Domain, time window and run settings
------------------------------------

Create one ``Scene`` and pass it to ``run(scenes=[scene], ...)``.
The host supplies the clock in a coupled model. For a 2D calculation
set one upper coordinate to ``float("inf")`` and specify
``DomainMode("TM")`` or ``DomainMode("TE")``. A finite one-cell thickness
can select 2D on a Yee grid and still define a 3D DGTD domain.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.Scene`, Yes, Yes, Yes, —, —
   :py:obj:`.run`, Yes, Yes, Yes, —, —
   :ref:`DGTDDomain <dgtd-args-domain>`, Yes, Yes, No, No, No
   :py:obj:`.Domain`, No, No, Yes, No, No
   :ref:`SubGridDGTD <dgtd-args-subgrid>`, No, No, Yes, No, No
   :py:obj:`.DomainMode`, Yes, Yes, Yes, No, No
   :py:obj:`.Discretisation`, Check, Check, Yes, No, No
   :py:obj:`.TimeWindow`, Yes, Yes, Yes, No, No
   :py:obj:`.TimeStepStabilityFactor`, Check, Check, Yes, No, No
   :py:obj:`.Convergence`, Check, Check, No, No, No
   :py:obj:`.Title`, Yes, Yes, Yes, No, No
   :py:obj:`.OutputDir`, Yes, Yes, Yes, No, No
   :py:obj:`.OMPThreads`, Yes, Yes, Yes, No, No
   :py:obj:`.DispersiveAveraging`, Ignored, Ignored, Yes, No, No
   :py:obj:`.MagneticAveraging`, Ignored, Ignored, Yes, No, No
   :py:obj:`.SubGridHSG`, No, No, Check, No, No

In a standalone domain, ``Discretisation`` supplies a reference spacing
for dipoles, PML counts, wave vectors and current loops. It also limits
automatic element sizes. An explicit ``DGTDMesh`` or a fixed ``.msh``
file takes over mesh sizing. See :ref:`solver-units` before changing or
removing the spacing. ``SubGridHSG`` refines a Yee grid. A DGTD subgrid
alone needs no ``subgrid=True`` flag.

.. _dgtd-args-domain:

DGTDDomain
^^^^^^^^^^

Add one ``g.DGTDDomain(...)`` to the scene to use DGTD throughout the simulation.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``, ``p2``
     - Both ``None``
     - With only ``p1``, give the size from zero as in ``Domain``. With both, give lower and upper corners including PML. Negative coordinates are valid. For an imported mesh, omit both to use its extent.
   * - ``mesh``, ``solver``
     - Both ``None``
     - Optional ``DGTDMesh`` and ``DGTDSolver`` objects. Supply each here or via ``region.add(...)`` once.
   * - ``id``
     - ``"dgtd"``
     - Nonempty region name without path separators.

.. _dgtd-args-subgrid:

SubGridDGTD
^^^^^^^^^^^

Add each ``g.SubGridDGTD(...)`` to the main Yee scene. The host
supplies the grid spacing, clock and exterior absorber. See
:ref:`dgtd-multiple-subgrids` for placement and output paths.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``, ``p2``
     - Both ``None``
     - Lower and upper corners of the box on Yee grid planes. Native solids require both. An imported mesh can supply its own bounds.
   * - ``id``
     - ``"dgtd"``
     - Unique region name without path separators. Additional unnamed subgrids use ``"dgtd2"``, ``"dgtd3"`` and so on.
   * - ``mesh``, ``solver``
     - Both ``None``
     - Keyword only. Supply a ``DGTDMesh`` and a ``DGTDSolver`` here or add them to this subgrid with ``subgrid.add(...)``.
   * - ``interface_matching``
     - ``"auto"``
     - Keyword only. In vacuum ``"auto"`` tries ``"broadband"``, ``"compact"`` and ``"none"`` in that order. Use ``"auto-scan"`` for a :ref:`common profile across shots <dgtd-scan>`. Select ``"broadband-phase"`` explicitly for transmission phase correction. See :ref:`interface matching <dgtd-interface-matching>`.

In 2D the subgrid must span the invariant axis from zero to
``float("inf")``. See :ref:`dgtd-2d-coupling` for planar placement
and :ref:`dgtd-2d-interface-matching` for the profiles.

In 3D the DGTD subgrid advances the boundary electric edges and their
adjacent Yee magnetic samples on the finest DG clock. All matching profiles
support both uniform Verlet and LTS-Verlet. The tetrahedra support isotropic
or Cartesian diagonal materials, electric and magnetic conductivity, and
Debye, Lorentz or Drude electric dispersion. Use a homogeneous isotropic
exterior or :ref:`parallel grid-aligned layers <dgtd-layers>`.
For a dispersive background the material
properties and electric poles must agree across all six faces. Use
:ref:`automatic matching <dgtd-interface-matching>` or select ``"none"``.
Both keep geometric Whitney coupling for dispersive backgrounds. Add
sources and monitors to the grid that owns them. The host supplies
the exterior PML.
See :ref:`dgtd-subgrid-integrator` for the time stepper used with DG
ports, sources and impedance walls.

The host Courant factor and the subgrid's ``DGTDSolver(courant=...)``
control separate time steps. A reduced host step, for example
``scene.add(g.TimeStepStabilityFactor(f=0.5))``, makes automatic matching
select ``"none"``. See :ref:`dgtd-interface-matching` for the required
host spacing, step and clearance.

Convergence
^^^^^^^^^^^

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 23 19 58

   * - Argument
     - Default
     - Expected input
   * - ``dft_tolerance``
     - ``1e-3``
     - Maximum fractional change of a complex spectral amplitude between checkpoints. In 3D, NTFF uses the area-weighted norm of each surface-current distribution. KSIR checks each field component and its normal derivative separately.
   * - ``energy_tolerance``
     - ``1e-6``
     - Upper bound on the ratio of current field energy to its sampled peak. The integral includes physical and auxiliary guide elements and uses the instantaneous permittivity and permeability. The solver reports joules in 3D and joules per metre in 2D. Material, wall and circuit auxiliary-state energies are separate from this diagnostic.
   * - ``interval``, ``consecutive``
     - One period / ``3``
     - Positive interval in seconds between checks and number of successive passing intervals.
   * - ``min_time``
     - ``0.0``
     - Earliest time in seconds at which a qualifying interval may start. Set this to cover the propagation delay or ring-down of interest.
   * - ``frequencies``
     - Inferred
     - Frequencies in Hz for receiver and terminal traces. Eigenmode, NTFF and KSIR monitors use their own frequency lists. A model with only receivers or lumped ports must supply a list. Explicit frequencies require a receiver or recorded terminal.

Mesh, field order and CAD imports
---------------------------------

Give each region its own mesh and solver. For a standalone domain
you may also put these settings on the scene. For a coupled model,
place them on the subgrid. The Yee host ignores DGTD mesh and solver
commands added directly to the scene.

Use ``region.add(...)`` for Gmsh and STEP imports. Generated meshes support
refinement. A ``.msh`` file fixes the elements. The host can read and
write voxel data and produce a ``GeometryView``. The corresponding
DGTD preview uses ``run(geometry_only=True)`` and writes a fitted mesh.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.GeometryObjectsRead`, No, No, Yes, No, No
   :py:obj:`.GeometryView`, No, No, Yes, No, No
   :py:obj:`.GeometryObjectsWrite`, No, No, Yes, No, No
   :ref:`DGTDMesh <dgtd-args-mesh>`, Yes, Yes, Ignored, Yes, Yes
   :ref:`DGTDSolver <dgtd-args-solver>`, Check, Check, Ignored, Check, Check
   :ref:`DGTDMeshRefinement <dgtd-args-refinement>`, Check, Check, Ignored, Option, Option
   :ref:`DGTDHPRefinement <dgtd-args-hp>`, Check, Check, Ignored, Option, Option
   :ref:`DGTDSheetGap <dgtd-args-sheet>`, Check, No, No, Check, No
   :ref:`GmshGeometry <dgtd-args-gmsh>`, Check, Check, No, Check, Check
   :ref:`STEPGeometry <dgtd-args-step>`, Check, Check, No, Check, Check

.. _dgtd-args-mesh:

DGTDMesh
^^^^^^^^

Use this command for native solids, STEP assemblies or a ``.geo`` file. A ``.msh`` file already supplies the discretization. Preset sizes stay fixed when you change the field order. For an imported ``.geo`` model with its own Gmsh sizing fields, ``DGTDMesh(preset=None)`` uses the sizes in the CAD file.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 31 21 48

   * - Argument
     - Default
     - Expected input
   * - ``preset``
     - ``"normal"``
     - In increasing resolution: ``extremely_coarse``, ``extra_coarse``, ``coarser``, ``coarse``, ``normal``, ``fine``, ``finer``, ``extra_fine``, ``extremely_fine``. ``very_coarse`` and ``very_fine`` are aliases for the corresponding ``extra_`` presets.
   * - ``max_frequency``
     - Inferred
     - Highest frequency to resolve, in Hz. By default gprMax takes the maximum of eigenmode-band limits, NTFF, KSIR, SAR, radiometry and positive DGTDVolumeDFT frequencies, explicit ``Convergence`` frequencies and four times the frequency of nonzero analytical waveforms. This includes drives that reference a waveform declared in another subgrid. Impulses and user waveforms supply no band. Set this explicitly if no band is available.
   * - ``elements_per_wavelength``
     - Preset
     - Positive target number of bulk edges per material phase wavelength.
   * - ``elements_per_attenuation_length``
     - ``None``
     - Optional positive target number of bulk edges per 1/e decay length of field amplitude. The smaller of the phase and attenuation targets controls bulk spacing.
   * - ``interface_factor``
     - Preset
     - Multiplier in (0, 1] applied to the smaller adjacent bulk size at a material jump or wall.
   * - ``growth_rate``
     - Preset
     - Size-transition control, at least 1. Values closer to 1 extend the fine mesh farther from a boundary.
   * - ``curvature_points``
     - Preset
     - Integer of at least 3 giving the requested number of points per circle.
   * - ``min_size``, ``max_size``
     - Both ``None``
     - Positive lower and upper limits on the size target in metres. Geometry can still force shorter edges.
   * - ``boundary_size``
     - ``None``
     - Positive upper size target in metres at material jumps and walls.
   * - ``terrain_intervals``
     - ``8``
     - Number of roughness intervals in each active direction. Use an integer of at least 2. The moisture field uses twice this count.
   * - ``feed_refinement``
     - ``True``
     - Grade native 3D line meshes. Eligible standalone LTS-AB3 runs can also try one local mesh reduction near line supports and volume feeds. See :ref:`dgtd-feed-resolution`.
   * - ``match_yee``
     - ``False``
     - Boolean for a DGTD subgrid. Split each Cartesian face tile into two triangles on the coupling surface.
   * - ``geometry_order``
     - ``"auto"``
     - Use 1, 2 or 3 for linear, quadratic or cubic geometry. The default follows ``field_order`` up to 3 on generated meshes and preserves the order of an imported ``.msh`` file.

.. _dgtd-args-solver:

DGTDSolver
^^^^^^^^^^

Add this command when changing the polynomial representation, time update or backend.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 32 20 48

   * - Argument
     - Default
     - Expected input
   * - ``field_order``
     - ``2``
     - Integer 1–6 in standalone domains and 1–4 in Yee subgrids on CPU, CUDA and Metal. P2 uses a quadratic field in each triangle or tetrahedron.
   * - ``time_integrator``
     - ``"auto"``
     - ``"auto"`` selects ``"lts-ab3"`` in standalone domains and ``"lts-verlet"`` in DGTD subgrids. For uniform stepping, choose ``"rk4"`` or ``"ab3"`` in a standalone domain or ``"verlet"`` in a subgrid. Sources, ports, materials and walls retain the selected method.
   * - ``lts_levels``
     - ``4``
     - Integer 1–4. Limits the number of local step sizes for ``"lts-ab3"`` and ``"lts-verlet"``. One level gives uniform stepping. Other integrators ignore this setting.
   * - ``courant``
     - Integrator-dependent
     - Fraction of the DG wave step estimate, in (0, 1]. Defaults to 0.75 for either Verlet method and RK4, and 0.25 for either AB3 method. Absorber, material and AB3 damping limits may further shorten the step.
   * - ``backend``
     - ``"auto"``
     - Use the backend selected by ``g.run``. Explicit choices ``"cython"`` (alias ``"cpu"``), ``"cuda"`` and ``"metal"`` must agree with the run device. Metal defaults to single precision for :ref:`standalone domains <dgtd-domain-metal>` and :ref:`DGTD subgrids <dgtd-subgrid-metal>`.
   * - ``precision``
     - ``"native"``
     - Choose ``"mixed"`` for FP32 standalone fields with FP64 arithmetic on CPU, CUDA or hybrid Metal/OpenMP. See :ref:`dgtd-mixed-precision`.
   * - ``convergence``
     - ``None``
     - Optional ``Convergence`` policy for a standalone domain. A coupled DGTD subgrid follows its Yee host through the host time window.
   * - ``mesh_refinement``
     - ``False``
     - ``True`` runs one automatic pilot. Pass a ``DGTDMeshRefinement`` object to change the controls.
   * - ``hp_refinement``
     - ``None``
     - ``True`` or ``DGTDHPRefinement(...)`` selects local polynomial orders up to ``field_order``. See :ref:`dgtd-hp`.
   * - ``rcs_incident_floor_db``
     - ``-40``
     - Finite, nonpositive incident power threshold in dB relative to the full-band peak. Sets the default for DGTD RCS and 2D scattering width.
   * - ``receiver_trace``
     - ``"lowest"``
     - Use the lowest-numbered element at a shared trace. Choose ``"average"`` for equal weighting on homogeneous interior traces in 2D and 3D. See :ref:`dgtd-point-dipoles`.

.. _dgtd-args-refinement:

DGTDMeshRefinement
^^^^^^^^^^^^^^^^^^

For the defaults below, use ``DGTDSolver(mesh_refinement=True)``.
To customise the pilot, replace ``True`` with a ``DGTDMeshRefinement``
object. A standalone scene also accepts the object directly, as in
:ref:`dgtd-monopole-refinement`. For subgrids, use the solver argument
on each region. Multiple subgrids share one pilot run per pass.
See :ref:`dgtd-mesh-refinement`.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 25 24 51

   * - Argument
     - Default
     - Expected input
   * - ``pilot_preset``
     - ``"extremely_coarse"``
     - Any named ``DGTDMesh`` preset. The pilot uses its own sizes and keeps the production frequency and Yee matching setting.
   * - ``max_passes``
     - ``1``
     - Positive integer. Each pass runs a fresh pilot and proposes a new mesh. Extra passes include earlier local sizes. The first rejected pass ends refinement.
   * - ``pilot_duration``
     - ``None``
     - Positive seconds. Automatic sizing includes drive gates and sampled waveform tables, the frequency or modal bandwidth, and a material transit estimate. The pilot stops within its available record.
   * - ``indicator``
     - ``"auto"``
     - In 2D the default uses peak field gradients. Any indicator places marks on adjoining wall edges when present. In 3D the default uses magnetic divergence for standalone domains and field gradients for subgrids, with projection onto nearby open PEC edges or a closed PEC surface where available. Explicit ``"divergence"`` or ``"gradient"`` keeps 3D marks at cell centres.
   * - ``fraction``
     - ``0.01``
     - Fraction of eligible pilot cells to select, in (0, 1]. A uniform derivative score produces no marks.
   * - ``target_size``
     - ``None``
     - Positive local size in metres. In 2D the first automatic target is :math:`0.7\sqrt{2A}` for the nearest original triangle of area :math:`A`. In 3D it is 40% of the wall target in a standalone domain and 60% in a subgrid. Subsequent automatic targets shrink by 20% per pass. The ``min_size`` floor still applies.
   * - ``max_work_ratio``
     - ``2.0``
     - Factor of at least one. Limits the candidate's element count, inverse fine step and estimated DG element updates per simulated second relative to the original mesh. Each limit applies separately. The estimate accounts for local strides. Meshing, pilot cost and actual elapsed time are outside this estimate.

.. _dgtd-args-hp:

DGTDHPRefinement
^^^^^^^^^^^^^^^^

Pass ``DGTDHPRefinement(...)`` as ``DGTDSolver(hp_refinement=...)``.
On standalone models a scene-level policy is also valid. The upper
degree comes from ``field_order``. Use ``min_order`` for the lower bound
and ``orders`` for an explicit map. CPU, CUDA and Metal support this policy
in single-process runs.
See :ref:`all arguments and defaults <dgtd-hp-settings>` and
:ref:`dgtd-hp` for the selection method.

.. _dgtd-args-sheet:

DGTDSheetGap
^^^^^^^^^^^^

Add a current sheet to a 3D ``DGTDDomain`` or ``SubGridDGTD``.
Place the entire sheet inside one lossless isotropic medium. Native CAD
fits the sheet automatically. An imported mesh must already contain
matching triangles with a physical tetrahedron on each side.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 31 21 48

   * - Argument
     - Default
     - Meaning
   * - ``p1``, ``p2``
     - Required
     - Opposite corners in metres. Exactly one coordinate must be constant.
   * - ``tag``
     - Required
     - Unique name for the sheet. Pass this name to the terminal as ``gap``.

.. code-block:: python

   region.add(g.DGTDSheetGap((0.005, 0.006, 0.004), (0.007, 0.006, 0.008), tag="feed"))
   region.add(g.TransmissionLine(gap="feed", polarisation="z", resistance=50, waveform_id="pulse"))

Here the polarisation selects the 4 mm current path. The other in-plane
dimension gives a 2 mm width. Reversing the corners leaves the sheet
unchanged. Use the drive amplitude to reverse the current. The same
sheet can be used with ``VoltageSource`` or ``NetworkTerminal``.
For a switched voltage drive with a stop time on standalone DGTD, use
positive series resistance. See :ref:`dgtd-lumped-examples`.

.. _dgtd-args-gmsh:

GmshGeometry
^^^^^^^^^^^^

Import the complete field volume from CAD or a saved mesh. Use ``global_point = origin + length_scale * cad_point`` for each node. The MSH preview retains the file’s local coordinates and CAD units. Reimport it with the same scale and origin to reproduce its placement. VTKHDF previews and HDF5 results use global metres.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``path``
     - Required
     - Path to a ``.geo`` model with physical groups or a ``.msh`` file containing labelled tetrahedra and triangles in 3D or triangles and lines in 2D. Use uniform linear, quadratic or cubic order.
   * - ``materials``
     - ``{}``
     - Map a physical volume name in 3D or a surface name in 2D to one material ID or a sequence of three IDs along x, y and z. An unmapped name is its own material ID.
   * - ``boundaries``
     - ``{}``
     - Mapping from physical surface names in 3D or curve names in 2D to wall or interface IDs, such as ``pec``, ``pmc``, ``yee``, ``interface`` or a declared surface-impedance ID.
   * - ``length_scale``
     - ``1.0``
     - Positive metres per CAD unit. Use ``1e-3`` for a drawing in millimetres.
   * - ``origin``
     - ``(0, 0, 0)``
     - Three finite global coordinates in metres. They locate the file’s local zero, which may lie anywhere relative to the mesh.

.. _dgtd-args-step:

STEPGeometry
^^^^^^^^^^^^

Supply both DG bounding corners. Use ``STEPGeometry.inspect(path)`` to list
the occurrence names and markers before assigning materials. See
:ref:`dgtd-step` for the antenna example, placement and preview files.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``path``
     - Required
     - A STEP assembly file.
   * - ``materials``
     - Required
     - An assignment CSV or a dictionary mapping every occurrence to a material ID or ``None`` for exclusion.
   * - ``origin``
     - ``(0, 0, 0)``
     - Global position of the CAD origin in metres.
   * - ``rotate_deg``
     - ``(0, 0, 0)``
     - Rotations in degrees around x, y and z before translating the assembly.
   * - ``rotate_about``
     - ``"origin"``
     - Rotate about the CAD origin or choose ``"bbox"`` to rotate about the bounding box centre.
   * - ``rotate_order``
     - ``"xyz"``
     - Apply the rotations in this order before translation. Supply each of x, y and z exactly once.
   * - ``section``
     - ``None``
     - Required for 2D only. Global coordinate in metres along the invariant axis.
   * - ``sheet_faces``
     - ``{}``
     - Optional mapping from metal part names to one planar extremal face per part, such as ``"z-"``.
   * - ``cache_dir``
     - ``None``
     - Optional directory for reusing generated meshes.

Absorbing and symmetry boundaries
---------------------------------

Set the exterior absorber on the standalone domain's scene or on
the Yee host. A DGTD subgrid exchanges fields with the host at its boundary.
It can define a named PML profile for a matched port. DGTD uses
Cartesian UPML with one term per profile, zero alpha and unit kappa.
A standalone 3D domain can have one PEC or PMC symmetry face per axis.
The PML thickness on a symmetry face is zero.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.PMLThickness`, Yes, Yes, Yes, No, No
   :py:obj:`.PMLFormulation`, Check, Check, Check, Check, Check
   :py:obj:`.PMLCFS`, Check, Check, Check, Check, Check
   :py:obj:`.PMLProps`, Check, Check, Check, No, No
   :py:obj:`.PMLSlab`, Check, Check, Check, No, No
   :py:obj:`.SymmetryBoundary`, Check, No, Check, No, No

PMLThickness
^^^^^^^^^^^^

For a standalone DGTD domain this declares Cartesian UPML inside the
meshed box. In 2D the PML covers only the active directions.
For a DGTD subgrid, declare the exterior PML on the Yee host and leave
at least one clear Yee cell between the PML and the subgrid.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``thickness_m``
     - One thickness form required
     - Physical thickness in metres, scalar or six values in (x−, y−, z−, x+, y+, z+) order. Use zero for a side without absorption.
   * - ``thickness``
     - Alternative to ``thickness_m``
     - Nonnegative integer or six integers in the same order. With ``Discretisation`` each count uses the spacing along the face normal. Without that reference, each count uses the median DG mesh edge length.

PMLProps
^^^^^^^^

Existing scripts can specify the standalone absorber with this count-based command. Use ``PMLThickness(thickness_m=...)`` to keep physical thickness fixed during mesh refinement.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``thickness``
     - Optional
     - One nonnegative integer count shared by all six sides.
   * - ``x0``, ``y0``, ``z0``, ``xmax``, ``ymax``, ``zmax``
     - Alternative to ``thickness``
     - Supply all six counts to set the sides independently.
   * - ``formulation``
     - ``None``
     - Leave unset for the native Cartesian UPML.

Materials and impedance surfaces
--------------------------------

Assign the material before adding a shape that uses its ID. In a
coupled model keep the background consistent across the interface.
See :ref:`dgtd-subgrid-media` for dispersive materials and layers.
The mixing models below provide the material bins for ``FractalBox``.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.Material`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.MaterialFromDatabase`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.MaterialDensity`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.AddDebyeDispersion`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.AddLorentzDispersion`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.AddDrudeDispersion`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.SurfaceImpedance`, Check, Check, Check, Check, Check
   :py:obj:`.MaterialList`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.MaterialRange`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.MaterialCrim`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.SoilPeplinski`, Yes, Yes, Yes, Yes, Yes

.. _dgtd-args-material:

Material
^^^^^^^^

A material ID defines one scalar constitutive law. Assign one ID to an isotropic region or choose an ID for each Cartesian axis of a diagonal medium.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``id``
     - Required
     - Material name used by geometry or an imported volume mapping.
   * - ``er``, ``mr``
     - Required
     - Positive relative permittivity and permeability.
   * - ``se``, ``sm``
     - Required
     - Finite nonnegative electric conductivity (S/m) and magnetic conductivity (Ω/m).

Electric dispersion
^^^^^^^^^^^^^^^^^^^

Add poles to a previously declared material ID. In every command, ``material_ids`` lists the material names to update, ``poles`` gives the number of poles and each parameter list contains one value per pole. These inputs are shared with FDTD.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 30 35 35

   * - Command
     - Pole arguments
     - Units and interpretation
   * - ``AddDebyeDispersion``
     - ``er_delta``, ``tau``
     - Relative permittivity increment and relaxation time (s).
   * - ``AddLorentzDispersion``
     - ``er_delta``, ``omega``, ``delta``
     - Relative permittivity increment, resonance frequency (Hz) and damping rate (1/s).
   * - ``AddDrudeDispersion``
     - ``omega``, ``alpha``
     - Plasma frequency (Hz) and collision rate (1/s).

MaterialFromDatabase
^^^^^^^^^^^^^^^^^^^^

Use a database entry whose resolved bulk properties satisfy the DG material law above.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``database``, ``material``
     - Required
     - Database name or local database path and the material entry key.
   * - ``id``
     - Entry name
     - Optional local material ID used for geometry assignments.

SurfaceImpedance
^^^^^^^^^^^^^^^^

Assign the law to an opaque conductor or sheet by its ID. Imported meshes apply the same law through the physical surface mapping. See :doc:`impedance_surfaces` for the fitting options.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 30 21 49

   * - Argument
     - Default
     - Expected input
   * - ``id``
     - Required
     - Boundary-law identifier.
   * - ``resistance``, ``preset``, ``conductivity``
     - Supply one
     - Constant surface resistance in ohms, a metal preset such as ``"copper"``, or bulk conductivity in S/m for a fitted metal law.
   * - ``fit_frequency_range``
     - For a metal fit
     - Pair of positive frequencies in Hz covering the operating band.
   * - ``fit_order``, ``fit_tolerance``, ``plot_fit``
     - ``"auto"`` / ``0.002`` / ``False``
     - Order and error tolerance for the rational fit, and a boolean to plot it.

Shapes and terrain
------------------

For a disk in 2D use a cylinder along the invariant axis. A sphere
represents a 3D object. In 3D the DGTD mesh resolves the physical radius
of a ``ThinWire``. A single Yee edge has no equivalent surface on the
unstructured mesh.

For roughness, water or grass, modify one complete face of a
``FractalBox``. See :ref:`dgtd-terrain` for the seed, surface heights
and mesh resolution.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.Box`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.Cylinder`, Yes, Check, Yes, Yes, Check
   :py:obj:`.CylindricalSector`, Yes, Check, Yes, Yes, Check
   :py:obj:`.Ellipsoid`, Yes, Check, Yes, Yes, Check
   :py:obj:`.Sphere`, Yes, No, Yes, Yes, No
   :py:obj:`.Cone`, Yes, No, Yes, Yes, No
   :py:obj:`.Helix`, Yes, No, Yes, Yes, No
   :py:obj:`.ThinWire`, Check, No, Check, Check, No
   :py:obj:`.Plate`, Check, Check, Yes, Check, Check
   :py:obj:`.Triangle`, Yes, Check, Yes, Yes, Check
   :py:obj:`.Edge`, No, No, Yes, No, No
   :py:obj:`.MagneticEdge`, No, No, Yes, No, No
   :py:obj:`.FractalBox`, Check, Check, Yes, Check, Check
   :py:obj:`.AddSurfaceRoughness`, Check, Check, Yes, Check, Check
   :py:obj:`.AddSurfaceWater`, Check, Check, Yes, Check, Check
   :py:obj:`.AddGrass`, Check, Check, Yes, Check, Check

Native geometry objects
^^^^^^^^^^^^^^^^^^^^^^^

These constructors use the same physical dimensions as their FDTD counterparts. DGTD builds their boundaries in Gmsh. For bulk solids, supply ``material_id`` or pass three scalar material IDs in x, y and z order with ``material_ids``. Sheets take one wall ID. All coordinates and radii below are in metres. For overlapping solids, later additions take precedence.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 24 46 30

   * - Object
     - Arguments
     - Interpretation
   * - ``Box``
     - ``p1``, ``p2``, ``material_id``
     - Opposite corners.
   * - ``Cylinder``
     - ``p1``, ``p2``, ``r``, ``material_id``
     - End centres and radius.
   * - ``Cone``
     - ``p1``, ``p2``, ``r1``, ``r2``, ``material_id``
     - End centres and end radii.
   * - ``Sphere``
     - ``p1``, ``r``, ``material_id``
     - Centre and radius.
   * - ``Ellipsoid``
     - ``p1``, ``xr``, ``yr``, ``zr``, ``material_id``
     - Centre and three semiaxes.
   * - ``CylindricalSector``
     - ``normal``, ``ctr1``, ``ctr2``, ``extent1``, ``extent2``, ``r``, ``start``, ``end``, ``material_id``
     - Axis, transverse centre, axial limits, radius, starting angle and angular sweep in degrees.
   * - ``Helix``
     - ``p1``, ``p2``, ``coil_radius``, ``wire_radius``, ``pitch``, ``turns``, ``handedness``, ``material_id``
     - Axis direction from p1 to p2. Handedness is ``"r"`` or ``"l"``.
   * - ``ThinWire``
     - ``p1``, ``p2``, ``radius``
     - PEC cylinder with a resolved physical radius.
   * - ``Plate``
     - ``p1``, ``p2``, ``material_id``
     - Opposite corners of an axis-aligned sheet.
   * - ``Triangle``
     - ``p1``, ``p2``, ``p3``, ``thickness``, ``material_id``
     - Three corners and extrusion thickness. Zero thickness gives a sheet.

Sources, transmission lines and network ports
---------------------------------------------

Choose a waveform and reference it by ID. For a measured pulse,
supply sample times in seconds. See :ref:`dgtd-point-dipoles` for
electric and magnetic dipole units. A dipole inside a subgrid uses the
native DGTD moment even when the host has a reference spacing.
A 3D magnetic frill can drive a standalone domain or the Yee host.
For an excitation inside a subgrid, see :ref:`dgtd-voltage-feed` and
:ref:`dgtd-network-feed`.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.Waveform`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.ExcitationFile`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.HertzianDipole`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.MagneticDipole`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.VoltageSource`, Check, Check, Check, Check, Check
   :py:obj:`.TransmissionLine`, Check, No, Check, Check, No
   :py:obj:`.MagneticFrillSource`, Check, No, Check, No, No
   :py:obj:`.DiscretePlaneWaveAngles`, Check, Check, Check, Check, Check
   :py:obj:`.DiscretePlaneWaveAxial`, Check, Check, Check, Check, Check
   :py:obj:`.DiscretePlaneWaveVector`, Check, Check, Check, Check, Check
   :py:obj:`.RationalNetwork`, Check, No, Check, Check, No
   :py:obj:`.NetworkTerminal`, Check, No, Check, Check, No
   :py:obj:`.NetworkExcitation`, Check, No, Check, Check, No
   :py:obj:`.NetworkPort`, Check, No, Check, Check, No

DiscretePlaneWaveAngles, DiscretePlaneWaveVector and DiscretePlaneWaveAxial
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 24 19 57

   * - Argument
     - Default
     - Expected input
   * - ``p1``, ``p2``
     - Required
     - Lower and upper corners of the interior TF/SF box, in global metres.
   * - ``theta``, ``phi``
     - Angles source
     - Polar angle from +z and azimuth from +x toward +y, in degrees. The DG source uses the specified angles directly.
   * - ``m_vec``
     - Vector source
     - Three signed integers specifying a nonzero wave normal. With scene ``Discretisation``, standalone DGTD and Yee both normalize ``(mx/dx, my/dy, mz/dz)``. A native DG mesh without reference spacing and a DGTD subgrid normalize ``(mx, my, mz)`` directly.
   * - ``axis``
     - Axial source
     - ``"x"``, ``"y"`` or ``"z"`` for propagation in the positive axis direction.
   * - ``psi``
     - Required
     - Polarization angle in degrees with the Yee convention. For propagation along +x, 0 gives electric polarization along −y and 90 gives +z.
   * - ``waveform_id``
     - Required
     - ID of the incident electric waveform in V/m.
   * - ``material_id``
     - ``"free_space"``
     - Background on the two sides of each injection face for the angles and vector sources. The axial source reads the background from the mesh.
   * - ``start``, ``stop``
     - Full record
     - Optional start and stop times in seconds at the upstream corner. Supply both together.

The DG source precomputes the waveform history. It uses continuous
propagation angles and requires no auxiliary one-dimensional grid or
termination settings.

For example, ``m_vec=(1, 1, 0)`` and reference spacings of 1, 2 and
3 mm give an azimuth of 26.565 degrees in both solvers. The same vector
on a native DG mesh without reference spacing gives 45 degrees.
Use ``DiscretePlaneWaveAngles`` to specify incidence independently of the
grid spacing. A DG ``PlaneWaveStudy`` records the resolved polar angle
and azimuth in degrees under ``actual_angles`` for each case.

VoltageSource
^^^^^^^^^^^^^

Choose a named region, two endpoints or a single point as described in
:ref:`dgtd-terminal-geometry`. The same rules apply to ``TransmissionLine``
and ``NetworkTerminal`` in 3D. Point and endpoint placements use a
:ref:`finite-radius line <dgtd-line-theory>`.
A single point centres a line of length 1/10 of the design free-space
wavelength. Two endpoints set the length explicitly. In 2D, only
``VoltageSource`` is available.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``
     - Unless ``gap`` is set
     - Global metres. With no ``p2``, the centre of a 3D line or a point selecting a 2D triangle.
   * - ``p2``
     - ``None``
     - Keyword-only second endpoint in metres. The segment must follow one axis. Omit in TM.
   * - ``radius``
     - ``"auto"``
     - Keyword-only. Positive line radius in metres or automatic sizing. Omit for a named gap or a 2D source.
   * - ``polarisation``
     - Inferred for a segment
     - Electric field direction (``x``, ``y`` or ``z``). Required for a point or named region.
   * - ``waveform_id``
     - Required
     - ID of a waveform declared for the region.
   * - ``gap``
     - ``None``
     - Name of the physical mesh group. DGTD averages over this group and warns if it overrides either endpoint.
   * - ``start``, ``stop``
     - Both ``None``
     - Optional drive interval in seconds. Supply both, with ``0 <= start < stop``.
   * - ``resistance``
     - Required
     - Series resistance in ohms. Zero imposes a hard voltage constraint during the active drive interval.
   * - ``id``
     - Automatic
     - Optional output port ID.
   * - ``reference_impedance``
     - ``50`` Ω for a hard source
     - Positive reporting impedance for a zero-resistance source. A finite-resistance source uses its series resistance.
   * - ``spectrum_limit``
     - ``10``
     - Resolution threshold in elements per wavelength for reporting the spectrum, or ``"nyquist"``.

TransmissionLine
^^^^^^^^^^^^^^^^

The DG line loads the gap with a matched semi-infinite line and records its incident and total voltage and current.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``
     - Unless ``gap`` is set
     - Global metres. With no ``p2``, the centre of a 3D line or a point selecting a 2D triangle.
   * - ``p2``
     - ``None``
     - Keyword-only second endpoint in metres. The segment must follow one axis. Omit in TM.
   * - ``radius``
     - ``"auto"``
     - Keyword-only. Positive line radius in metres or automatic sizing. Omit for a named gap or a 2D source.
   * - ``polarisation``
     - Inferred for a segment
     - Electric field direction (``x``, ``y`` or ``z``). Required for a point or named region.
   * - ``waveform_id``
     - Required
     - ID of a waveform declared for the region.
   * - ``gap``
     - ``None``
     - Name of the physical mesh group. DGTD averages over this group and warns if it overrides either endpoint.
   * - ``start``, ``stop``
     - Both ``None``
     - Optional drive interval in seconds. Supply both, with ``0 <= start < stop``.
   * - ``resistance``
     - Required
     - Positive characteristic resistance in ohms.
   * - ``spectrum_limit``
     - ``10.0``
     - Minimum samples per shortest wavelength. Use ``"nyquist"`` to retain the full spectrum and its mesh validity mask.

Rational network loads
^^^^^^^^^^^^^^^^^^^^^^

See :ref:`dgtd-network-feed` for a driven parallel RC circuit.
A named gap uses the volume-averaged electric field. A line reports
the physical terminal voltage including any series compensation.
The network pole currents advance with the electromagnetic fields.
Standalone AB3 uses the same interval prediction for the circuit and
the fields. A subgrid solves the load and the material response at the
electric midpoint. A hard constraint or a network must have a voltage
independent of the other loads. Keep these gaps separate for the same
polarisation. Finite resistive branches can share a named volume. Line supports
may touch at an end face. Their interiors must be separate.
For capacitive networks, use a generator voltage continuous across the
start and stop of its drive window. The current calculation uses the
waveform derivative within that interval.
Under ``ports/feed``, ``Inetwork`` is positive into the circuit. The wave
decomposition and ``Zin`` use the opposite current direction, into the antenna.
Voltage and current are sampled at the same time. Use ``valid_S11`` to
select frequencies for a reflection plot.
For both lumped and network ports, ``mesh_valid`` checks the minimum
number of polynomial intervals per wavelength across all materials.
For field degree :math:`p`, wavelength :math:`\lambda` and element
length :math:`\ell`, this count is :math:`p\lambda/\ell`. An affine
cell uses its longest edge. On curved cells, the solver bounds the
stretch of the geometry map along the six reference edge directions
throughout the cell. It uses the largest norm of the Bernstein
coefficients of those directional derivatives. This accounts for
variations between the corners, including a curved face with straight
edges. The wavelength estimate includes directional permittivity,
permeability, conductivity and dispersion at each frequency. Requesting
the full Nyquist spectrum retains the mesh validity mask.

.. list-table::
   :class: api-parameters
   :header-rows: 1

   * - Command
     - Required arguments
     - Optional arguments and defaults
   * - ``RationalNetwork``
     - ``id``
     - ``conductance=0`` in S, ``capacitance=0`` in F, ``poles=()`` in 1/s, ``residues=()`` in S/s, ``allow_active=False``. Supply explicit conjugate pairs for complex terms.
   * - ``NetworkTerminal``
     - ``network_id``, ``id``, :ref:`placement <dgtd-terminal-geometry>`
     - Use ``gap`` with ``polarisation``, ``p1`` with ``p2``, or ``p1`` with ``polarisation``. For a line, ``radius="auto"`` or a positive radius in metres. A named group overrides both points and defines its own cross section.
   * - ``NetworkExcitation``
     - ``terminal_id``, ``waveform_id``
     - ``start=None``, ``stop=None`` use the full run. Supply times in seconds for a gated drive.
   * - ``NetworkPort``
     - ``terminal_id``
     - ``reference_impedance=50`` Ω, ``spectrum_limit=10`` elements per wavelength. Use ``"nyquist"`` to retain all frequency bins with validity masks.

Eigenmode ports and drives
--------------------------

Keep the band, ports and excitations on the grid containing the
aperture. Use ``EigenmodePort(matched=True, ...)`` or pass a settings
dictionary for a matched guide. The legacy ``VirtualWaveguide``
declaration belongs to Yee models. Put ``EigenmodeTrackingConfig``
in the port's ``tracking_config`` argument. Check the preview for
ignored tracking options. See :ref:`dgtd-eigenmode-port` for a feed
and :ref:`dgtd-open-verification` for an open aperture.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.EigenmodeBand`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.EigenmodePort`, Check, Check, Check, Check, Check
   :py:obj:`.VirtualWaveguide`, No, No, Check, No, No
   :py:obj:`.EigenmodeExcitation`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.EigenmodeFieldOutput`, Check, Check, Check, Check, Check
   :ref:`EigenmodeTrackingConfig <eigenmode-tracking-controls>`, Option, Option, Option, Option, Option

EigenmodePort
^^^^^^^^^^^^^

Place the port on a conformal cut and point it into the device. With
``matched=True`` the cut can coincide with a material change. DGTD builds
the terminated guide from the device side. Use ``matched=False`` for an
internal measurement plane in a continuing physical feed.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 28 21 51

   * - Argument
     - Default
     - Expected input
   * - ``port``
     - Required
     - Unique positive integer port number.
   * - ``p1``, ``p2``
     - Required
     - Opposite corners of the axis-aligned port aperture in global metres. One coordinate is equal at both corners.
   * - ``direction``
     - Required
     - ``"+"`` or ``"-"`` along the aperture-normal coordinate, pointing into the device.
   * - ``modes``
     - Required
     - Positive integer N for modes 1 through N, or an increasing tuple of distinct mode indices.
   * - ``mode_solver``
     - ``"cpu"``
     - Choose ``"cuda"`` or ``"metal"`` for :ref:`GPU aperture solves <dgtd-cuda-modes>` on 2D line and 3D vector ports. This setting is independent of the time stepper.
   * - ``element_order``
     - ``"auto"``
     - Use the smaller of two and the field order. Choose ``"match"`` for P1 to P4 or an integer up to the smaller of four and the field order.
   * - ``symmetry``
     - ``"auto"``
     - Detect finite planar symmetry. Require ``"C1"``, ``"Cs"``, ``"Cn"`` or ``"Cnv"`` (replace n by an integer ≥ 2), or use ``None`` to disable symmetry-assisted pairing.
   * - ``matched``
     - Off
     - ``True`` attaches a matched guide. A dictionary such as ``{"length_cells": 40}`` customizes it. ``False`` keeps the physical feed. Use a physical feed for an open aperture.
   * - ``launch_offset``
     - 0
     - Optional nonnegative separation in metres toward the feed with matching off. A matched guide sets its own offset.
   * - ``anchors``
     - ``"auto"``
     - One frequency in Hz fixes the launch profile. For multiple anchors, the combined anchors and measurement bins must cover the significant drive spectrum. The solver retains every measurement bin in either case.
   * - ``tracking_config``
     - ``None``
     - A mapping or ``EigenmodeTrackingConfig``. Both 2D and 3D use ``residual_tolerance``, ``extra_candidates``, ``tracking_overlap``, ``assignment_margin``, ``unmatched_cost``, ``midpoint_refinement``, ``midpoint_tolerance``, ``max_depth``, ``min_relative_step`` and ``max_solves``. Vector ports also use ``cluster_gap`` and ``subspace_margin``. For :ref:`full verification <dgtd-open-verification>`, set ``verification_overlap``, ``beta_drift_tolerance`` and ``edge_fraction_max``.
   * - ``tracking``, ``verification``
     - ``"auto"``, ``"fast"``
     - Automatic tracking on the modal FEM mesh. Choose ``verification="full"`` to compare against a refined aperture. See :ref:`dgtd-open-verification`.
   * - ``open_aperture``
     - ``False``
     - Use an interior window and require full verification, including 25% and 50% wider windows. The domain supplies the termination.
   * - ``degenerate``
     - ``None``
     - Optional tuple of indices, or disjoint tuples, requiring repeated roots or a verified symmetry pair. Include each index in ``modes``.
   * - ``mode_polarizations``
     - ``None``
     - A global transverse axis or real three-vector for a Cnv E1 doublet or a repeated Cn pair with m = ±1, n ≥ 3 and independent transverse electric moments. The positive port normal crossed with this direction gives its partner.
   * - ``plot_fields``
     - ``False``
     - Write a transverse electric and magnetic field plot per mode at the central solved sample. DGTD subgrids include the subgrid ID in the plot name, for example ``run_feed_Port1_Mode1.png``.

EigenmodeFieldOutput
^^^^^^^^^^^^^^^^^^^^

Export the positive-normal Cartesian field basis of each selected numerical port on its triangular or line mesh.

.. list-table::
   :class: api-parameters
   :header-rows: 1

   * - Argument
     - Default
     - Expected input
   * - ``filename``
     - ``"port_modes"``
     - Basename for ``<filename>.modes.h5`` in the output directory. Use a unique basename across the Yee host and all DGTD subgrids in a scene.
   * - ``ports``
     - All prepared ports
     - Sequence of distinct positive port numbers.

Matched guide options
^^^^^^^^^^^^^^^^^^^^^

Set ``matched=True`` on ``EigenmodePort`` or pass a dictionary of the
settings below. Omitted keys use their defaults. The port number and
direction belong to the enclosing port. DGTD rejects the separate
``VirtualWaveguide`` declaration used by legacy FDTD scenes.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 34 17 49

   * - Key in ``matched``
     - Default
     - Expected input
   * - ``length_cells``
     - ``30``
     - Total axial layers, at least ``pml_cells + source_clearance_cells + 3``.
   * - ``pml_cells``
     - ``12``
     - At least two layers in the remote absorber.
   * - ``source_clearance_cells``
     - ``6``
     - Positive number of layers between the internal source and the start of the absorber.
   * - ``pml_profile``
     - ``None``
     - Name of a PML profile on the region. ``None`` uses the default Cartesian UPML profile.

EigenmodeBand
^^^^^^^^^^^^^

Declare one band for the native eigenmode ports on a region.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``id``
     - Required
     - Nonempty band name without whitespace.
   * - ``fmin``, ``fmax``, ``points``
     - Required
     - Positive frequency limits in Hz and the number of samples. The highest frequency must be below Nyquist.
   * - ``frequencies``
     - Optional
     - Additional DFT frequencies in Hz within the band.
   * - ``spectral_threshold``
     - ``1e-3``
     - Spectral threshold between zero and one for excitation bandwidth checks.
   * - ``transition``
     - ``"auto"``
     - Automatic or positive transition width in Hz for the generated pulse.

EigenmodeExcitation
^^^^^^^^^^^^^^^^^^^

Each port can have several simultaneous modal drives. All driven channels share a common base waveform. See :ref:`dgtd-coherent-drives`.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``port``, ``mode``
     - Required
     - Port number and one of the modes requested on that port.
   * - ``waveform``
     - ``"auto"``
     - Use the band-generated pulse or name a ``Waveform`` on this region.
   * - ``power``, ``amplitude``
     - Unit drive
     - Supply one of positive power in watts or a nonzero modal amplitude. With neither supplied the power setting is 1 W.
   * - ``phase_deg``, ``delay_s``
     - Both ``0``
     - Drive phase in degrees and time delay in seconds.
   * - ``plot_waveform``
     - ``None``
     - Set to ``True`` to save the drive waveform and spectrum in a PNG.

Receivers, snapshots and absorption
-----------------------------------

Use a point to sample the local polynomial field, a line or array for
a profile, or a snapshot for a Cartesian view. Keep the source and
receiver steps on the scene. See :ref:`dgtd-scan` for a moving survey
and :ref:`dgtd-coupled-scan` to read signals from both grids.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.SrcSteps`, Yes, Yes, Yes, No, No
   :py:obj:`.RxSteps`, Yes, Yes, Yes, No, No
   :py:obj:`.Rx`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.RxArray`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.Snapshot`, Yes, Yes, Yes, Yes, Yes
   :ref:`DGTDVolumeDFT <dgtd-volume-dft>`, Yes, No, No, Yes, No
   :py:obj:`.SAR`, Check, Check, Check, Check, Check
   :py:obj:`.Radiometry`, Check, Check, Check, Check, Check

Field sampling arguments
^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 23 29 48

   * - Object
     - Arguments
     - DGTD interpretation
   * - ``HertzianDipole``, ``MagneticDipole``
     - ``p1``, ``polarisation``, ``waveform_id``, optional ``start`` and ``stop``
     - Position in metres, x, y or z polarisation and gate times in seconds. Supply both times or omit both. For a 3D DGTD source without a reference spacing, specify a :ref:`current moment <dgtd-point-dipoles>` in A m or V m.
   * - ``SrcSteps``, ``RxSteps``
     - ``p1``
     - Displacement in metres per shot for dipoles or receivers, including arrays. Declare the steps on the scene.
   * - ``Rx``
     - ``p1``, optional ``id``, ``outputs`` and ``current_loop``
     - Point in global metres. Select any of Ex, Ey, Ez, Hx, Hy and Hz. The default stores all six. Ix, Iy and Iz each require a physical current loop.
   * - ``RxArray``
     - ``p1``, ``p2``, ``dl``
     - Lower and upper coordinates and spacing along each axis, in metres. Equal endpoints select one point on that axis. In standalone DGTD with ``Discretisation``, zero spacing along a varying axis selects one reference cell.
   * - ``Snapshot``
     - ``p1``, ``p2``, ``dl``, ``filename``, ``iterations`` or ``time``, optional ``outputs`` and ``fileext``
     - Cartesian sampling volume in metres. Select a zero-based iteration or time in seconds. The default file format is ``.vtkhdf``.
   * - ``DGTDVolumeDFT``
     - ``p1``, ``p2``, ``shape``, ``frequencies``, optional ``save_tetrahedra=False``
     - Inclusive Cartesian corners in metres, point counts along x, y and z, and frequencies in Hz. Save all six :ref:`complex field spectra <dgtd-volume-dft>`. Optionally retain both sides of shared faces as element-local data.


Oriented current receivers
""""""""""""""""""""""""""

Use the circulation of the magnetic field to measure total current
through a fixed physical aperture. This receiver measures positive z
current in amperes through a 4 mm by 2 mm rectangle centred on the probe.

.. code-block:: python

   region.add(g.Rx(
       p1=(0.030, 0.030, 0.025),
       outputs=["Ez", "Iz"],
       current_loop=(0.004, 0.002, 0.003),
   ))

Supply the full x, y and z widths in metres or a single side length. Each
requested current uses the two widths perpendicular to its axis. Orient
the integral by the right-hand rule around the positive axis. The loop
includes displacement current. The solver applies ``receiver_trace`` where
a leg follows a shared element boundary. Keep the entire path within
the mesh and outside PML. On affine elements the solver splits each leg at element
crossings and uses polynomial Gauss quadrature. Curved meshes use adaptive
subdivision near crossings. In 2D a side parallel to the invariant axis
uses the specified physical length and the field at its projected point.

When switching a scene with ``Discretisation`` between FDTD and standalone
DGTD, omit ``current_loop`` to select the Yee contour automatically.
For example, ``Ix`` uses a rectangle of width ``dy`` and height ``dz``
centred at ``(x + dx/2, y, z)``. Each other component similarly uses its
own positive half-edge. On DG meshes the offsets are relative to the
physical receiver position, so choose grid-aligned points when comparing
with Yee. An explicit ``current_loop`` in DGTD always centres the loop on
the probe and is required for current measurements without reference
spacing or inside a DGTD subgrid.

The output group stores ``CurrentLoopWidths_m`` and each current dataset
stores ``CurrentLoopCenter_m``. Field-only receivers, arrays and snapshots
retain their ordinary point-sampling behaviour.

Electric absorption and radiometry
"""""""""""""""""""""""""""""""""""

``SAR`` and ``Radiometry`` select physical volumes in 3D and surfaces in
2D by name. Use an imported Gmsh physical name or supply ``tag`` when
building a bulk solid. Material assignment is independent of the tag.
Here ``pulse`` identifies one active source in the model.

.. code-block:: python

   region.add(g.Material(id="sample", er=3, se=0.08, mr=1, sm=0))
   region.add(g.MaterialDensity(density=1000, material_ids="sample"))
   region.add(g.Box(p1=(0.01,)*3, p2=(0.05,)*3,
                    material_id="sample", tag="target"))
   region.add(g.SAR(frequencies=[0.5e9], tags="target", waveform_id="pulse",
                    averaging_masses=[0.001], id="local"))
   region.add(g.Radiometry(frequencies=[0.5e9], tags="target",
                           waveform_id="pulse", id="weight"))

The solver accumulates electric phasors on selected elements outside PML.
Each element uses the physical DG mass matrix to integrate the squared
field polynomial. Electric loss includes conductivity, dispersive loss and
diagonal material axes. Magnetic and sheet losses are excluded. Assign the
same positive density in kg/m³ to all three constituents of a directional
material for SAR. Radiometry requires no density.

Source scaling and validity follow the FDTD absorption conventions.
Reference a single source waveform, a 3D electric current moment in A m,
incident flux in a homogeneous lossless plane-wave background, or the
incident or accepted power of a native port. Port power uses a rectangular
window. Modal reference frequencies must be in the port band. The mesh
limit counts polynomial intervals per shortest wavelength. With
``spectrum_limit="nyquist"`` unresolved rows remain in the output with
``valid=False`` and NaN values.

With standalone Adams–Bashforth stepping or a DGTD subgrid using Verlet,
the native DG dipole reference uses the current applied over each
fine integration interval, including partial intervals at the start
and end of a pulse. The transform uses the interval midpoints. A
magnetic Verlet kick lasts half a fine step, while an impulse lasts
one fine step for either field. Yee sources keep their host sampling.
The field transform and receivers use the output clock.
Resolve the signal on both clocks and check the result after reducing
the output interval. If no current is applied during the run, extend
the time window or check the source gate before normalizing.

The HDF5 groups ``sar/local`` and ``radiometry/weight`` are relative to
the file root for standalone runs, to ``/dgtd`` for a single subgrid and
to ``/dgtd/<id>`` for :ref:`several subgrids <dgtd-multiple-subgrids>`.
``element_indices`` and ``cell_indices`` refer to the same zero-based
one-dimensional element list. ``element_center`` is the mapped reference
barycentre. The fields ``absorbed_power_density`` (W/m³), ``sar`` (W/kg)
and ``normalised_absorption_density`` have frequency as the first axis.
The last quantity divides absorption by the target power, target flux or
squared target amplitude. ``tags/target`` stores integrated power and
mass-average SAR or integrated normalised absorption. A 2D run integrates
over triangle area and reports power and mass per metre of invariant
length.

For 3D models, set ``averaging_masses=(0.001, 0.01)`` to request 1 g and
10 g SAR. Standalone DGTD and DGTD subgrids integrate absorbed power and
mass directly over the parts of the selected tetrahedra inside each cube.
The average is the integrated power in watts divided by the enclosed
tissue mass in kilograms. A material interface can cut through the cube.
Each material contributes its own density and electric loss.

For straight-sided elements the integration is exact for the DG field
polynomial up to round-off. For curved elements, gprMax subdivides the
parts crossed by cube faces to approximate the cut. It evaluates the
field and volume Jacobian on the original curved map. Subdivision stops
when the chord error bound falls below 0.05% of the element span or
after four levels. This is a geometric tolerance. Assess the peak SAR
separately by refining the DG mesh.

The search uses centred cubes first, then face-centred cubes at uncovered
positions. A subgrid cube may extend into the host domain. Only tagged
DG elements contribute to its mass and power. If there is insufficient
tissue or no eligible cube, the peak is NaN. See :ref:`sar-cube-output`
for the search positions and output layout. The :ref:`12 ns phantom
example <sar-phantom>` compares peak and centred 1 g and 10 g averages
for standalone DGTD, a DGTD subgrid and FDTD.

Radiation and scattering
------------------------

The near-to-far-field (NTFF) transform uses a closed surface in 3D.
In 2D it uses a contour and gives a scattering width in metres.
For a host-side antenna measurement, enclose the driven DGTD subgrid
and keep the integration surface clear of its boundary. See :ref:`dgtd-scattering`
for the incident field and :ref:`dgtd-radiation` for the measurement
geometry.

Kirchhoff surface integral (KSIR) measurements require 3D. Place finite
receivers outside the integration surface. For layered media, use an
isotropic stack with lossless observation half-spaces. Time-domain
layered transforms also require lossless, nondispersive layers.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.NTFFSurface`, Yes, Check, Check, Yes, Check
   :py:obj:`.NTFFFrequencyTransform`, Yes, Check, Check, Yes, Check
   :py:obj:`.NTFFFarField`, Yes, Check, Check, Yes, Check
   :py:obj:`.NTFFFarFieldArray`, Yes, Check, Check, Yes, Check
   :py:obj:`.NTFFAntennaPorts`, Check, No, Check, Check, No
   :py:obj:`.KSIRAntennaPorts`, Check, No, Check, Check, No
   :py:obj:`.NTFFTimeFarField`, Yes, No, Check, Yes, No
   :py:obj:`.NTFFTimeFarFieldArray`, Yes, No, Check, Yes, No
   :py:obj:`.NTFFLayeredBackground`, Check, No, Check, Check, No
   :py:obj:`.NTFFLayeredFrequencyTransform`, Check, No, Check, Check, No
   :py:obj:`.NTFFLayeredTimeTransform`, Check, No, Check, Check, No
   :py:obj:`.NTFFLayeredTimeFarField`, Check, No, Check, Check, No
   :py:obj:`.NTFFLayeredTimeFarFieldArray`, Check, No, Check, Check, No
   :py:obj:`.KSIRFrequencyTransform`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRFrequencyRx`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRFrequencyRxArray`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRFrequencyRxSpherical`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRFarField`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRFarFieldArray`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRTimeRx`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRTimeRxArray`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRTimeRxSpherical`, Yes, No, Check, Yes, No

NTFFSurface
^^^^^^^^^^^

Collect traces on an axis-aligned box cutting through tetrahedra
or a rectangular contour cutting through triangles. See
:ref:`dgtd-radiation` for closed and layered backgrounds.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``, ``p2``, ``id``
     - Required
     - Lower and upper corners in global metres and the surface name.
   * - ``origin``
     - Box centre
     - Global reference point in metres for far-field phase.
   * - ``omit_faces``
     - Empty
     - Face names to exclude from the integral, chosen from ``x0``, ``xmax``, ``y0``, ``ymax``, ``z0`` and ``zmax``.

NTFFFrequencyTransform
^^^^^^^^^^^^^^^^^^^^^^

Accumulate the DG traces at the requested frequencies.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 32 20 48

   * - Argument
     - Default
     - Expected input
   * - ``surface_id``, ``id``
     - Required
     - Existing surface name and unique transform name.
   * - ``frequencies``
     - Required
     - Distinct frequency samples in Hz between zero and Nyquist.
   * - ``window``
     - ``"rectangular"``
     - Time window for the transform. Port-normalized gain and efficiency require a rectangular window.
   * - ``save_surface_dft``
     - ``True``
     - Store quadrature points, normals, weights and transformed electric and magnetic surface currents.
   * - ``plane_wave_index``
     - ``None``
     - Select an enclosed TF/SF plane wave by its zero-based declaration index. RCS requires a single excitation in the model. See :ref:`dgtd-scattered-plane-wave`.
   * - ``rcs_incident_floor_db``
     - ``None``
     - Optional finite, nonpositive incident power threshold in dB relative to the full-band peak. Overrides the solver threshold for this transform.

NTFFFarField
^^^^^^^^^^^^

Sample the complex far field at paired observation angles.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``theta``, ``phi``
     - Required
     - Polar angle from +z (0–180°) and azimuth from +x toward +y. Supply scalars or broadcastable arrays in degrees.
   * - ``transform_id``, ``id``
     - Required / automatic
     - Transform name and optional name for the output.
   * - ``outputs``
     - ``Etheta``, ``Ephi``
     - Sequence of field components or derived quantities such as ``directivity_dbi`` or ``realized_gain_dbi``. Gain and efficiency require ``NTFFAntennaPorts``.

NTFFFarFieldArray
^^^^^^^^^^^^^^^^^

Sample a product grid of polar angles and azimuths. This is an array of observation directions.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``theta_start``, ``theta_stop``, ``theta_step``
     - Required
     - First and last polar angles (degrees) and positive increment.
   * - ``phi_start``, ``phi_stop``, ``phi_step``
     - Required
     - First and last azimuths (degrees) and positive increment.
   * - ``transform_id``, ``id``, ``outputs``
     - As for ``NTFFFarField``
     - Transform name, optional output name and quantities to record.

NTFFAntennaPorts
^^^^^^^^^^^^^^^^

Use incident and accepted power from the region’s ports to normalize antenna gain and efficiency.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``transform_id``
     - Required
     - Name of a rectangular-window frequency transform.
   * - ``port_ids``
     - Required
     - Distinct local output IDs of the antenna ports, e.g. ``('port1',)``. Each transform frequency must be sampled at every associated eigenmode port.

Studies and post-processing
---------------------------

Pass a study to ``run(study=..., scenes=[scene], ...)``. The columns
here describe which grid the study can vary. A coupled scan normally
varies objects on the Yee host. An ``EigenmodeStudy`` can also vary a
native drive on a subgrid. See :ref:`study-dgtd` for case definitions,
allowed changes and output paths.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.Study`, Check, Check, Check, —, —
   :py:obj:`.GPRStudy`, Yes, Yes, Check, —, —
   :py:obj:`.PlaneWaveStudy`, Yes, Yes, Check, —, —
   :py:obj:`.PortStudy`, Check, Check, Check, —, —
   :py:obj:`.SourceStudy`, Check, No, Check, —, —
   :py:obj:`.EigenmodeStudy`, Check, Check, Check, Check, Check

The following objects describe cases, read results or process saved
data. They are used outside ``scene.add(...)``.

* Build a case with :py:obj:`.StudyCase` and :py:obj:`.ObjectState`.
  Reload terminal and modal sweeps with :py:obj:`.PortStudyResult` and
  :py:obj:`.EigenmodeStudyResult`.
* Define channel weights with :py:obj:`.ModalWeight`, :py:obj:`.ArrayState`
  and :py:obj:`.ArrayCodebook`. Use :py:obj:`.modal_array_weights` and
  :py:obj:`.combine_embedded_modal_responses` to obtain an
  :py:obj:`.ArrayStateResult`.
* In 3D, select and store embedded patterns with
  :py:obj:`.EmbeddedFarFieldSpec` and :py:obj:`.EmbeddedFarFieldBank`.
  Inspect the synthesized pattern in :py:obj:`.ArrayFarFieldResult`.
* Re-evaluate a saved surface transform with
  :py:obj:`.evaluate_saved_surface_dft`. To generate observation
  coordinates use :py:obj:`.spherical_observation_points`.
* :py:obj:`.ExperimentalMask` and :py:obj:`.SymmetryCompletion` are
  low-level helpers for Yee surface closure. On a DGTD domain,
  specify symmetry with ``SymmetryBoundary``.
