CST time-domain projects with gprMax DGTD
==========================================

This experimental toolbox targets the saved CST Studio Suite 2025 HF Time
Domain project format used by the Antenna Magus rectangular patch example.
It reads the saved parameters and declarative construction history directly,
runs standalone 3D DGTD, and creates a separate CST project with results.
The reader and writer run offline. Opening the result copy in CST uses the
normal CST frontend and its licensing terms. Only open trusted projects.

Quick start
-----------

Use the gprMax environment with standalone DGTD and Gmsh installed. Save
the input project in CST. From the repository root, run these commands with
new output names. The last command uses CUDA device 0. Omit ``--gpu 0`` for
CPU execution.

.. code-block:: console

   python -m gprMax.toolboxes.cst patch_fit.cst --inspect
   python -m gprMax.toolboxes.cst patch_fit.cst --modes-only --output preview.cst
   python -m gprMax.toolboxes.cst patch_fit.cst --gpu 0 --output solved.cst

Open ``solved.cst`` and keep its sibling ``solved/Result`` directory with it.
The independent solver files are in ``solved_dgtd/``. The publisher requires
a new project path and creates a fresh result database. Existing CST results
and unrelated sidecar assets are not copied. Use a self-contained input.
CST can discard external results on rebuild. Keep the raw gprMax files.

What to inspect
---------------

* Under **1D Results / gprMax**, select the complex modal S-parameter curve.
  Only valid power-wave samples appear. The stored curve uses the modal
  reference impedance without 50-ohm renormalisation.
* Under **2D/3D Results / gprMax / Modes**, select the port, mode and
  frequency. The reference label marks the frequency derived from the CST
  mode frequency factor. Each folder contains E and H magnitudes and six
  complex component maps. Use CST's phase, real or imaginary display for a
  component. These are Result2D maps of the positive-normal DG projection
  basis over the solved aperture. Pixels outside the FEM triangles are zero.
* **Near fields** contains an XY magnitude stack and three perpendicular
  cuts through the peak of each requested E or H spectrum. The cuts retain
  complex components. The maps display the solved symmetry region.
  Invalid samples are shown as zero. The HDF5 validity mask distinguishes
  them from field nulls.
* **Farfields** contains full-sphere directivity maps in dBi (display floor
  -120 dBi) and complex transverse components for 1 W radiated. The
  ``gprmax_*_Hz.ffs`` files in ``Result`` are corresponding CST v3 farfield
  sources with the 360-degree seam included. Unknown power entries use -1.
  A CST source import assumes ideal efficiency, so use these files for
  patterns only. The maps do not provide CST's native 3D field overlays,
  port-mode solver objects, gain or efficiency.

The saved patch requests farfields at 2.205, 2.45 and 2.695 GHz. To obtain
near fields, add frequency-domain E-field and/or H-field monitors in CST
and save before running the toolbox. No near-field monitor means no volume
DFT allocation. E and H share one accumulator at each distinct requested
near-field frequency. The farfield transform uses just the saved farfield
frequencies and completes the symmetry images.

Solver choices
--------------

The default is an 8 ns P2 solve with a coarse linear tetrahedral mesh,
20 mm UPML, a matched guide and one auto-generated broadband drive.
These are starting values for checking the workflow. Check convergence
in mesh, time window, PML spacing and aperture resolution before using
results for design. The CST FIT mesh and its numerical dispersion are
independent of the DGTD discretisation.

``--points 51`` controls the uniform modal measurement sweep.
``--anchors-ghz 2.2 2.45 2.7`` adds optional modal references in the band.
Automatic overlap tracking and midpoint refinement apply to the launch
and field export. The 51 measurement frequencies normally yield at least
101 modal maps per field including the tested midpoints. None of these
extra solves adds a near- or far-field frequency. For multiple channels,
select one isolated drive with ``--source PORT MODE``.

``--order``, ``--duration-ns``, ``--volume-shape NX NY NZ`` and
``--angular-step`` control DGTD order, duration, spatial sampling and
angular sampling in degrees. The default near-field lattice spans the
model and port bounds plus one third of the open-boundary clearance,
clipped to symmetry. Defaults are 65 by 65 by 33 points and 5 degrees.

The Python interface exposes the same operations.

.. code-block:: python

   from gprMax.toolboxes.cst import read_project, build_scene, publish

   project = read_project("patch_fit.cst")
   scene = build_scene(project, duration=8e-9, points=51, anchors=(2.45e9,))
   # Recreate the view from the matching files produced by the CLI above.
   publish("patch_fit.cst", "another_copy.cst",
           modes="solved_dgtd/cst.modes.h5",
           solution="solved_dgtd/simulation.h5",
           scattering=["solved_dgtd/simulation_sparameters.csv"])

For a standalone single-process 3D DGTD domain, add one
``g.DGTDVolumeDFT(p1, p2, shape, frequencies)`` with Cartesian corners
in metres, inclusive point counts and increasing frequencies in Hz.
The solver accumulates the six components at the nodes of selected
tetrahedra, then interpolates once per bin. Memory scales with selected
nodes times frequency count. The result in ``/volume_dft/{E,H}`` is complex
with axes frequency, x, y, z, component. Each value is the unwindowed sum
of field times ``dt * exp(-2j*pi*f*n*dt)`` starting at n = 0, in V s/m or
A s/m. No source division is applied. The group includes ``frequency_hz``,
``x_m``, ``y_m``, ``z_m`` and ``valid``. Outside the mesh and in PML the
samples are NaN. On a shared face the lowest indexed tetrahedron owns the trace.

Scope
-----

The reader supports the example's parameter arithmetic, axis-aligned bricks,
straight picked Z-face extrusions, material changes and renames, PEC and
isotropic non-dispersive materials, free-coordinate waveguide ports without
offsets, vacuum with expanded open boundaries, and symmetry planes. It does
not execute VBA. General CAD operations, arbitrary macros, lossy dispersion,
arbitrary subvolume monitors and frequency-domain solver projects are outside
this first adapter. Review ``--inspect`` when using a different project.
The result layout is experimental and version-specific. The input archive
and the solver outputs are the reproducible source of the views.
