CST Studio Suite 2025 with gprMax DGTD
======================================

Use a CST **HF Frequency Domain** project to inspect gprMax results on the
DGTD tetrahedra. The toolbox reads saved parameters and the declarative
construction history directly, runs **time-domain** DGTD, and publishes a
separate project with native CST results. Only gprMax runs a simulation.
Reading and publishing work offline. Opening the project in CST uses the
normal frontend and its licensing terms. Only open trusted projects.

Quick start
-----------

Use the gprMax environment with standalone DGTD and Gmsh installed. Save
the input project in CST. From the repository root, run these commands with
new output names. Omit ``--gpu 0`` for CPU execution.

.. code-block:: console

   python -m gprMax.toolboxes.cst patch_fem.cst --inspect
   python -m gprMax.toolboxes.cst patch_fem.cst --modes-only --output preview.cst
   python -m gprMax.toolboxes.cst patch_fem.cst --gpu 0 --output solved.cst

If the model is saved as HF Time Domain, a matching frequency-domain copy
can provide the viewer. The toolbox checks the evaluated model, band, ports,
settings and monitors before running. Both inputs stay unchanged. For example,
the two Antenna Magus patch projects can be used together.

.. code-block:: console

   python -m gprMax.toolboxes.cst patch_fit.cst --viewer patch_fem.cst --gpu 0 --output patch.cst

Passing only a time-domain project keeps that project type. It uses the
Cartesian field viewer and omits the tetrahedral Mesh View.

Open ``solved.cst`` and keep its sibling ``solved/Result`` directory with it.
The independent solver files are in ``solved_dgtd/``. The publisher requires
a new project path and creates a fresh result database. Existing CST results
and unrelated sidecar assets are not copied. Use a self-contained input.
CST can discard external results on rebuild. Keep the raw gprMax files.

What to inspect
---------------

* **Mesh View** opens the DGTD volume mesh in the frequency-domain project.
  It includes the physical domain and PML, with the original symmetry
  planes. Auxiliary port guides are excluded. Use a full run to get the mesh.
* **1D Results / S-Parameters** contains valid complex power-wave samples.
  Switch among dB, phase and other CST displays. The reference impedance
  comes from the modes without 50-ohm renormalisation.
* **2D/3D Results / Port Modes / Port1 / e1** and **h1** each have a
  frequency selector. The first frame is the CST reference. Use the
  controls for phase and components. Frequency-domain projects retain the
  original triangular aperture mesh. Time-domain projects use a 49 by 49
  aperture grid with empty pixels at PEC holes.
  The reported wave impedance is a field impedance. Line voltage, line
  impedance, cutoff and mode classification are unavailable.
* **2D/3D Results / E-Field** and **H-Field** open complex 3D vector plots
  with the structure overlay. Use CST's field controls for cuts, component
  selection and phase. The spectra are raw time integrals in V s/m and
  A s/m. PML elements and invalid Cartesian points are zero for display.
* **Farfields** opens CST's 3D farfield plot. Select **Directivity** in dBi.
  The monitor contains equivalent currents normalised to 1 W radiated.
  CST can recompute the pattern at other angles. Use the same phase origin
  when comparing complex fields. Accepted and stimulated powers are unavailable,
  so gain and efficiency are unsupported.

The saved patch requests farfields at 2.205, 2.45 and 2.695 GHz. To obtain
near fields, add frequency-domain E-field and/or H-field monitors in CST
and save before running the toolbox. No near-field monitor means no volume
DFT allocation. E and H share one accumulator at each distinct requested
near-field frequency. The farfield transform uses just the saved farfield
frequencies and completes the symmetry images.

Huygens surface sampling
------------------------

For a project with farfield monitors, use ``--ntff-trace upwind`` or
``build_scene(project, ntff_trace="upwind")`` to form the two-sided
Maxwell trace. The toolbox partitions the free space at the Huygens box
and adds an outer partition short of the absorber. This changes the mesh.
The default ``interior`` uses the field inside the box on a fitted face
and the containing element on a cut. Both use the same DFT time grid as
the port and near-field monitors.

For the upwind option, the electric and magnetic surface currents are

.. math::

   \mathbf J^* = \mathbf n \times \{\mathbf H\} - [\mathbf E_t]/(2Z),
   \qquad
   \mathbf M^* = -\mathbf n \times \{\mathbf E\} - Z[\mathbf H_t]/2.

The normal points outward, braces denote the two-sided mean, brackets
mean inside minus outside, and Z is the wave impedance in the surrounding
medium. The code samples the two synchronized traces at each face node,
including the initial and last observations. Accumulating time-step
residuals directly would mix in the element lift, predictor states or
intermediate stages. On CUDA, one kernel gathers both traces and updates
the four tangential phasors without a host readback at each step.

For P2 and three frequencies, 676 physical triangles use 676 × 6 × 4 × 3
complex numbers in the accumulator (0.74 MiB at double precision).
Interpolation to surface quadrature points and symmetry completion happen
at convergence checks and output. The HDF5 surface currents keep the same
layout. The transform's ``trace`` attribute identifies the selected method.

This option uses ``g.DGTDSolver(ntff_trace="upwind")`` for single-process
3D CPU or CUDA runs. It requires affine tetrahedra, a face-aligned box
and physical elements on both sides in the same lossless medium, clear
of the PML. It applies to equivalent-current frequency transforms.
The separate volume DFT is allocated only for requested near fields.

Solver choices
--------------

The default is a P2 solve with a coarse linear tetrahedral mesh,
20 mm UPML, a matched guide and one auto-generated broadband drive.
These are starting values for checking the workflow. Check convergence
in mesh, time window, PML spacing and aperture resolution before using
results for design. The CST FIT mesh and its numerical dispersion are
independent of the DGTD discretisation.

The time limit comes from the saved transient solver's **Number of pulses**.
The toolbox estimates the support of the automatic DGTD pulse from the
project band. For the patch, 20 pulses give about 50.6 ns. CST and DGTD
have different excitation waveforms. Use ``--duration-ns`` to supply a
different upper bound. ``--inspect`` includes this limit in seconds.

The saved **SteadyStateLimit** sets the residual energy threshold. For
example, -40 dB means stored electromagnetic energy at most 0.0001 times
its largest sampled value. After the drive decays, gprMax also requires
the relative change in the cumulative complex modal waves and monitored
Huygens currents to be at most 0.001. Both checks must pass three times
in succession, spaced by half a period at the lower band edge. These are
DGTD checks. The FD viewer's solver settings do not control this run.
``No Check`` uses the entire time limit. Absent settings default to -40 dB
and 20 pulses. Active custom stop rules and other duration types are
rejected. Inspect ``convergence.json`` beside the raw output. A reason of
``time_window`` means the checks did not pass before the limit. Full
checkpoint histories are in ``/dgtd/convergence`` in the HDF5 file.

Use ``--refinements 1`` or ``--refinements 2`` to run up to two P1 pilots
for local mesh adaptation before the final transient. The default is
zero. Each proposal can be rejected, for example if its estimated work
exceeds twice the baseline. See ``convergence.json`` for the decisions and
``/dgtd/mesh_refinement`` for the selected regions and costs. To measure
the effect on the results, request additional full solves as follows.

.. code-block:: console

   python -m gprMax.toolboxes.cst patch_fit.cst --viewer patch_fem.cst --gpu 0 --refinements 2 --compare-refinements --output adapted.cst

The published project uses the last accepted mesh. The optional comparison
reruns each preceding level in ``level_0/``, ``level_1/`` as needed, checks the
mesh identities, and writes ``mesh_comparison.json`` with the maximum absolute
change of each complex S-parameter on common valid frequencies. Check the
frequency counts and both time convergence statuses before interpreting a
difference. A rejected refinement provides no evidence of mesh convergence.

``--points 51`` controls the uniform modal measurement sweep.
``--anchors-ghz 2.2 2.45 2.7`` adds optional modal references in the band.
Automatic overlap tracking and midpoint refinement apply to the launch
and field export. The 51 measurement frequencies normally yield at least
101 selectable frequencies per mode, including tested midpoints. These
additional solves leave the near- and far-field frequencies unchanged. For multiple channels,
select one isolated drive with ``--source PORT MODE``.

``--order``, ``--duration-ns``, ``--volume-shape NX NY NZ`` and
``--angular-step`` control DGTD order, duration, spatial sampling and
angular sampling in degrees. The default near-field lattice spans the
model and port bounds plus one third of the open-boundary clearance,
clipped to symmetry. Defaults are 65 by 65 by 33 points and 5 degrees.

The Python interface exposes the same operations.

.. code-block:: python

   from gprMax.toolboxes.cst import read_project, build_scene, publish

   project = read_project("patch_fem.cst")
   scene = build_scene(project, points=51, anchors=(2.45e9,), refinements=1)
   # Recreate the view from the matching files produced by the CLI above.
   publish("patch_fem.cst", "another_copy.cst",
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

For CST, ``save_tetrahedra=True`` also keeps the independent nodal traces in
``/volume_dft/tetrahedra/{E,H}`` for each physical non-PML element. The
element IDs index ``/dgtd/tet``. CST M3T records store four corner values
and six edge midpoints per element, preserving P1 and P2 polynomials.
Higher orders are sampled at these same ten points for display. The SLIM
mesh uses the original linear tetrahedra. The Cartesian lattice is an
additional output and does not control the tetrahedral field resolution.

For example, on a shared edge each element evaluates its own complex
vector polynomial at the edge midpoint. The two records may disagree
even in their tangential component. There is no averaging or projection
onto shared Nédélec degrees of freedom in the volume exporter. Port modes
have their own triangular finite element basis.

On the patch at 2.45 GHz, CST 2025 point exports at 160 interior edge
midpoints agreed with the arithmetic mean over incident tetrahedra in
one material. At 80 dielectric-air edges, approaching from each material
gave the mean on that side. A query exactly on the interface picked the
dielectric side in this test. These are observations of the viewer, not a
continuity guarantee. Use the adjacent element records in HDF5 to evaluate
jumps or compute fluxes. A conforming FEM reconstruction would require
shared, consistently oriented tangential moments on edges and faces.

For farfields, rerun older simulations that lack the saved Huygens surface DFT.
The exporter deposits the tangential fields onto the staggered integration
grid, preserving their spatial moments and the radiated power used by CST
for directivity. This is a numerical projection. Compare the native plot
with the HDF5 pattern at matching angles for new models.

Scope
-----

The reader supports the example's parameter arithmetic, axis-aligned bricks,
straight picked Z-face extrusions, material changes and renames, PEC and
isotropic non-dispersive materials with constant conductivity, smooth
nonmagnetic lossy metals, free-coordinate waveguide ports without
offsets, vacuum with expanded open boundaries, and symmetry planes. It does
not execute VBA. A lossy metal uses a surface impedance fit over the saved
frequency band. A constant substrate conductivity matches a specified
loss tangent at only one frequency. General CAD operations, arbitrary
macros, explicit loss tangent and dispersive dielectric models,
arbitrary subvolume monitors and other CST solver settings are outside
the adapter. Review ``--inspect`` when using a different project.
The result layout is experimental and version-specific. The input archive
and the solver outputs are the reproducible source of the views.
