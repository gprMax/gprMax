.. _dgtd-subgrid-api:

DGTD domains and subgrids
^^^^^^^^^^^^^^^^^^^^^^^^^

For a runnable antenna and CAD workflow, see :doc:`DGTD` and :doc:`DGTD_subgrid`.
The element equations and the interface work balance are in :doc:`DGTD_theory`
and :doc:`DGTD_subgrid_theory`.

Geometry-first domain and subgrid API
"""""""""""""""""""""""""""""""""""""

Use ``DGTDDomain`` as the sole spatial domain of a standalone scene, or add a
``SubGridDGTD`` to the main Yee scene. Each accepts the same
``GmshGeometry``, ``DGTDMesh`` and ``DGTDSolver`` children. Coordinates are
global metres. A standalone domain can cross the origin or lie entirely at
negative coordinates. For a Gmsh import, ``origin`` sets the global position
of the file's local zero after unit conversion. Optional region corners
``p1`` and ``p2`` verify the placed mesh bounds. An imported mesh supplies
its own extent when they are omitted. See :ref:`dgtd-api-reference` for
the argument tables.

For a one-line solver switch, use ``DGTDDomain(p1=size)`` and retain
the scene's ``Discretisation``. See :doc:`solver_api` for the conversion
of absorber widths and source amplitudes.

For :doc:`2D DGTD <DGTD_2D>`, supply both corners with one positive
``inf`` in ``p2``. Set ``DomainMode(mode="TM")`` or
``DomainMode(mode="TE")`` on the scene. A triangular subgrid inherits
the mode and invariant axis of the Yee domain.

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

For a DGTD subgrid, tag the six rectangular exterior faces ``yee`` and
place them on Yee lattice planes. ``DGTDMesh(match_yee=True)`` requests two
Gmsh triangles per Cartesian face tile. With the default ``False``, the
coupler integrates over triangle--tile intersections. Keep one host cell
between the subgrid and the main-grid boundary/PML.

.. code-block:: python

    yee_scene.add(g.TimeStepStabilityFactor(f=0.5))
    subgrid = g.SubGridDGTD(id="inclusion")
    subgrid.add(g.GmshGeometry("examples/dgtd_subgrid/dielectric_sphere/dgtd_sphere.geo",
                             length_scale=1e-3))
    subgrid.add(g.Material(id="dielectric", er=4, mr=1, se=0, sm=0))
    subgrid.add(g.DGTDMesh(preset="normal", max_frequency=18e9, match_yee=True))
    yee_scene.add(subgrid)

The default mesh preset is ``normal``. For an isotropic nondispersive material,
Gmsh targets the phase wavelength divided by the elements per wavelength.
For dispersive and directional media, the target uses a wavenumber bound
over the sampled frequency band and the three Cartesian material components. The
table gives the preset counts, calibrated for the default P2 solver.
Changing the polynomial degree keeps the requested mesh sizes fixed. The
interface factor scales the smaller incident bulk target at a
material discontinuity or wall. The growth control limits how quickly the
target recovers from that boundary. The last column controls resolution of
curved geometry.

==================  ==========  ================  ======  =============
Preset              Elements/λ  Interface factor  Growth  Points/circle
==================  ==========  ================  ======  =============
extremely_coarse    2           0.90              1.85    8
extra_coarse        2.5         0.85              1.70    10
coarser             3           0.80              1.60    12
coarse              4           0.70              1.50    16
normal              5           0.60              1.40    24
fine                6.5         0.55              1.35    28
finer               8           0.50              1.30    32
extra_fine          10          0.45              1.25    40
extremely_fine      12          0.40              1.20    48
==================  ==========  ================  ======  =============

``very_fine`` and ``very_coarse`` are aliases for the corresponding
``extra_`` presets. All preset values are gprMax discretisation choices.
``elements_per_wavelength``, ``interface_factor``, ``growth_rate`` and
``curvature_points`` override individual entries. ``min_size``, ``max_size``
and ``boundary_size`` bound requested target lengths in metres. Small CAD
features, transfinite edges and tetrahedral quality affect actual edge lengths
and the smallest insphere diameter used in the timestep bound.

``max_frequency`` specifies the mesh design band edge in Hz. With no explicit
value, gprMax takes the largest of the modal-band upper edge, requested NTFF
frequencies, and four times each built-in waveform's characteristic frequency.
Set the band explicitly for an impulse or user waveform with no declared band.
Both solvers default to P2. Standalone domains support P1 through P6
on CPU and CUDA. Yee subgrids and Metal support P1 through P4. The automatic time
integrator selects LTS-AB3 for standalone domains and LTS-Verlet for
DGTD subgrids. Use ``g.run(..., gpu=[0])`` for CUDA or omit accelerator
options for Cython/OpenMP. On Apple Silicon, ``g.run(..., metal=True)``
runs :ref:`standalone domains <dgtd-domain-metal>` and
:ref:`DGTD subgrids <dgtd-subgrid-metal>` in single precision.

Excitation and time stepping
""""""""""""""""""""""""""""

The :ref:`eigenmode port <dgtd-eigenmode-port>` uses ``EigenmodeBand``,
``EigenmodePort`` and ``EigenmodeExcitation``. Place the reference plane
across the feed, point ``direction`` into the device, and set ``matched=True``
for an automatically terminated feed. The guide takes its material from the
device side, so the reference plane can coincide with a material change.
The port solves for the fields on the meshed cross-section and tracks each
requested mode across frequency. On a two-conductor line the TEM mode also
gives the circuit impedance. One driven mode gives one S-matrix column.
Check ``power_wave_valid_S`` before using its magnitude to calculate power.

The horn driver sets ``matched=True`` to generate its feed extension
and PML from the aperture triangles. The same vector mode solver treats
the rectangular guide and the coaxial feed.

``VoltageSource`` and ``TransmissionLine`` accept a named physical
gap volume with ``gap=``; with a point alone the containing tetrahedron defines
the gap. The recorded response for a point-defined terminal can therefore
change with mesh refinement. The line uses its matched semi-infinite terminal
relation, with prescribed incident voltage at the DG gap and current positive
into the device. A hard voltage source enforces the volume-averaged gap voltage
and samples the constraint current when a Maxwell RHS is available. Use a
smooth waveform for its impedance spectrum. The terminal and line spectra
apply a 40 dB incident-amplitude floor.

``NTFFSurface``, ``NTFFFrequencyTransform`` and
angular far-field requests integrate DG traces in a homogeneous, lossless
exterior. Both standalone and coupled models can record these fields.
In a coupled model, add each source and monitor to the region that owns
it. DG-owned port and NTFF results appear in the ``dgtd`` HDF5 group.

Standalone domains support ``time_integrator="rk4"``, ``"ab3"`` or
``"lts-ab3"``. A DGTD subgrid supports ``"verlet"`` or ``"lts-verlet"``.
Each method handles hard and resistive sources, modal ports, rational
networks, plane-wave injection and impedance walls. With local time
stepping, ``lts_levels`` accepts integers from 1 through 4 (default 4).
All levels synchronize at output times. The ``/dgtd/element_time_stride``
dataset gives the multiplier 1, 2, 4 or 8 per tetrahedron.
Read the fine step from ``integration_dt`` for standalone AB3 or ``dt``
for a subgrid. All elements in one gap advance together on the fast clock.

Standalone ``PMLThickness(thickness_m=...)`` specifies physical absorber depth
on the six sides in x0, y0, z0, xmax, ymax, zmax order. The standalone UPML
uses the CAD domain's rectangular bounds, so include the absorber volume in
the mesh and keep ports and equivalent-current surfaces in the physical
interior. Legacy integer counts scale with median DG edge length. Specify
metres to hold absorber dimensions fixed through a mesh-refinement study.
In a coupled model the Yee host owns the exterior PML.

Horn antenna verification
"""""""""""""""""""""""""

The standalone driver in ``examples/dgtd/horn/run_dgtd.py`` defines a
22.86 × 10.16 mm air-filled rectangular feed and a 30 mm linear flare ending
at a 42 × 32 mm aperture. The dominant mode propagates along +z,
with its E-plane in yz and H-plane in xz. The DGTD eigenmode port solves the aperture on its triangular mesh
and uses a matched guide for termination. These commands run the broadband 3 ns models and
store complex feed reflection from 8 to 12 GHz and full-sphere patterns at
8, 9, 10, 11 and 12 GHz. Omit ``--gpu 0`` for Cython/OpenMP.

.. code-block:: console

    python examples/dgtd/horn/run_dgtd.py --gpu 0 --output runs/horn
    python -m examples.dgtd_subgrid.horn.dgtd_horn --gpu 0 --hybrid --output horn_five_band_hybrid
    python examples/dgtd/horn/run_fdtd.py --gpu 0 --output runs/horn

On Apple Silicon, run the standalone and embedded DGTD horns with Metal.

.. code-block:: console

    python -m examples.dgtd_subgrid.horn.dgtd_horn --metal --output horn_metal
    python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --metal --output horn_hybrid_metal

The standalone and embedded models fit the PEC walls with Gmsh triangles.
The embedded model couples the DG air box to a 2 mm Yee host. The full Yee
reference uses 0.635 × 0.635 × 1 mm cells and a staircase flare. Its open
aperture at the last axial cell is 41.91 × 31.75 mm. The matched port
also clears the feed-width column behind the port. In the DG and FEM models
the finite feed has a PEC back and exterior air behind it. These differences
matter when comparing a deep reflection minimum or a rear radiation null.

The COMSOL RF reference uses quadratic Nédélec fields, cubic geometry
and a spherical PML. Adaptive refinement at 8.4 GHz sets the mesh for
the ten-frequency sweep. The comparison uses absolute directivity and
the common feed reference plane. See ``examples/dgtd/horn`` for the 5°
cuts, complex reflection, mesh checks and solve times.

Setting up a DGTD subgrid
"""""""""""""""""""""""""

A ``SubGridDGTD`` resolves a localized scatterer on a tetrahedral mesh.
The six box faces share tangential electric edges with the host.
The DGTD subgrid advances these edges and the adjacent Yee magnetic
samples on the finer DG time step. The rest of the host retains its
own time step. See :doc:`DGTD_subgrid_theory` for the
Whitney projection and the time-discrete energy balance.

Put the exterior PML and background material on the main scene. Keep
the Yee background homogeneous and isotropic
on the shared electric edges and in the one-cell layer just outside the
box. Geometric Whitney coupling supports finite, nonnegative electric and
magnetic conductivities there. A Debye, Lorentz or Drude background
requires the same material properties and poles on both sides of every
coupling face. Shared electric edges advance that polarization on the
fine clock. For a calibrated nondispersive conductive medium,
:ref:`automatic matching <dgtd-interface-matching>` can also adjust the
electric storage and the tangential trace. Only the DG mesh defines the
material inside the box.
The DG interior supports electric and magnetic conductivity, diagonal
anisotropy in Cartesian coordinates and multipole Debye, Lorentz or
Drude electric dispersion. Use one material ID for an isotropic solid or
three IDs for its x, y and z components. Name ideal walls ``pec`` or
``pmc``. For a finite-conductivity wall, register a ``SurfaceImpedance``
on the subgrid and use its ID on the corresponding physical surface.

The :doc:`DGTD_subgrid` tutorial uses a 3 mm radius sphere with
relative permittivity 3. The Gmsh physical volume ``dielectric`` selects
its material. A ``materials`` mapping on ``GmshGeometry`` can override a
physical volume name. Fragment adjacent solids so their common interface
has a single set of triangular faces. Each exterior triangle belongs to
a named physical surface. A tagged internal PEC or PMC surface acts as an
opaque, two-sided sheet.

**Physics-controlled mesh sizing.** Set ``max_frequency`` in Hz to the highest
frequency the calculation should resolve. For the 6 GHz Ricker pulse in the
example, the chosen upper frequency is 18 GHz. Gmsh sizes each physical volume
using its material on the subgrid. For an isotropic, nondispersive
material, the bulk target at the upper frequency is
:math:`h=\lambda_\mathrm{phase}/N`, where :math:`\lambda_\mathrm{phase}=2\pi/\mathrm{Re}(k)`
includes electric and magnetic conductivity. In lossless media this gives
:math:`\lambda_0/\sqrt{\epsilon_r\mu_r}`. The ``normal`` preset uses
:math:`N=5` for all field degrees. Set ``elements_per_wavelength`` to override it.
The quadratic target follows the 3D guidance for
`COMSOL's time-explicit electromagnetic interface <https://doc.comsol.com/6.4/doc/com.comsol.help.rf/rf_ug_radio_frequency.07.071.html>`_.
The following defaults are gprMax choices.

At a material jump, the surface target is ``interface_factor`` (default 0.6)
times the smaller adjacent bulk target. PEC and PMC faces use the same
rule with the surrounding meshed media.
Curved features request at least ``curvature_points`` (default 24) elements per
full circle. Sizes grow out from the meshed curves and triangles according to
:math:`h_b+(g-1)d`, where :math:`h_b` is a sampled boundary size, :math:`d` is
the distance to its sample, and :math:`g` is ``growth_rate`` (default 1.4).
This controls the target field. Actual neighboring tetrahedron sizes depend
on their shape and connectivity. Volume optimization improves the poorest
tetrahedra, whose insphere diameters govern the explicit time step. gprMax
uses Gmsh's native optimizer and also Netgen when available for closed volumes
without embedded entities. The fitted material faces and any fixed Yee face
triangulations serve as constraints.

Finer CAD point sizes, curvature settings, and background size fields can
resolve additional geometric features such as a narrow gap. Physics sizing
clears the CAD minimum-size floor so that it can resolve shorter wavelengths.
To run a short P1 pilot before the final solve, set ``mesh_refinement=True``
on ``DGTDSolver``. The production mesh retains the requested preset and
size limits. See :ref:`dgtd-mesh-refinement` for the inset example,
the ``DGTDMeshRefinement`` controls and the HDF5 output.

Use ``DGTDMesh(preset=None)`` to keep the sizes specified in the CAD file. An existing ``.msh`` is always
imported directly. COMSOL also documents separate
`curvature, growth and narrow-region controls <https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_mesh.24.85.html>`_.

.. figure:: ../../images_shared/dgtd_physics_sphere_section.png
   :alt: Sections through two tetrahedral meshes of the same dielectric sphere and its rectangular Yee grid.

   Section through the 3 mm radius example at :math:`x=42.071` mm. Physics
   sizing increases the number of sphere facets from 78 to 454. Both meshes
   have the same 1,728 coupling triangles on the 1 mm Yee lattice.

**Coupling and time step.** The subgrid projects the Whitney trace
over each intersection of a DG triangle and a Yee tile.
The transposed cross-mass returns the magnetic surface current. The
:ref:`time integrator <dgtd-subgrid-integrator>` advances the DG fields,
shared electric edges and adjacent Yee magnetic samples together. Set
``TimeStepStabilityFactor(f=0.5)`` on the host for the example.
The subgrid's ``DGTDSolver(courant=...)`` scales both the element and
shared-edge step estimates (default 0.75). The solver chooses an integer
number of equal substeps per Yee half step that satisfy both estimates
and any port backing limit.

**Outputs.** A geometry-only run writes ``<output>.dgtd.msh`` in the input
CAD units. Supply the same scale and origin on reimport. The ``/dgtd``
HDF5 group contains vertices in global metres, connectivity, physical groups,
materials, mesh hash and integration settings. The ``coupling`` and
``yee_exchange`` attributes both read ``"dgtd_subgrid"``. The ``dt`` and
``substeps_per_half_step`` attributes specify the DG substep in seconds
and its count per host half step. The shared-edge limit in seconds is
``edge_dt_limit``. The Verlet filter coefficient in seconds squared is
``exchange_filter_s2``, which is zero when filtering is inactive.
In the same group, ``mesh_mode`` records how the mesh was obtained.
For a physics-sized CAD mesh, ``mesh_sizing`` records the sizing
parameters, each material's phase wavelength and target size, and the
minimum signed inverse condition number of the tetrahedra before and
after volume optimization.

Preview an interface-matched mesh in Gmsh with
``python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --match-yee --geometry-only --output sphere``,
then open ``sphere.dgtd.msh``. Run the example on CUDA with
``python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --gpu 0 --order 4``.
Replace ``--gpu 0`` with ``--metal`` for Apple Silicon or omit it for OpenMP.
