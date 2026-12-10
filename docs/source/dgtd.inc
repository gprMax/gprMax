.. _dgtd-subgrid-api:

DGTD domains and subgrids
^^^^^^^^^^^^^^^^^^^^^^^^^

For a runnable antenna and CAD workflow, see :doc:`DGTD` and :doc:`DGTD_subgrid`.
The element equations and the interface work balance are in :doc:`DGTD_theory`
and :doc:`DGTD_subgrid_theory`.

Geometry-first domain and subgrid API
"""""""""""""""""""""""""""""""""""""

Use ``DGTDDomain`` as the sole spatial domain of a standalone scene, or add a
``SubGridDGTD`` to a Yee scene or a ``SubGridHSG``. Each accepts the same
``GmshGeometry``, ``DGTDMesh`` and ``DGTDSolver`` children. Coordinates are
global metres. A standalone domain can cross the origin or lie entirely at
negative coordinates. For a Gmsh import, ``origin`` sets the global position
of the file's local zero after unit conversion. Optional region corners
``p1`` and ``p2`` verify the placed mesh bounds. An imported mesh supplies
its own extent when they are omitted. See :ref:`dgtd-api-reference` for
the argument tables.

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
remap CAD names to model names. Build shared faces with conformal CAD
operations such as ``BooleanFragments``. A premeshed ``.msh`` can be imported
by omitting ``DGTDMesh``. Select a ``.geo`` input to change mesh controls.

For a DGTD subgrid, tag the six rectangular exterior faces ``yee`` and
place them on Yee lattice planes. ``DGTDMesh(match_yee=True)`` requests two
Gmsh triangles per Cartesian face tile. With the default ``False``, the
coupler integrates over triangle--tile intersections. Keep one host cell
between the subgrid and the Huygens inner surface or main-grid boundary/PML.

.. code-block:: python

    subgrid = g.SubGridDGTD(id="inclusion", interface_flux="characteristic",
                          interface_time="symmetric")
    subgrid.add(g.GmshGeometry("examples/features/subgrids/dgtd_sphere.geo",
                             length_scale=1e-3))
    subgrid.add(g.Material(id="dielectric", er=4, mr=1, se=0, sm=0))
    subgrid.add(g.DGTDMesh(preset="normal", max_frequency=18e9, match_yee=True))
    yee_scene.add(subgrid)  # Or huygens_grid.add(subgrid) and yee_scene.add(huygens_grid).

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
The solver defaults to P2 and RK4. P1 through P4 are supported. Set the run
device with the usual ``g.run(..., gpu=[0])`` for CUDA or omit ``gpu`` for
Cython/OpenMP.

The :ref:`eigenmode port <dgtd-eigenmode-port>` uses ``EigenmodeBand``,
``EigenmodePort`` and ``EigenmodeExcitation``. Place the reference plane
across a straight section of the feed, point ``direction`` into the device,
and set ``pml_backing`` to the thickness of the absorbing termination.
The port solves for the fields on the meshed cross-section and tracks each
requested mode across frequency. On a two-conductor line the TEM mode also
gives the circuit impedance. One driven mode gives one S-matrix column.
Check ``power_wave_valid_S`` before using its magnitude to calculate power.

The horn driver uses a ``VirtualWaveguide`` to generate its feed extension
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
exterior. For a coupled region, native port and NTFF results appear inside
its ``dgtd`` HDF5 group. Coupled native sources use RK4. Coupled regions
excited from the Yee grid also support uniform and two-rate AB3.

Standalone domains support ``time_integrator="rk4"``, ``"ab3"`` or
``"lts-ab3"`` with finite-resistance terminals. Eigenmode ports and hard
voltage constraints require RK4. The two-rate solver synchronises both
tiers at the output interval and records the fine step as ``integration_dt``
in the HDF5 ``dgtd`` group. ``element_time_stride`` contains one or two per
tetrahedron. Multi-element lumped terminals share the fast clock. The
solver integrates applied waveforms over each local step with two-point
Gaussian quadrature.

Standalone ``PMLThickness(thickness_m=...)`` specifies physical absorber depth
on the six sides in x0, y0, z0, xmax, ymax, zmax order. The standalone UPML
uses the CAD domain's rectangular bounds, so include the absorber volume in
the mesh and keep ports and equivalent-current surfaces in the physical
interior. Legacy integer counts scale with median DG edge length. Specify
metres to hold absorber dimensions fixed through a mesh-refinement study.
In a coupled model the Yee host owns the exterior PML.

Horn antenna verification
"""""""""""""""""""""""""

The standalone driver in ``testing/dgtd/horn/run_dgtd.py`` defines a
22.86 × 10.16 mm air-filled rectangular feed and a 30 mm linear flare ending
at a 42 × 32 mm aperture. The dominant mode propagates along +z,
with its E-plane in yz and H-plane in xz. The DGTD eigenmode port solves the aperture on its triangular mesh
and uses a virtual guide for termination. These commands run the broadband 3 ns models and
store complex feed reflection from 8 to 12 GHz and full-sphere patterns at
8, 9, 10, 11 and 12 GHz. Omit ``--gpu 0`` for Cython/OpenMP.

.. code-block:: console

    python testing/dgtd/horn/run_dgtd.py --gpu 0 --output runs/horn
    python -m examples.features.subgrids.dgtd_horn --gpu 0 --hybrid --output horn_five_band_hybrid
    python testing/dgtd/horn/run_fdtd.py --gpu 0 --output runs/horn

The standalone and embedded models fit the PEC walls with Gmsh triangles.
The embedded model couples the DG air box to a 2 mm Yee host. The full Yee
reference uses 0.635 × 0.635 × 1 mm cells and a staircase flare. Its open
aperture at the last axial cell is 41.91 × 31.75 mm. The virtual waveguide
also clears the feed-width column behind the port. In the DG and FEM models
the finite feed has a PEC back and exterior air behind it. These differences
matter when comparing a deep reflection minimum or a rear radiation null.

The COMSOL RF reference solves the
frequency-domain electric-field equation with quadratic Nédélec edge elements
and a spherical PML. Five-degree cuts, complex reflection and solve times for the three
standalone solvers are in ``testing/dgtd/horn``. Testing of the Yee–DGTD
subgrid is ongoing.
The comparison uses absolute directivity and the common feed reference plane.

Setting up a DGTD subgrid
"""""""""""""""""""""""""

Use a DGTD subgrid to resolve an object whose shape matters to scattering,
transmission or wall losses. The subgrid takes its geometry from Gmsh. It can
couple directly to the main Cartesian Yee grid or to a refined Yee grid
inside a Huygens subgrid.
Install the optional mesher from the repository root with
``python -m pip install -e ".[dgtd]"``. For NVIDIA CUDA use
``python -m pip install -e ".[cuda,dgtd]"`` and the usual gprMax CUDA toolchain.

The supplied sphere example defines its air and dielectric volumes in
``examples/features/subgrids/dgtd_sphere.geo``. Its Python scene uses the
following arrangement. One CAD unit is a millimetre and global gprMax
coordinates are in metres.

.. code-block:: python

    subgrid = gprMax.SubGridDGTD()
    subgrid.add(gprMax.GmshGeometry("examples/features/subgrids/dgtd_sphere.geo", length_scale=1e-3))
    subgrid.add(gprMax.DGTDMesh(max_frequency=18e9, match_yee=True))
    subgrid.add(gprMax.DGTDSolver(field_order=2))
    fine = gprMax.SubGridHSG(
        p1=(0.030,) * 3, p2=(0.054,) * 3, ratio=3, id="fine", dgtd=subgrid,
    )
    fine.add(gprMax.Material(er=3, se=0.005, mr=1, sm=0, id="dielectric"))
    fine.add(gprMax.Rx(p1=(0.042,) * 3, id="inside"))
    scene.add(fine)
    gprMax.run(scenes=[scene], outputfile="sphere", subgrid=True, autotranslate=True)

**Geometry and boundary conditions.** Define each medium as a Gmsh physical
volume. The name selects a material on the subgrid.
The optional ``materials={"CAD name": "material ID"}`` mapping overrides the
name. A tuple of three IDs in this mapping assigns a material per Cartesian
axis. A native bulk solid accepts the corresponding ``material_ids``
argument. The DG region uses the same conductivity, Debye, Lorentz and
Drude declarations as the standalone solver in :doc:`DGTD`.
Fragment adjacent CAD solids so their interface is a shared set of triangular
faces. The solver obtains ordinary material interfaces from face connectivity.

Each exterior triangle must have a named physical surface. Use ``yee`` for the
six sides of the coupling box, ``pec`` or ``pmc`` for a perfect wall, or an
impedance ID for a passive scalar SIBC. A tagged wall between two meshed
volumes acts as an opaque, two-sided sheet. To model a solid conductor by its
surface, cut the metal volume from the computational domain and tag the faces
of the resulting hole. For example, use ``boundaries={"metal": "copper"}`` on
the subgrid and register the fit on the subgrid:

.. code-block:: python

    fine.add(gprMax.SurfaceImpedance(
        id="copper", preset="copper", fit_frequency_range=(1e9, 10e9), fit_order=3,
    ))

The solver supports field polynomial degrees 1 through 4 on straight-sided
tetrahedra. Curved material and wall surfaces have triangular facets. Refine
those facets to check geometric convergence, independently of field degree.
Inside a Huygens subgrid, keep at least one fine Yee cell between the DG box
and every Huygens inner surface. Use a homogeneous Yee background across the box and its one-cell
collar. Keep host sources, host modal apertures and exterior PMLs clear of
the subgrid and collar. Put native DG sources and ports inside the subgrid. Ordinary
field receivers and snapshots can sample the DG fields inside the box.
If a sampling point lies exactly on a material jump, it takes the value
from the first containing tetrahedron. To resolve the two traces, place
receivers on the respective sides.

**Physics-controlled mesh sizing.** Set ``max_frequency`` in Hz to the highest
frequency the calculation should resolve. For the 6 GHz Ricker pulse in the
example, the chosen upper frequency is 18 GHz. Gmsh sizes each physical volume
using its material on the subgrid. At the upper frequency the bulk target is
:math:`h=\lambda_\mathrm{phase}/N`, where :math:`\lambda_\mathrm{phase}=2\pi/\mathrm{Re}(k)`
includes electric and magnetic conductivity. In lossless media this gives
:math:`\lambda_0/\sqrt{\epsilon_r\mu_r}`. The default is :math:`N=10/p` for
field degree :math:`p=1,\ldots,4`. Set ``elements_per_wavelength`` to override it.
The quadratic value of five follows the 3D guidance for
`COMSOL's time-explicit electromagnetic interface <https://doc.comsol.com/6.4/doc/com.comsol.help.rf/rf_ug_radio_frequency.07.071.html>`_.
The higher-order scaling and the following defaults are gprMax choices.

At a material jump, the surface target is ``interface_factor`` (default 0.6)
times the smaller adjacent bulk target. PEC, PMC and SIBC faces use the same
rule with the surrounding meshed media. Copper represented by an SIBC thus
uses the adjacent medium and the shape of the wall to size the surface.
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
Use ``DGTDMesh(preset=None)`` to keep the sizes specified in the CAD file. An existing ``.msh`` is always
imported directly. COMSOL also documents separate
`curvature, growth and narrow-region controls <https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_mesh.24.85.html>`_.

.. figure:: ../../images_shared/dgtd_physics_sphere_section.png
   :alt: Sections through two tetrahedral meshes of the same dielectric sphere and its rectangular Yee grid.

   Section through the 3 mm radius example at :math:`x=42.071` mm. Physics
   sizing increases the number of sphere facets from 78 to 454. Both meshes
   have the same 1,728 coupling triangles on the 1 mm Yee lattice.

**Coupling and time step.** Put the six coupling surfaces on fine Yee grid
planes. By default each surface triangle can intersect multiple Yee faces.
The code integrates the DG trace against each intersected tangential edge
function. It uses the same cross-mass matrix, transposed, to return the
magnetic surface current to the Yee electric edges. This pairs the two
spatial transfers in the discrete interface power. Set ``match_yee=True`` for
CAD coupling faces bounded by four straight Cartesian edges. Gmsh then
splits each Yee face into two matching triangles, and gprMax checks the mesh.
Interior tetrahedra remain unstructured in both cases.

An upwind Maxwell flux handles interior material jumps. By default a five-stage
fourth-order Runge–Kutta scheme advances the volume fields and boundary
electric edges within each fine Yee half step. The exterior magnetic
circulation is sampled at the Yee midpoint. The smallest element, fastest
wave speed, loss rates and polynomial degree determine the DG substep.
``courant`` scales its limit (default 0.75). A local matrix exponential
advances the impedance history using linearly varying outgoing
characteristics. On CPU the face and volume kernels use Cython/OpenMP. On
CUDA the field state, impedance history, and both transfers stay on the same
device as the surrounding grid. Geometry and sparse operators are built on
the host. The solver still allocates and updates the enclosing Yee arrays.

One CUDA warp advances a tetrahedron. It reads the neighbor traces, forms the
oriented face fluxes in shared memory, and applies the volume curl and face
lift in the same kernel. For P2 the curl is affine, so its four vertex values
determine its values at all ten nodes. The quadratic lift reuses sums over
the three face vertices and three edge midpoints. For P1, P3 and P4 the warp
applies the nodal reference matrices directly.

Set ``time_integrator="lts-ab3"`` on ``DGTDSolver`` for two-rate third-order
Adams–Bashforth integration. Select ``"ab3"`` for a uniform-step comparison.
Both use the same fine time step :math:`h` at the same ``courant`` (default
0.25 for AB3). The local CFL estimate uses the insphere diameter, material
wave speed, loss rate and field degree of each tetrahedron. Elements that
can take :math:`2h` advance once for every two updates of the fast elements.
The Yee boundary edges and all tetrahedra touching the Yee surface share
the fastest rate required there. Both tiers meet at each Yee half step.

RK4 startup supplies two prior samples at each tier's own step. At a shared
face, the fast elements use the interval means of a quadratic through the last
three slow traces. The slow elements use the mean of the two fast traces
integrated over the same interval. The linear upwind flux therefore transfers
equal and opposite integrated numerical flux across the face. Each impedance
face advances its own ADE state with a matrix exponential driven by the
quadratic outgoing characteristic. The surrounding Yee update is second order.

During an AB3 step CUDA reads the interval means from one array and writes the
next means to a second. Only nodes shared by different time tiers need extra
trace storage. The element kernel advances the fields, updates the histories
and produces the next trace in the same pass. A separate kernel integrates
the returning DG current on the Yee edges. When the CUDA driver supports
stream capture, the solver replays the repeating launch sequence as a graph.

**Direct coupling to the main Yee grid.** Add a DGTD subgrid directly to a scene to
remove the auxiliary Huygens grid. Define its Gmsh materials and impedance
models on the main grid. The rectangular coupling surface must lie on main-grid
planes, with one homogeneous exterior Yee cell clear of sources, walls and
PML. The triangles can cross Yee tile edges. For example, a direct version of
the sphere uses the following settings.

.. code-block:: python

    subgrid = gprMax.SubGridDGTD(interface_flux="characteristic", interface_time="held")
    subgrid.add(gprMax.GmshGeometry("examples/features/subgrids/dgtd_sphere.geo", length_scale=1e-3))
    subgrid.add(gprMax.DGTDMesh(max_frequency=18e9))
    subgrid.add(gprMax.DGTDSolver(field_order=2, time_integrator="lts-ab3"))
    scene.add(subgrid)
    scene.add(gprMax.Material(er=3, se=0.005, mr=1, sm=0, id="dielectric"))

The interface shares tangential Yee electric edges. Let :math:`e` denote
their field values, :math:`p=P e` their facewise :math:`L^2` projection,
:math:`E_t` the tangential DG electric trace, and
:math:`q=-\boldsymbol n\times H_D` the current for the outward DG normal.
The alternating flux uses :math:`E^*=p,\ q^*=q`. The characteristic flux
uses the same electric trace and sets

.. math::

   q^* = q + (E_t-p)/Z_D,\qquad Z_D=\sqrt{\mu_D/\epsilon_D}.

This preserves the outgoing DG characteristic :math:`E_t+Z_D q`. On each face
with mass matrix :math:`M_f`, the Yee edge equation receives
:math:`P^T M_f q^*`. Its mass includes only the exterior part of the Yee dual
volume. The combined semidiscrete interface contribution is therefore

.. math::

   \dot{\mathcal E}_\Gamma =
   -\sum_f (E_t-p)^T (M_f/Z_D)(E_t-p) \leq 0 .

The alternating flux gives zero in this identity. The characteristic flux adds
damping only to the projected electric jump. Both backends use the same
face law and preassembled return operator.

**Matching the work in time.** The default ``interface_time="held"`` supplies
the exterior Yee magnetic circulation throughout each host step. The DG/edge
solve then pairs that circulation with its time integral of the electric
edge field. The leapfrog exterior pairs it with the trapezoidal mean of the
two endpoints. Their difference can add or remove energy.
With ``interface_time="symmetric"``, let :math:`b` be the boundary electric
field rate from that circulation at :math:`n+1/2`. Add
:math:`k=\Delta t\,b/2` to the edges, advance the DG fields and edges together
under their internal operator, and add :math:`k` again. If the exterior edge
mass is :math:`M_e` and the two complete-step endpoints are
:math:`e^n,e^{n+1}`, the work of the two updates is exactly

.. math::

   W_\Gamma=\Delta t\,\left(\frac{e^n+e^{n+1}}{2}\right)^T M_e b .

The exterior leapfrog magnetic energy :math:`(H^{n-1/2})^TM_h H^{n+1/2}/2`
contains the opposite interface work. The resulting coupled energy change in a
closed lossless exterior is the change during the internal DG/edge solve.
Positivity of the exterior modified energy requires its Yee CFL bound. RK4
or two-rate AB3 introduces its own time-discretisation error. For AB3, both
tiers rebuild their histories with RK after the first edge update of each host step.

Related approaches include the 3D overlapping Yee layer of
`Wu et al. <https://aces-society.org/includes/downloadpaper.php?nf=23-8-2&of=ACES_Journal_August_2023_Paper_2>`_
and the energy-compatible interpolation used for Yee-to-Yee subgridding by
`Wang et al. <https://arxiv.org/abs/2202.10770>`_. Mass-compatible projection
between finite differences and triangular DG elements was analysed for the
acoustic wave equation by `Kozdon and Wilcox <https://arxiv.org/abs/1410.5746>`_.
The direct gprMax method
pairs a triangular DG face mass with the Yee edge transfer on one surface.

**Outputs.** A geometry-only run writes
``<output>.<subgrid id>.dgtd.msh`` in the input CAD units. Supply this file in
place of the ``.geo`` with the same ``length_scale`` and ``origin`` to
reuse its placement. The HDF5 vertices are in global metres.
For a DGTD subgrid on the main Yee grid, the mesh filename is ``<output>.dgtd.msh`` and its HDF5
group is ``/dgtd``. The attributes ``yee_host``, ``interface_flux`` and
``interface_time`` identify the coupling in both layouts.
Time-domain HDF5 output includes the tetrahedra, triangles, vertices in
metres, physical groups, material properties, impedance models, mesh hash
and integration settings under ``/subgrids/<id>/dgtd``.
The ``mesh_mode`` attribute records how the mesh was obtained. For a
physics-sized CAD mesh, ``mesh_sizing`` records the sizing parameters, each
material's phase wavelength and target size, and the minimum signed inverse
condition number of the tetrahedra before and after volume optimization.
For AB3, ``dt`` gives :math:`h`, and ``element_time_stride`` contains 1 or 2
for each tetrahedron in mesh order. The attributes ``fast_elements``,
``slow_elements`` and ``yee_time_stride`` summarize the partition.
Preview an interface-matched mesh in Gmsh with
``python -m examples.features.subgrids.dgtd_sphere --match-yee --geometry-only --output sphere``,
then open ``sphere.fine.dgtd.msh``.
Run the example on CUDA with
``python -m examples.features.subgrids.dgtd_sphere --gpu 0 --order 4``.
Omit ``--gpu 0`` to use OpenMP.

**Numerical background.** The tetrahedral operators follow the nodal Maxwell
DG formulation of `Hesthaven and Warburton <https://www.sciencedirect.com/science/article/pii/S0021999102971184>`_.
The RK4 integrator is from `Carpenter and Kennedy <https://ntrs.nasa.gov/citations/19940028444>`_.
The two-rate coefficients follow Table 4 of
`Grote and Mitkova <https://arxiv.org/pdf/1109.4480#page=11>`_.
For a discussion of the cost of volume differentiation, face lifting and
irregular neighbor reads on GPUs, see
`Klöckner et al. <https://arxiv.org/abs/0901.1024>`_.
For a DGTD subgrid inside ``SubGridHSG``, the outer coarse-to-fine Yee transfer uses
gprMax's switched Huygens exchange [HAR2021]_.
