.. _dgtd-patch:

Tetrahedral DGTD patch
^^^^^^^^^^^^^^^^^^^^^^

Use a DGTD patch to resolve an object whose shape matters to scattering,
transmission or wall losses. The patch takes its geometry from Gmsh. The
surrounding Huygens subgrid and the main grid use their Cartesian Yee meshes.
Install the optional mesher from the repository root with
``python -m pip install -e ".[dgtd]"``. For NVIDIA CUDA use
``python -m pip install -e ".[cuda,dgtd]"`` and the usual gprMax CUDA toolchain.

The supplied sphere example defines its air and dielectric volumes in
``examples/features/subgrids/dgtd_sphere.geo``. Its Python scene uses the
following arrangement. Gmsh coordinates are global. Here one CAD unit is a
millimetre and gprMax scene coordinates are in metres.

.. code-block:: python

    patch = gprMax.DGTDPatch(
        "examples/features/subgrids/dgtd_sphere.geo",
        order=2, length_scale=1e-3, match_yee=True,
        mesh_sizing=gprMax.DGTDMeshSizing(max_frequency=18e9),
    )
    fine = gprMax.SubGridHSG(
        p1=(0.030,) * 3, p2=(0.054,) * 3, ratio=3, id="fine", dgtd=patch,
    )
    fine.add(gprMax.Material(er=3, se=0.005, mr=1, sm=0, id="dielectric"))
    fine.add(gprMax.Rx(p1=(0.042,) * 3, id="inside"))
    scene.add(fine)
    gprMax.run(scenes=[scene], outputfile="sphere", subgrid=True, autotranslate=True)

**Geometry and boundary conditions.** Define each isotropic, nondispersive
medium as a Gmsh physical volume. The name selects a material on the subgrid.
The optional ``materials={"CAD name": "material ID"}`` mapping overrides the
name. Electric and magnetic conductivity may be finite and nonnegative.
Fragment adjacent CAD solids so their interface is a shared set of triangular
faces. The solver obtains ordinary material interfaces from face connectivity.

Each exterior triangle must have a named physical surface. Use ``yee`` for the
six sides of the coupling box, ``pec`` or ``pmc`` for a perfect wall, or an
impedance ID for a passive scalar SIBC. A tagged wall between two meshed
volumes acts as an opaque, two-sided sheet. To model a solid conductor by its
surface, cut the metal volume from the computational domain and tag the faces
of the resulting hole. For example, use ``boundaries={"metal": "copper"}`` on
the patch and register the fit on the subgrid:

.. code-block:: python

    fine.add(gprMax.SurfaceImpedance(
        id="copper", preset="copper", fit_frequency_range=(1e9, 10e9), fit_order=3,
    ))

The solver supports field polynomial degrees 1 through 4 on straight-sided
tetrahedra. Curved material and wall surfaces have triangular facets. Refine
those facets to check geometric convergence, independently of field degree.
Keep at least one fine Yee cell between the DG box and every Huygens inner
surface. Use a homogeneous Yee background across the box and its one-cell
collar. Put sources, modal apertures and PMLs outside this region. Ordinary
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
Omit ``mesh_sizing`` for the CAD sizing alone. An existing ``.msh`` is always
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

Set ``time_integrator="lts-ab3"`` on ``DGTDPatch`` for two-rate third-order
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

Testing of the Yee-DGTD interface is ongoing.
