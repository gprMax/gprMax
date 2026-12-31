How DGTD resolves a feed
========================

For a 3D voltage source, transmission line or network terminal, give
DGTD the physical ``gap`` and direction when known. Otherwise the
solver creates a :ref:`square current column <dgtd-terminal-geometry>`.
Two endpoints set its length. One point centres a column of length
1/10 of the design free-space wavelength. The dimensions stay fixed
when DGTD changes the mesh. The default field order is P2. If you ask
for P1, the automatic sizing trial keeps P1.

Automatic local mesh sizing
----------------------------

With native 3D solids, standalone ``lts-ab3`` and more than one time
level, DGTD checks the layer of tetrahedra touching the sides of each
feed. The check covers both automatic volumes and tagged gaps. It uses
the largest outward distance from each side face to the neighbouring
cell's vertices. The reference radius is that of a circle with the
same area as the gap. End caps and the length along the feed axis do
not contribute to this distance.

When the ratio exceeds the 1% radial criterion below, the solver tries
one local reduction in element size. It targets 60% of the worst
distance for that feed, subject to ``min_size``. It keeps the new mesh
only when all of these conditions hold.

* The worst ratio falls by at least 5% and no other feed becomes
  worse above the criterion.
* Each represented area agrees to within 0.1% on the two meshes.
* The number of cells, estimated work per unit of simulated time and
  inverse fine time step each grow by at most a factor of two.

This is a geometric estimate. It does **not** guarantee a 1% error
in the fields, impedance or S11. The trial uses the actual LTS stride
map, with driven cells on the fine step. It runs before time stepping
and needs no pilot transient. Look under ``/dgtd/feed_refinement``
for the decision, reason and available before-and-after estimates.
See the :ref:`dipole and shunt tests <cst-feed-study>` for both outcomes.

DGTD skips this trial for coupled subgrids, imported CAD and meshes,
STEP assemblies, eigenmode ports, prescribed local order maps and
explicit pilot refinement. It also skips remeshing when the mesh
limits leave no useful target or ``growth_rate`` is below 1.2.
For reproducing a particular fixed mesh use
``DGTDMesh(feed_refinement=False)``. All these runs still use the same
physical feed definition.

Why exterior resolution matters
--------------------------------

.. figure:: ../../images_shared/dgtd_feed_resolution.png
   :width: 820px
   :align: center

   On the left, the best fit to the exterior field on a single radial
   line. On the right, the best fit on the actual neighbouring cells
   of the dipole mesh. The two panels use different error measures.

.. list-table:: Largest radial span divided by radius for a relative minimax fit of the ideal exterior field
   :header-rows: 1
   :widths: 18 28 28 26

   * - Degree
     - 1% error
     - 2% error
     - Field nodes per tetrahedron
   * - P1
     - 0.328
     - 0.494
     - 4
   * - P2
     - 0.995
     - 1.400
     - 10
   * - P3
     - 1.974
     - 2.706
     - 20
   * - P4
     - 3.247
     - 4.396
     - 35
   * - P5
     - 4.809
     - 6.467
     - 56
   * - P6
     - 6.658
     - 8.916
     - 84

For example, take a 1 mm radius and a 1.5 mm span from the rim along
a ray. P2 misses the 1% target on that ray. P3 has enough freedom to
fit it. A very long edge parallel to the current does not enter this
radial estimate. Check angular variation, end effects and the actual
terminal response as well. These are **approximation limits** for a
particular local field, independent of DGTD time integration.

Field inside and outside the cylinder
-------------------------------------

Consider the straight part of an infinitely long uniform current column
of radius :math:`a` along z. In the magnetostatic limit, Ampère's law
gives

.. math::

   \mathbf H(x,y)=\frac{I}{2\pi}(-y,x,0)
      \begin{cases}
        a^{-2}, & r \le a,\\
        r^{-2}, & r > a,
      \end{cases}
   \qquad r^2=x^2+y^2.

The field is continuous at the rim but its radial derivative changes
sign. Within an affine tetrahedron each component of a DGTD field belongs
to :math:`\mathcal P_p(K)`, the space of polynomials of total degree at
most :math:`p`. It has :math:`(p+1)(p+2)(p+3)/6` scalar coefficients.
The ideal interior field is exactly linear in x and y. Outside, the
direction rotates and the magnitude decays as :math:`1/r`. A fitted
interface allows different polynomial derivatives on the two sides.
An element crossing the rim would have to fit both branches at once.

A zero-radius filament has a separate problem. Its magnetic energy
integral contains :math:`\int_0^b dr/r`. Increasing the degree cannot
supply a missing physical length scale. See :ref:`dgtd-feed-physics`
for the voltage convention and the role of terminal charge.

A sharp radial estimate
-----------------------

Restrict a polynomial of degree :math:`p` to a ray of length :math:`h_r`
starting at the rim. The best relative fit to :math:`1/r` minimises
:math:`\max_{a\le r\le a+h_r}|1-rP_p(r)|`. The residual has degree at
most :math:`p+1` and takes the value one at zero. Conversely, every such
residual defines a polynomial :math:`P_p`. Map the interval to
:math:`[-1,1]` with :math:`x(r)=2(r-a)/h_r-1`. The optimal residual is

.. math::

   R(r)=\frac{T_{p+1}(x(r))}{T_{p+1}(x(0))},\qquad
   e_p=\frac{1}{\cosh\!\left((p+1)\operatorname{arcosh}(1+2a/h_r)\right)}.

Here :math:`T_k` is a Chebyshev polynomial. Its scaled extrema alternate
at :math:`p+2` points. A smaller maximum error would make the difference
between residuals cross zero at least :math:`p+1` times in the interval
and once more at the origin, impossible for this degree. This is the
`Chebyshev minimax construction
<https://www2.stat.duke.edu/~mukee002/Lek-Heng/Golub_notes/notes16.pdf>`_
applied to the cylindrical field.

For a target relative error :math:`\epsilon`, define

.. math::

   B_p(\epsilon)=\frac{2}
   {\cosh\!\left(\operatorname{arcosh}(1/\epsilon)/(p+1)\right)-1}.
   \qquad h_r\le aB_p(\epsilon).

Equivalently, at a fixed radial spacing the circular area that meets this
one-dimensional approximation criterion is at least
:math:`\pi(h_r/B_p)^2`. If the physical area is smaller, reduce
:math:`h_r` or increase :math:`p`. For a ray starting farther away,
replace :math:`a` by its starting radius. This explains why the sizing check starts at the first layer.

Angular variation on a tetrahedron
----------------------------------

For an element entirely outside the ideal cylinder, write
:math:`z=x+{\rm i}y`. The transverse field satisfies
:math:`H_y+{\rm i}H_x=I/(2\pi z)`. Expand about a nonzero point
:math:`z_c` in the transverse plane. A degree-p polynomial available
in the DGTD space is

.. math::

   P_p(z)=\frac{1}{z_c}\sum_{m=0}^{p}
       \left(1-\frac{z}{z_c}\right)^m,\qquad
   1-zP_p(z)=\left(1-\frac{z}{z_c}\right)^{p+1}.

For affine tetrahedra the largest distance from :math:`z_c` occurs at
a projected vertex. Thus :math:`q^{p+1}`, with
:math:`q=\max_i|z_i-z_c|/|z_c|`, bounds the relative error of this
particular polynomial. The estimate is useful for :math:`q<1`.
For a 1% target the sufficient values are :math:`q\le 0.215` at P2
and :math:`q\le 0.316` at P3. This is conservative. An optimal fit can
do better, particularly on elongated cells. For curved elements the
mapping must also be taken into account.

Measure the actual local approximation
---------------------------------------

Run the :download:`projection diagnostic
<../../testing/validation/feed_polynomial.py>` on a standalone 3D
solution with a tagged, convex prismatic transmission-line gap and an
affine mesh. Select the one-based HDF5 line index with ``--port``.

.. code-block:: console

   python -m testing.validation.feed_polynomial round_dgtd/simulation.h5 --port 1 --degree 28 --csv projection.csv

The diagnostic reads only the mesh. It integrates the static field of
an infinite **polygonal** current column with the actual meshed cross
section. The transverse field follows from the area integral of the
two-dimensional Biot–Savart kernel. Integration by parts reduces it to
a sum of line integrals of log distance along each polygon side. The
script projects both transverse components onto the solver's simplex
basis by weighted least squares. It reports

.. math::

   \eta_p(D)=\frac{\left(\sum_{K\subset D}
     \|\mathbf H-\Pi_p\mathbf H\|_{L^2(K)}^2\right)^{1/2}}
     {\|\mathbf H\|_{L^2(D)}}.

Here :math:`D` is either the feed or the first exterior layer of
tetrahedra sharing a side face with it. The CSV includes the largest
individual cell error and the transverse spans relative to the
equal-area radius. These spans include angular extent. They are distinct
from the radial ray length in the first table.

.. list-table:: Relative magnetic-field projection error on the 6 mm dipole mesh
   :header-rows: 1
   :widths: 35 15 15 15 20

   * - Cross section
     - Region
     - P1
     - P2
     - P3
   * - 16 sides, 3.057 mm²
     - Inside
     - 0.241%
     - 0.168%
     - 0.099%
   * - 16 sides, 3.057 mm²
     - Outside
     - 2.803%
     - 0.495%
     - 0.119%
   * - Square, 3.057 mm²
     - Outside
     - 6.712%
     - 1.618%
     - 0.531%
   * - 16 sides, 6.888 mm²
     - Outside
     - 2.726%
     - 0.464%
     - 0.107%
   * - Square, 6.888 mm²
     - Outside
     - 4.518%
     - 0.758%
     - 0.289%

The 6 mm value is the global maximum size setting. The local tessellation
varies with the shape. The square and the polygon therefore differ in
both field and element shapes. A polygon also explains the small nonzero
interior P1 error. The exact linear interior result holds for a circular
column. See the :download:`P1–P6 projections
<../../testing/validation/feed_polynomial.csv>` and the
:ref:`dipole study <cst-feed-study>` for the underlying measurements.

Using a higher local order
--------------------------

Use :ref:`local field orders <dgtd-hp>` with the higher degree as the
ceiling and the lower degree on the ordinary cells. With P2 and P3 the
number of scalar coefficients doubles on each promoted tetrahedron.
The maximum degree also applies to protected cells such as absorbing
layers, terminal supports and Yee contacts. Increasing the ceiling can
therefore raise the total cost appreciably even for a small feed.

Keep the CAD, radius, number of polygon sides, geometry order, UPML and
time window identical when comparing two degree maps. Inspect
``/dgtd/hp/orders`` and ``/dgtd/hp/protected`` in the output. The
:ref:`cavity test <cst-feed-study>` includes displacement current and
provides an independent check. In an antenna the end charges, fringing,
conductor corners and return current require a separate S-parameter
convergence test.

Choosing the order with a time-step budget
------------------------------------------

For a P1 background, check the **exterior** cells first. At the 1%
radial target P1 suffices for :math:`h_r/a\le 0.328`. P2 can help
between 0.328 and 0.995. Beyond that, consider a better-shaped mesh or a
higher local order. For polygonal or square gaps use the projection
diagnostic to check the estimate. Keep P2 where it already resolves
the field. A polynomial increase can improve a near-field probe
without appreciably changing an S-parameter.

There is no automatic first-layer promotion. Check the response of the
full solver. In the :ref:`cylindrical cavity <cst-cavity>`, changing only
the first exterior layer from P1 to P2 increased the error in its
magnetic probes, while using P2 throughout reduced it. Check the mesh
frequency limit of the background before spending extra work near the
source.

For each proposed order map, compare the stable fine step, the actual
strides and the number of active field coefficients. For an affine,
lossless, isotropic tetrahedron in a homogeneous medium the wave limit is

.. math::

   \Delta t_{{\rm wave},K}=\frac{C D_K}{v_K(p_K+1)^2},\qquad
   D_K=\frac{6\,{\rm vol}(K)}{\sum_{F\subset\partial K}|F|}.

Here :math:`C` is the Courant factor, :math:`v_K` the wave speed and
:math:`D_K` the insphere diameter. At fixed shape, P1 to P2 multiplies
this cell's wave limit by :math:`4/9` and P2 to P3 by :math:`9/16`.
The global effect depends on which cell limits the step. Curvature,
material response, trace terms, terminal loading and the PML can
tighten the limit.

For a conforming uniform column in a homogeneous dielectric, the
magnitude of the instantaneous voltage rate per ampere is
:math:`\beta=L/(\varepsilon A)`. This follows by integrating
:math:`\partial_t E_z=-I/(\varepsilon A)` over the same gap used to
measure voltage. For standalone AB3 a finite positive source or line
resistance :math:`R` contributes :math:`\beta/R` to the explicit
damping rate on every terminal cell. Even before the other rates are
added, this gives the necessary condition

.. math::

   \Delta t_{\rm fine}\le\frac{\varepsilon A R}{2L}.

For example, a 4 mm vacuum gap with 3.057 mm² cross section and a
50 Ω line gives a load-only bound of about 169 fs. Both measured fine
steps in the :ref:`dipole comparison <cst-feed-study>` are much smaller.
This load bound does not apply to an ideal voltage constraint, a
general rational network or the subgrid's midpoint circuit update.

With ``lts-ab3`` and :math:`N` levels, a cell advances at most
:math:`2^{N-1}\Delta t_{\rm fine}` per update. The four-level maximum
gives strides 1, 2, 4 and 8. The feed stays on stride 1. If bulk cells
already use stride 8, a smaller fine step means more bulk updates too.
Compare ``integration_dt`` and ``element_time_stride`` under ``/dgtd``.
A useful estimate of work per unit simulated time is
:math:`\sum_K w_K/(s_K\Delta t_{\rm fine})`, where :math:`s_K` is
the assigned stride and :math:`w_K` estimates work per update. Active
field coefficients provide a first estimate. Actual face and device
costs depend on the order map.

Standalone ``ab3`` and ``rk4`` advance the entire mesh at one step.
Consider ``lts-ab3`` for small feeds. For a Yee-coupled DGTD subgrid
choose ``lts-verlet``. A small or high-order element can increase the
number of DGTD substeps per Yee step. The host clock stays fixed.
A larger physical contact can help when the model permits it. Preserve
the specified area when comparing orders or deciding whether to refine.

The :ref:`cavity study <cst-cavity>` shows that grading the mesh near
the rim can improve the local magnetic field while the impedance error
persists. The manual comparisons disable automatic feed sizing and
include runs exceeding the default work budget. The optional transient
mesh pilot has its own ``max_work_ratio`` setting (default 2).
