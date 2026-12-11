********************************
Theory of the Yee–DGTD interface
********************************

With direct coupling, the tetrahedral solver needs an electric trace. The
neighboring Yee edges need the magnetic circulation along the part of
their dual contour that lies inside the subgrid. The interface uses the
same surface integral for both operations. This permits the two meshes
to have different face partitions. See :doc:`DGTD_subgrid` for the
geometry and API, and :doc:`DGTD_theory` for the element equations.

Projecting electric fields onto a triangular face
=================================================

Let :math:`e` contain the tangential Yee electric edge values on the six
sides of the subgrid. On a given face tile, two edge functions interpolate
each tangential component linearly in the transverse coordinate. For a DG
triangle :math:`f`, write :math:`\ell_i` for its scalar trace basis and
:math:`w_j` for the corresponding component of a Yee edge function. The
face and cross-mass matrices are

.. math::

   (M_f)_{ik}=\int_f\ell_i\ell_k\,dA,\qquad
   (B_f)_{ij}=\sum_{\text{tiles } T}
        \int_{f\cap T}\ell_i w_j\,dA,\qquad
   P_f=M_f^{-1}B_f .

The assembly clips the triangle to each intersecting tile and integrates
over the intersection polygons. The projection is applied independently
to each tangential component. This is an :math:`L^2` Galerkin projection.
The square interpolation matrix in the reference element constructs its
nodal basis once per order. On a Yee-matched mesh the same formula
applies with each triangle contained in one tile.

The projected electric trace is :math:`p_f=P_f e`. The DG current
:math:`q^*` returns a load :math:`B_f^Tq^*=P_f^T M_f q^*` on the Yee
edges. Thus the two descriptions assign the same power to a projected
field and an arbitrary current,

.. math::

   e^T B_f^T q^* = p_f^T M_f q^* .

The Yee update divides this load by the electric edge mass :math:`M_e`.
That mass uses the fraction of the dual volume exterior to the subgrid,
including at box edges and corners. Using a full Yee dual volume at
those locations would change the interface work. For background on
mass-compatible nonconforming projections in a wave problem, see
`Kozdon and Wilcox <https://arxiv.org/abs/1410.5746>`_.

Alternating flux at the Yee boundary
====================================

The numerical electric trace comes from the Yee edges. The current comes
from the interior DG magnetic field, with the normal pointing out of the
DG box,

.. math::

   E^*=p_f,\qquad q^*=-\mathbf n\times\mathbf H_D.

This alternating choice makes the DG work on each face equal and
opposite to the work on the Yee edges. The contribution of the coupling
surface to the semidiscrete energy rate is

.. math::

   \dot{\mathcal E}_{\Gamma}
      =\sum_f\left(e^T B_f^T q^* - p_f^T M_f q^*\right)=0 .

Upwind fluxes between adjacent DG tetrahedra, material loss, impedance
walls and absorbing layers each contribute separately to the energy rate.

Host timing and the discrete work
=================================

Write :math:`b` for the electric edge rate due to the exterior Yee magnetic
circulation at the host midpoint, and :math:`\Delta t` for the host step.
The symmetric exchange first adds
:math:`k=\Delta t\,b/2` to the electric edges. The DG and edge fields
advance together with the internal operator, then the exterior adds
:math:`k` again. The work of these two increments is exactly

.. math::

   W_{\Gamma}=\Delta t\left(\frac{e^n+e^{n+1}}{2}\right)^T M_e b .

The exterior leapfrog magnetic energy uses the cross-time product
:math:`(H^{n-1/2})^T M_h H^{n+1/2}/2` and contributes the opposite work.
The host CFL condition and the internal time-integration error still
apply. The measured amplitude decay is documented in
:ref:`dgtd-subgrid-ringdown`.

Direct-flux subcycling
======================

For RK4 let :math:`h_{\rm lim}` be the smaller permissible interval from
the element and edge rates. The subgrid divides a host half step into

.. math::

   m=\max\!\left(1,\left\lceil\frac{\Delta t}{2h_{\rm lim}}\right\rceil\right),
   \qquad h=\frac{\Delta t}{2m}.

Each substep advances the DG field and the boundary electric edges. For
two-rate AB3 the tiers synchronize at each half step, with elements
touching the interface and the shared electric edges constrained to a
compatible rate. After the first edge increment of each host step, RK4
rebuilds the AB histories. This uses two fine steps for uniform AB3 and
four when a slow tier is present. If the host step contains only these
startup steps, RK4 advances the full interval.

Two-surface Huygens exchange
============================

The host and the tetrahedral mesh overlap. Both the inner and outer boxes
must be unions of complete interior triangular faces. On the inner surface the Yee
tangential fields supply a two-sided DG flux correction. For a face with
normal :math:`\mathbf n`, background impedance :math:`Z` and interpolated
host traces :math:`\mathbf E_Y,\mathbf H_Y`, define

.. math::

   \delta q = \frac{\mathbf E_{Y,t}}{2Z}
              + \frac{\mathbf n\times\mathbf H_Y}{2}.

Apply the face lift to :math:`(\delta q/\epsilon,
-Z\mathbf n\times\delta q/\mu)`, with opposite trace signs on the
two sides. Spatial interpolation uses the staggered location of each Yee
component. At time fraction :math:`c` of a coarse step, electric traces
use weights :math:`(1-c,c)` at the electric endpoints. Magnetic traces
use :math:`(1/2-c,1/2+c)` on the preceding and current half-step samples.
This extrapolates the magnetic trace over the latter half of the step.

At the outer surface let :math:`M` be one outside the box and zero inside,
evaluated independently at each Yee component. For the Yee curl :math:`C_h`,
the correction :math:`M C_h U-C_h(MU)` acts only on stencils crossing the
surface. Evaluate :math:`U` from the DG polynomial at the actual staggered
positions. The integer-time DG electric field corrects the host magnetic
update. The half-step magnetic field corrects the electric update. Beyond
the outer surface, outward waves enter the local DG absorbing layer.
The overlapping fields use different transfer operators on the two
surfaces. Their late-time behavior is measured in :ref:`dgtd-subgrid-ringdown`.

The inner-surface transfer samples a weighted mean
of neighboring Yee values before trilinear interpolation. The weights
:math:`(1/4,1/2,1/4)` act along each coordinate axis, giving the Fourier
multiplier :math:`\prod_j\cos^2(k_j\Delta x_j/2)`. It preserves a constant
and suppresses grid-scale waves. It also attenuates physical waves as
their wavelength approaches the grid spacing. The outer surface still
uses DG polynomial evaluation at the staggered Yee stencil locations.

The automatic absorbing layer uses a cubic spatial profile in each
coordinate direction. Within element :math:`K` it takes the nodal mean of the sum
of the three directional damping rates, :math:`a_K\geq0`, and adds
:math:`-a_K E` and :math:`-a_K H` to Maxwell's equations. The resulting
contribution to the semidiscrete element energy is :math:`-2a_K U_K`.
Electric and magnetic losses preserve the intrinsic impedance. Reflection
can still occur at oblique incidence or from the finite layer and its cap.

Testing the coupled update
==========================

The ``testing/dgtd/subgrid_stability/run_dgtd.py`` case excites a closed PEC cavity
with a finite pulse and samples the host and subgrid field energies
throughout the ringdown. The two energies are reported separately. Their
sum includes the interior Yee samples of the direct subgrid or both
fields in the Huygens overlap. The ``testing/dgtd/subgrid_pec_sphere``
benchmark measures angular scattering error against Mie theory over a
shorter record.

For the role of discrete interface work in three-dimensional Yee
subgridding, see `Bekmambetova, Zhang and Triverio
<https://doi.org/10.1109/TAP.2018.2869617>`_. Bérenger examined late-time
growth and filtering in `Huygens subgridding
<https://www.sciencedirect.com/science/article/pii/S0021999111002075>`_.
`Kopriva, Winters and Nordström <https://doi.org/10.1016/j.jcp.2024.113508>`_
analyzed overset DG grids and tested penalties proportional to the field
difference in the overlap. Applying that construction to staggered Yee
fields and tetrahedral DG fields would require a shared overlap energy and
compatible transfers in space and time.
