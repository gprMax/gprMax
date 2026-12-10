********************************
Theory of the Yee–DGTD interface
********************************

At a DG boundary the tetrahedral solver needs an electric trace. The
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
to each tangential component. On a Yee-matched mesh the same formula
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

Alternating and characteristic fluxes
=====================================

Let :math:`E_t` be the interior tangential DG electric trace,
:math:`q=-\mathbf n\times H_D` the interior current with the outward DG
normal, and :math:`Z_D=\sqrt{\mu_D/\epsilon_D}`. The two implemented
choices set

.. math::

   E^*=p_f,\qquad
   q^*=q+\alpha(E_t-p_f)/Z_D,\qquad
   \alpha=\begin{cases}
      0 & \text{alternating},\\
      1 & \text{characteristic}.
   \end{cases}

For :math:`\alpha=1` the outgoing DG characteristic satisfies
:math:`E^*+Z_D q^*=E_t+Z_D q`. Combining the DG work with the
mass-adjoint Yee load gives the interface contribution to the
semidiscrete field energy,

.. math::

   \dot{\mathcal E}_{\Gamma}
     =-\alpha\sum_f (E_t-p_f)^T\frac{M_f}{Z_D}(E_t-p_f).

For alternating flux the two spatial work terms cancel. For
characteristic flux the right-hand side is nonpositive, and it vanishes
for a matching projected electric trace. Material loss, impedance walls,
PML and interior upwinding have their own energy contributions.

Host timing and the discrete work
=================================

Write :math:`b` for the electric edge rate due to the exterior Yee magnetic
circulation at the host midpoint, and :math:`\Delta t` for the host step.
In the default held update, the internal DG/edge solve sees :math:`b`
throughout the step. Its work uses the time integral of :math:`e(t)`.
The leapfrog exterior uses the trapezoidal mean of the two endpoint edge
fields. The work discrepancy is proportional to

.. math::

   \left[\int_{t_n}^{t_{n+1}}e(t)\,dt
        -\frac{\Delta t}{2}(e^n+e^{n+1})\right]^T M_e b .

The sign of this quantity can change with the waveform. A nonpositive
spatial energy contribution alone therefore does not determine late-time
amplitude under held timing.

With symmetric timing the exterior first adds
:math:`k=\Delta t\,b/2` to the electric edges. The DG and edge fields
advance together with the internal operator, then the exterior adds
:math:`k` again. The work of these two increments is exactly

.. math::

   W_{\Gamma}=\Delta t\left(\frac{e^n+e^{n+1}}{2}\right)^T M_e b .

The exterior leapfrog magnetic energy uses the cross-time product
:math:`(H^{n-1/2})^T M_h H^{n+1/2}/2` and contributes the opposite work.
The host CFL condition and the error of the internal time integrator
still apply. Symmetric timing can introduce appreciable damping even
with the alternating spatial flux.

Subcycling and the outer Huygens exchange
=========================================

For RK4 let :math:`h_{\rm lim}` be the smaller permissible interval from
the element and edge rates. The subgrid divides a host half step into

.. math::

   m=\max\!\left(1,\left\lceil\frac{\Delta t}{2h_{\rm lim}}\right\rceil\right),
   \qquad h=\frac{\Delta t}{2m}.

Each substep advances the DG field and the boundary electric edges. For
two-rate AB3 the tiers synchronize at each half step, with elements
touching the interface and the shared electric edges constrained to a
compatible rate. Under symmetric timing the solver restarts the AB
histories with RK after the first edge increment of each host step.

For a DGTD subgrid directly on the main grid, this triangular-to-rectangular
interface is the only mesh transfer. In a ``SubGridHSG``, the same local
calculation uses the fine Yee spacing and time step. Beyond the fine Yee
collar, the existing switched Huygens exchange couples fine and coarse
Yee fields [HAR2021]_. The DG face is physically separate from the Huygens
surface.

Testing the coupled update
==========================

Testing of the coupled update is ongoing. A source-free PEC cavity separates
energy drift and numerical damping from radiation loss. Track the discrete
energy above and the amplitude and phase of a resonant mode over successive
periods. Refine the host time step at fixed geometry to test the temporal
exchange. A separate transmitted-pulse test measures reflection at the
interface and phase error after the pulse crosses the subgrid.
