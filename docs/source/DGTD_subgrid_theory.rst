********************************
Theory of the Yee–DGTD interface
********************************

Ampère's law on the tangential electric edges of the DG box uses the
adjacent exterior Yee magnetic samples. Those samples, the shared
electric edges and the tetrahedral fields advance on the fine clock.
Each magnetic sample has one evolving value. The rest of the Yee
grid advances on the host clock. The :doc:`DGTD_subgrid` guide describes
the geometry and the :doc:`DGTD_theory` chapter defines the nodal
element operators.

Interior DG fluxes
==================

Let :math:`\mathbf n` point from the minus element to the plus element.
In both traces use the same normal, the tangential electric field
:math:`\mathbf e`, the magnetic current :math:`\mathbf q=-\mathbf n\times\mathbf H`
and the reference impedances :math:`Z^\pm` of the two materials.
With absolute high-frequency permittivities :math:`\epsilon_i` and
permeabilities :math:`\mu_i` along the three Cartesian axes, the scalar
reference impedance on each side is

.. math::

   Z=\sqrt{\frac{\max_i(1/\epsilon_i)}{\max_i(1/\mu_i)}}.

For an isotropic medium this reduces to :math:`\sqrt{\mu/\epsilon}`.
With Störmer–Verlet stepping the interior flux uses the impedance-weighted
centered averages

.. math::

   \mathbf e^* &= \frac{Z^+\mathbf e^-+Z^-\mathbf e^+}{Z^-+Z^+},\\
   \mathbf q^* &= \frac{Z^-\mathbf q^-+Z^+\mathbf q^+}{Z^-+Z^+}.

The complementary weights cancel the two elements' interface work.
At a PEC wall the traces are :math:`(0,\mathbf q^-)`, and at a PMC wall
they are :math:`(\mathbf e^-,0)`. Both give zero power through the wall.
With these choices, electric rates depend on the magnetic field and
magnetic rates depend on the electric field, apart from local
conductivity and polarization terms.

For DG-owned excitation, ports, networks and surface impedances, RK4
uses the upwind interior and wall fluxes in :doc:`DGTD_theory`. At
the six outer faces both time integrators exchange fields with the
same set of Yee samples.

Projecting the electric field and returning the magnetic current
================================================================

Let :math:`e` collect the tangential electric edge values on the six box
faces. On each Yee tile, the two Whitney edge functions for a tangential
component are constant along that component and linear across it.
For a DG triangle :math:`f`, write :math:`\ell_i` for a scalar trace
basis function and :math:`w_j` for a Yee edge function. The face
and cross-mass matrices are

.. math::

   (M_f)_{ik}=\int_f \ell_i\ell_k\,dA,\qquad
   (B_f)_{ij}=\sum_{\text{tiles }T}\int_{f\cap T}\ell_i w_j\,dA.

The assembly clips each triangle to the intersected tiles and integrates
over the intersection polygons. This permits different face partitions
on the two meshes. The :math:`L^2` projection of the reconstructed
component onto the face polynomial has matrix :math:`P_f=M_f^{-1}B_f`.

The electric edge values receive a surface-mass correction before
projection. With the assembled Whitney mass :math:`G` and its row-sum
diagonal :math:`L=\operatorname{diag}(G\mathbf 1)`, the correction is

.. math::

   S=I+\tfrac12(I-L^{-1}G).

This first-order approximation to :math:`(L^{-1}G)^{-1/2}` preserves
constants and compensates for attenuation of short transverse wavelengths.
At a box edge the mass includes contributions from both adjoining faces.

The alternating trace takes its electric value from the corrected
projection and its current from the DG magnetic field. For an outward
DG normal, the trace and its corresponding weak load on the Yee grid
are

.. math::

   E_f^* = P_f S e,\qquad q_f^*=-\mathbf n\times\mathbf H_D,\qquad
   j_\Gamma=S^T\sum_f B_f^T q_f^* .

Using the transpose of the correction on the return path makes the net
semidiscrete interface work vanish,

.. math::

   \dot{\mathcal E}_\Gamma
       =e^T j_\Gamma-\sum_f(E_f^*)^T M_f q_f^*=0.

The Yee electric update divides the resulting load by the edge mass.
This mass accounts for the exterior portion of each dual volume, including
edges and corners. For related treatments see the mass-compatible
nonconforming projection of `Kozdon and Wilcox <https://arxiv.org/abs/1410.5746>`_
and the three-dimensional Yee power balance of `Bekmambetova, Zhang and Triverio
<https://doi.org/10.1109/TAP.2018.2869617>`_.

Time stepping at the subgrid boundary
=====================================

Split each adjacent magnetic sample's Faraday stencil into contributions from shared
electric edges and ordinary exterior electric edges. The two sparse maps
update the same magnetic field. The exterior Ampère circulation and the
clipped electric and magnetic dual volumes supply the weighted transpose
with opposite sign. A magnetic sample on a box face can have half a
magnetic dual volume.

Let :math:`B` map the shared electric edges to magnetic rates in both the
DG volume and the adjacent Yee samples. The reverse map is its negative
mass adjoint :math:`-B^*`. The squared angular frequencies of this
subsystem are eigenvalues of :math:`B^*B`. A bound in the nodal basis
is the maximum absolute row sum

.. math::

   L_\Gamma = \lVert B^*B\rVert_\infty.

The electric mass of a shared edge depends on the exterior Yee material.
Increasing the permittivity inside the DG box slows the volume waves
without necessarily lowering the edge frequencies. For both integrators
the subgrid therefore limits the fine step using the DG Courant factor
:math:`\nu` and the shared-edge bound,

.. math::

   h_\Gamma = \frac{\nu}{\sqrt{L_\Gamma}}, \qquad
   h_{\rm lim} = \min(h_{\rm DG}, h_\Gamma, h_{\rm port}).

Here :math:`h_{\rm DG}` includes the element sizes, field order, wave
speeds, conductivity and pole rates. The port backing limit
:math:`h_{\rm port}` applies when a port is present. Given the host step
:math:`\Delta t`, the subgrid chooses equal substeps per host half step,

.. math::

   m=\max\!\left(1,\left\lceil\frac{\Delta t}{2 h_{\rm lim}}\right\rceil\right),
   \qquad h=\frac{\Delta t}{2m}.

For the lossless equations, mass-normalize the fields and write
:math:`C_i` for the discrete curl from electric group :math:`E_i` into
the common magnetic vector :math:`H`. The fast group contains DG electric
fields and shared edges. The slow group contains the remaining exterior
Yee electric fields. The two groups use steps :math:`s_i=h` and
:math:`s_i=\Delta t` respectively. A Störmer–Verlet step for one group
consists of three updates,

.. math::

   H' &= H-\tfrac{s_i}{2}C_iE_i,\\
   E_i' &= E_i+s_i C_i^T H',\\
   H'' &= H'-\tfrac{s_i}{2}C_i E_i'.

One host step applies :math:`m` fast steps, one slow step and another
:math:`m` fast steps. The slow step publishes the midpoint magnetic
field for the ordinary Yee electric update. Exterior magnetic samples
away from the subgrid use the equivalent staggered leapfrog representation.

Limiting aliasing in the Verlet exchange
----------------------------------------

The slow Faraday updates act as impulses on the fast system. A mode
near the host sampling frequency can respond to these impulses and
appear at a much lower frequency in a receiver trace. Increasing the
number of fine steps leaves the impulse spacing unchanged.

Compare the squared edge frequency bound with the squared host Nyquist
angular frequency. The filter turns on continuously as their ratio
:math:`r` increases from 1 to 1.25,

.. math::

   r &= L_\Gamma\Delta t^2/\pi^2,\qquad
   u = \min(1,\max(0,4(r-1))),\\
   \alpha &= u^2(3-2u)
      \min\left\{\frac{\Delta t^2}{4\pi^2},\frac{1}{L_\Gamma}\right\},
   \qquad P=I-\alpha BB^*.

The cubic factor has zero slope at both ends. Small changes to the mesh
or host step near Nyquist therefore produce small changes in the filter
strength. At full strength the first coefficient targets angular frequency
:math:`2\pi/\Delta t`. The cap keeps the eigenvalues of :math:`P` between
zero and one. Other DG modes can still be under-resolved at the host
sampling rate.

In the slow step replace :math:`C_s` by :math:`P C_s` in both magnetic
half steps and use :math:`C_s^T P` for the electric update in
mass-normalized coordinates. The same substitution applies to the slow
term in the discrete energy below. Pairing these operators preserves
the work balance. The filter acts only on this slow exchange. The
shared-edge step limit applies even when the filter is inactive.

Constitutive update for Störmer–Verlet
======================================

For a diagonal medium the inverse mass for each Cartesian component
scales its volume curl and face lift together. The adjacent Yee layer remains
lossless, isotropic and nondispersive. Inside the DG mesh, let :math:`F`
denote the resulting curl and face-lift rate of one field component
:math:`u`. With conductivity alone, its equation is
:math:`\dot u=F-r u`, where :math:`r=\sigma_{e,i}/\epsilon_i` for
:math:`E_i` and :math:`r=\sigma_{m,i}/\mu_i` for :math:`H_i`. Centering
the damping over the field update of duration :math:`\tau` gives

.. math::

   u_{\rm new}=\frac{(1-r\tau/2)u_{\rm old}+\tau F}{1+r\tau/2} .

Each magnetic update has :math:`\tau=h/2` and the electric update
has :math:`\tau=h`. Multiplying the difference equation by the midpoint
value :math:`\bar u=(u_{\rm old}+u_{\rm new})/2` gives the local
dissipative contribution :math:`-r\tau\bar u^2` to the change in
:math:`u^2/2`.

For dispersive electric components, use the Debye, Lorentz or Drude
equations in :doc:`DGTD_theory`. At a single node on axis :math:`i`,
normalize each polarization by the absolute high-frequency permittivity,
:math:`p_m=P_{im}/\epsilon_i`. For Lorentz and Drude poles introduce
:math:`v_m=\dot p_m/\omega_m` with angular frequency :math:`\omega_m`.
The electric update then has the local equation

.. math::

   \dot E_i=F_i-\frac{\sigma_{e,i}}{\epsilon_i}E_i-\sum_m\dot p_m .

Writing :math:`y` for the electric component and its pole variables and
:math:`A` for their linear material operator, the implicit midpoint step is

.. math::

   (I-\tfrac h2 A)y^{n+1}=(I+\tfrac h2 A)y^n
      +h(F_i,0,\ldots,0)^T .

The magnetic half step supplies :math:`F_i`. Each solve couples the
poles to the electric field at the same node and axis. The spatial curl
and interface exchange remain explicit.

RK4 substeps with native DG sources and walls
=============================================

The five-stage low-storage RK4 integrator evaluates the electric trace,
DG volume and face rates, returned magnetic current and the fast part of
the boundary Faraday stencil at each stage. The DG fields, shared electric
edges and adjacent magnetic samples share the same fine clock. The two
exterior Faraday half updates still surround the coarse electric update.
A DG waveform or local plane wave uses the stage time. The RK stages also
sample the local polarization and port states. Dynamic surface impedance
uses the wall history update described in :doc:`DGTD_theory`.

Discrete energy in a closed lossless cavity
============================================

For the source-free, lossless, nondispersive problem with closed boundaries,
substitution of the three Störmer–Verlet updates shows that each group
preserves

.. math::

   Q=\tfrac12\|H\|^2+
      \tfrac12\sum_i\left(\|E_i\|^2-\tfrac{s_i^2}{4}\|C_iE_i\|^2\right).

The other electric group stays fixed during an update, so both groups
preserve the same quadratic. It is positive when
:math:`s_i\|C_i\|_2<2` for each group. For the fast group, write the
mass-normalized curl as :math:`C_f=[C_{\rm DG}, B]`, ignoring the sign
of the magnetic rate. Then

.. math::

   h^2\|C_f\|_2^2 \le h^2\|C_{\rm DG}\|_2^2 + h^2 L_\Gamma
        \le h^2\|C_{\rm DG}\|_2^2 + \nu^2 .

The edge limit reserves at most :math:`\nu^2\le 1` of the squared
Verlet stability limit of 4 for the edge term. The volume curl still
requires its own step estimate. Ordinary field energy can oscillate
while :math:`Q` stays constant. This invariant applies to the centered
Verlet scheme. Conductivity contributes physical dissipation, dispersive
poles store material energy, and the RK4 scheme includes upwind
dissipation and time-integration error.

The :ref:`closed-cavity benchmark <dgtd-subgrid-ringdown>` counts each
physical volume once and independently evaluates the modified energy.
The separate PEC sphere benchmark measures angular scattering error against
Mie theory. Energy conservation alone leaves phase error, mesh geometry
error and jumps of normal magnetic flux across DG faces unconstrained.
