***********
DGTD theory
***********

On a Yee grid, an electric edge and its surrounding magnetic samples enter
a discrete circulation. In discontinuous Galerkin time-domain (DGTD)
models, each triangle in 2D or tetrahedron in 3D carries a polynomial
for each field component.
The two elements at a face can therefore give different tangential fields.
The standalone solver uses a Maxwell Riemann solver to supply a common
trace to both elements while keeping the volume mass matrix local.
For the :ref:`buried pipe <dgtd-ascan>`, see the
:ref:`planar equations <dgtd-planar-theory>`. For a 3D application,
see the :ref:`monopole example <dgtd-antenna>`. A DGTD subgrid uses
centred interior traces, local damping within port absorbers and an
alternating trace at the Yee boundary. See :ref:`dgtd-subgrid-theory`
for the coupled equations.

.. contents:: Equations by topic
   :local:
   :depth: 2

.. _dgtd-flux-theory:

Element operators and numerical fluxes
======================================

Maxwell fields on a tetrahedron
-------------------------------

Let :math:`K` be a straight-sided tetrahedron with constant scalar
:math:`\epsilon,\mu,\sigma_e,\sigma_m`. In the absence of impressed sources
the evolution equations are

.. math::

   \epsilon\,\partial_t\mathbf E=\nabla\times\mathbf H-\sigma_e\mathbf E,
   \qquad
   \mu\,\partial_t\mathbf H=-\nabla\times\mathbf E-\sigma_m\mathbf H.

The discrete electric field is
:math:`\mathbf E_h|_K=\sum_{i=1}^{N_p}\mathbf E_i(t)\ell_i`. The magnetic
field has the same basis. The cardinal polynomials :math:`\ell_i` are
constructed from a Bernstein basis on equispaced barycentric nodes. There
are :math:`N_p=(p+1)(p+2)(p+3)/6` nodes per tetrahedron. P1 through P6
therefore carry 4, 10, 20, 35, 56 and 84 vector samples per field. Face neighbours
share the geometry of their triangular face and retain separate field
coefficients there. The field order :math:`p` sets the accuracy of the
reference polynomial. A separate order :math:`q` describes the map
from the reference tetrahedron to the physical element.

Write :math:`(\cdot,\cdot)_K` for the element volume integral. Integration
by parts gives the strong form with a surface correction. For a vector
test polynomial :math:`\mathbf v` and outward unit normal :math:`\mathbf n`,

.. math::

   (\mathbf v,\epsilon\dot{\mathbf E}_h)_K
   &= (\mathbf v,\nabla\times\mathbf H_h-\sigma_e\mathbf E_h)_K
     + \int_{\partial K}\mathbf v\cdot
       [\mathbf n\times(\mathbf H^*-\mathbf H_h)]\,dA,\\
   (\mathbf v,\mu\dot{\mathbf H}_h)_K
   &= (\mathbf v,-\nabla\times\mathbf E_h-\sigma_m\mathbf H_h)_K
     - \int_{\partial K}\mathbf v\cdot
       [\mathbf n\times(\mathbf E^*-\mathbf E_h)]\,dA.

For a straight element, both :math:`M_{K,ij}=(\ell_i,\ell_j)_K` and the face mass :math:`M_f`
are obtained from polynomial integrals on a reference simplex and an
affine map. If :math:`R_f` restricts volume values to face nodes, the
lift :math:`M_K^{-1} R_f^T M_f` distributes the face correction among
the volume coefficients. The volume curl uses three reference derivative
matrices and the inverse element Jacobian. This is the nodal Maxwell
formulation described by
`Hesthaven and Warburton <https://doi.org/10.1006/jcph.2002.7118>`_.

Curved elements
^^^^^^^^^^^^^^^

Let :math:`\mathbf x=\Phi_K(\boldsymbol\xi)` be the degree-:math:`q` map
through the geometry nodes. Write :math:`J=\partial\Phi_K/\partial\boldsymbol\xi`
and :math:`w=|\det J|`. The solver interpolates Cartesian field
components on the reference tetrahedron. The physical mass and derivative
matrices for direction :math:`a` are

.. math::

   M_{ij} &= \int_{\widehat K}\ell_i\ell_j\,w\,d\boldsymbol\xi,\\
   S_{a,ij} &= \int_{\widehat K}\ell_i
     \sum_b (J^{-1})_{ba}\,\partial_b\ell_j\,w\,d\boldsymbol\xi,
   \qquad D_a=M^{-1}S_a.

The integrands have degree at most :math:`2p+3(q-1)` for the mass
and :math:`2p-1+2(q-1)` for the derivative form. The volume rule
integrates both. For a face, the cross product of its two map tangents
gives the oriented area vector. The centred solver integrates this
vector against the trace basis products during assembly. In particular,

.. math::

   S_a+S_a^T=\sum_f R_f^T\left[\int_f
      \ell_i^f\ell_j^f n_a\,dA\right]_{ij}R_f .

This identity connects the volume curl to the power exchanged at a face.
An upwind penalty depends on the unit normal as well as the area vector.
The solver evaluates it at common physical quadrature points on both
sides of an interior face. Surface impedance histories use the quadrature
points on the wall. Affine elements retain the reference operators even
when other elements in the same mesh are curved.

.. _dgtd-interior-flux:

Interior flux and walls
-----------------------

Orient :math:`\mathbf n` from the minus element to the plus element. Use
that same normal for both traces, set
:math:`\mathbf e=\mathbf E-(\mathbf E\cdot\mathbf n)\mathbf n`,
:math:`\mathbf q=-\mathbf n\times\mathbf H`, and write
:math:`Z^\pm=\sqrt{\mu^\pm/\epsilon^\pm}`. Matching the outgoing
characteristic on each side gives

.. math::

   \mathbf q^* &=
    \frac{\mathbf e^- -\mathbf e^+ + Z^-\mathbf q^-+Z^+\mathbf q^+}
         {Z^-+Z^+},\\
   \mathbf e^* &= \mathbf e^-+Z^-(\mathbf q^- -\mathbf q^*).

These are vector equations in the face plane. A continuous tangential
trace gives zero lift, including across a jump in material impedance.
In a lossless mesh, the upwind flux removes discrete energy at jumps in
the tangential traces.

At a PEC wall :math:`\mathbf e^*=0`. At a PMC wall :math:`\mathbf q^*=0`.
For a scalar impedance wall in the Laplace domain,
:math:`\mathbf e^*(s)=Z_s(s)\mathbf q^*(s)`. The outgoing characteristic
:math:`\mathbf w=\mathbf e^-+Z^-\mathbf q^-` supplies the excitation, so
:math:`(Z^-+Z_s(s))\mathbf q^*(s)=\mathbf w(s)`. A fitted rational surface
law introduces local history variables at each wall trace. Their linear
update uses a matrix exponential. See :doc:`impedance_surfaces_theory` for
the impedance model.

.. _dgtd-planar-theory:

Fields and fluxes on triangles
------------------------------

For a :ref:`two-dimensional model <dgtd-2d>` choose the cyclic
coordinate order :math:`(u,v,w)` so that :math:`w` is invariant.

The two polarisations share a scalar and vector form. In TM set
:math:`S=E_w`, :math:`V=(H_u,H_v)` and :math:`s=+1`. In TE set
:math:`S=H_w`, :math:`V=(E_u,E_v)` and :math:`s=-1`.
The lossless, source-free volume terms are

.. math::

   m_S \partial_t S = s (\partial_u V_v - \partial_v V_u), \qquad
   m_V \partial_t V = s (-\partial_v S, \partial_u S).

The constitutive factors :math:`m_S` and :math:`m_V` are the permittivity
on electric components and the permeability on magnetic components.
Along an edge with unit outward normal :math:`n` use the tangent
:math:`t=(-n_v,n_u)`. The traces are :math:`S` and :math:`t\cdot V`,
and the outward power density is :math:`-s S (t\cdot V)`. Both sides
use the same tangent to evaluate the jump. A standalone mesh uses an
impedance-weighted upwind flux. The numerical operator includes the
edge correction lifted by the inverse physical mass.

.. _dgtd-wall-theory:

Surface impedance on an edge
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`\mathbf n` point out of the retained triangle,
:math:`\mathbf t` run counterclockwise along its edge and
:math:`\mathbf w` denote the invariant axis. The current
:math:`-\mathbf n\times\mathbf H` and tangential electric field reduce to
a pair of signed scalars,

.. math::

    (e,q) =
    \begin{cases}
        (E_w,-H_t) & \mathrm{TM},\\
        (E_t,H_w)  & \mathrm{TE}.
    \end{cases}

The product :math:`e q` gives the outward power flux in W/m².
Both schemes use the edge quadrature, local tangent and physical edge
measure of the DG curl, including on curved edges. Each quadrature point
has its own state :math:`x` for the passive law

.. math::

    e^* = D q^* + C x, \qquad \dot{x}=A x + B q^*.

For a standalone solve, the outgoing characteristic
:math:`e+Zq` of the local medium with wave impedance :math:`Z` gives

.. math::

    q^* = \frac{e + Z q - C x}{Z+D}.

RK4 and Adams–Bashforth advance the state with the triangle's fields.
The local step limit includes the spectral radius of
:math:`A-BC/(Z+D)`. Stiff fits can require small steps. Constant
resistances enter the flux directly and have no history.

For the user inputs see :ref:`dgtd-impedance2d`. For the update
inside a Yee subgrid see :ref:`dgtd-wall-verlet`.

Impedance walls in a subgrid
----------------------------

Start with a centred PEC magnetic rate :math:`r_H`. In tangential
coordinates let :math:`P_H H` give the outgoing surface current and
:math:`-L_H v` the magnetic rate due to wall voltage :math:`v`.
On a magnetic step of length :math:`\tau=h/2` the trapezoidal wall
realisation is :math:`x'=F_s x+G_s\bar q` and
:math:`v=L_s x+Z_0\bar q`. With :math:`w=\tau/2`, solve

.. math::

   (Z_0^{-1}+w P_H L_H)v
      = P_H(H+w r_H)+Z_0^{-1} L_s x .

All impedance faces of one tetrahedron share this small solve. Its
matrix is fixed during the run. The magnetic rate becomes
:math:`r_H-L_Hv` and the current driving the wall memory is the
trace of the corrected magnetic midpoint. The lift includes magnetic
conductivity and any coordinate stretch in the port absorber.

.. _dgtd-wall-verlet:

Impedance along a planar edge
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :ref:`planar impedance condition <dgtd-wall-theory>` relates
the tangential electric field to the surface current at each edge
quadrature point.

In a coupled solve, each Verlet magnetic half step evaluates the current
and wall state at its midpoint. A local linear solve includes all
impedance edges of the same triangle and its magnetic conductivity.
Local time stepping places those triangles and their immediate neighbours
on the finest tier so the history advances once per magnetic half step.

.. _dgtd-line-impedance-theory:

Impedance at line-port endpoints
--------------------------------

An ``EigenmodePort`` line ending on a finite impedance wall uses its
complex impedance :math:`Z(f)` at every solve frequency. With the
:math:`\exp(i\omega t)` convention the outward flux term is
:math:`-i\omega E_w/Z` for TM or :math:`-i\omega ZH_w` for TE.
The ideal limits remain PEC and PMC.

.. _dgtd-mixed-theory:

Projection between polynomial orders
------------------------------------

The :ref:`joint planner <dgtd-hp>` chooses local degrees before the
production solve. A triangle or tetrahedron can therefore have fewer
field coefficients than its neighbour. Both sides of the interface
share the same physical geometry and numerical flux. Let :math:`B`
interpolate a local polynomial onto the maximum-order nodes and
:math:`M` be the physical element mass matrix. The restriction

.. math::

   R = (B^T M B)^{-1} B^T M

is the mass adjoint of the inclusion. The compact planar operator is
:math:`R A B`. The expanded form projects the rate with :math:`B R`
after source and material contributions. The two forms agree for
fields in the selected polynomial space. Local stability limits are
computed after choosing degrees and before assigning time tiers.

For background on local approximation orders on conforming tetrahedral
meshes, see `Viquerat and Lanteri (2016)
<https://doi.org/10.1016/j.photonics.2015.12.004>`_. For an approach that
changes the mesh and polynomial orders during a Maxwell transient, see
`Schnepp and Weiland (2011) <https://doi.org/10.1029/2010RS004639>`_.
In gprMax the P1 pilot, smoothness thresholds and timing comparison
guide a single choice of mesh and degrees. The production solve starts
with fresh fields and retains that choice throughout the run.

.. _dgtd-material-theory:

Materials and dispersion
========================

Directional and dispersive media
--------------------------------

A tetrahedron can carry a different material along each Cartesian axis.
For component :math:`i`, the electric equation becomes

.. math::

   \epsilon_0\epsilon_{\infty,i}\dot E_i =
      (\nabla\times\mathbf H)_i-\sigma_{e,i} E_i-\sum_m \dot P_{im}.

Each electric pole contributes a local polarisation at every field node.
With angular resonance or plasma frequency :math:`\omega_m=2\pi f_m`,
the material commands specify the following equations.

.. math::

   \tau_m \dot P_{im}+P_{im}
     &=\epsilon_0\Delta\epsilon_{im} E_i
       \qquad \text{(Debye)},\\
   \ddot P_{im}+2\delta_m\dot P_{im}+\omega_m^2 P_{im}
     &=\epsilon_0\Delta\epsilon_{im}\omega_m^2 E_i
       \qquad \text{(Lorentz)},\\
   \ddot P_{im}+\alpha_m\dot P_{im}
     &=\epsilon_0\omega_m^2 E_i
       \qquad \text{(Drude)}.

The magnetic equation uses the directional permeability and magnetic
conductivity. Each component's inverse mass scales its volume curl and
face lift together. The face flux uses a positive scalar impedance
penalty :math:`Z=\sqrt{\min_i\mu_i/\min_i\epsilon_{\infty,i}^{\rm abs}}`,
where :math:`\epsilon_{\infty,i}^{\rm abs}=\epsilon_0\epsilon_{\infty,i}`.
The upwind solver dissipates jumps in tangential fields.
The Verlet subgrid integrator uses the same positive reference impedance
to weight its centred averages. The exact anisotropic characteristic impedance
also depends on face orientation and polarisation.

The Verlet subgrid integrator uses the implicit midpoint method for
the local constitutive system. See :ref:`dgtd-subgrid-theory`. RK4
advances the poles at the same stages as the fields. AB3
stores two previous samples of every active pole on its element's time
tier. Its field and pole updates use averages over the same interval.
The local time-step estimate includes the fastest directional wave speed,
the electric and magnetic loss rates and a norm bound on the local
polarisation evolution matrix.

Constitutive update for Störmer–Verlet
--------------------------------------

For a diagonal medium the inverse mass for each Cartesian component
scales its volume curl and face lift together. Let :math:`F`
denote the resulting curl and face-lift rate of one field component
:math:`u`. With conductivity alone, its equation is
:math:`\dot u=F-r u`, where :math:`r=\sigma_{e,i}/\epsilon_i` for
:math:`E_i` and :math:`r=\sigma_{m,i}/\mu_i` for :math:`H_i`. Centering
the damping over the field update of duration :math:`\tau` gives

.. math::

   u_{\rm new}=\frac{(1-r\tau/2)u_{\rm old}+\tau F}{1+r\tau/2} .

For the fine group each magnetic update has :math:`\tau=h/2` and
the electric update has :math:`\tau=h`. An electric group of stride
:math:`s` uses :math:`\tau=sh`. Multiplying the difference equation by the midpoint
value :math:`\bar u=(u_{\rm old}+u_{\rm new})/2` gives the local
dissipative contribution :math:`-r\tau\bar u^2` to the change in
:math:`u^2/2`.

In a homogeneous isotropic exterior the same law applies on every face.
The same fraction of each dual volume multiplies the high-frequency
storage, conductivity and polarisation current. The rates above therefore
apply to clipped electric edges, including those at box creases. On every
fine tick, centre electric loss on the sum of the exterior curl and DG
return current. Centre magnetic loss on each fine Faraday half step.
The two slow exterior impulses
and the filtered midpoint readout add no further damping. This local
dissipation identity does not establish stability of the full coupled scheme.

For a 3D conductive matching profile the fitted electric storage multiplies
the conductivity by the same factor. The slow Yee update scales the curl
coefficient and leaves the field decay coefficient unchanged. The
magnetic masses stay geometric. The fitted tangential map acts on the
shared electric trace and its transpose acts on the dual current before
the inverse mass. This pairing preserves the exchange of work across the
face. The fitting procedure and comparisons are in
``testing/dgtd/lossy_matching``.

For dispersive electric components in the DG mesh, use the Debye, Lorentz or Drude
equations above. At a single node on axis :math:`i`,
normalise each polarisation by the absolute high-frequency permittivity,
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

For a homogeneous dispersive background, apply the same local solve to
each shared electric edge. With :math:`F` the sum of the exterior curl and
DG return current divided by the clipped high-frequency electric mass,
the edge update satisfies

.. math::

   \frac{E^{n+1}-E^n}{h}
   + \frac{\sigma_e}{\epsilon_0\epsilon_\infty}
     \frac{E^{n+1}+E^n}{2}
   + \sum_m\frac{p_m^{n+1}-p_m^n}{h} = F .

Here :math:`p_m=P_m/(\epsilon_0\epsilon_\infty)` and
:math:`\epsilon_\infty` is relative. The implementation stores two real
values per pole per shared edge, with the second slot inactive for Debye.
The pole states advance once per fine electric step in both Verlet
schedules. Requiring the same material law on the DG faces includes
the pole rates in the existing DG step estimate.

At a :ref:`grid-aligned layer boundary <dgtd-layers>`, each coupling
facet lies in a single slab. Shared samples use the local staggered Yee
material, including the host average for a tangential electric or
normal magnetic sample on the layer plane. Clipping at a perpendicular
subgrid face retains equal fractions of both adjacent slabs. For a shared
electric edge between slabs with high-frequency relative permittivities
:math:`\epsilon_1,\epsilon_2`, the contribution of slab :math:`i` to
the normalised polarisation forcing has weight

.. math::

   \frac{\epsilon_i}{\epsilon_1+\epsilon_2}.

Each pole retains its own recurrence matrix. This permits different
pole families on opposite sides of the layer plane. Layered interfaces
use geometric masses and the unmodified trace.

The host Yee recurrence still updates the ordinary exterior samples.
At shared edges the fine solution replaces the provisional Yee electric
field before the second host dispersion pass. The host pole histories
at those slots never enter the fine solve. Only the physical conductivity
enters the local loss term, including for Drude media. The filtered
magnetic readout uses the spatial operators alone and leaves polarisation
unchanged. These two discretisations of the same material law can have
different finite-step phase and amplitude errors.

Local material work
^^^^^^^^^^^^^^^^^^^

Write :math:`\Delta x=x^{n+1}-x^n` and let a bar denote a midpoint.
Multiplying the edge equation by :math:`h\bar E` gives the work per
unit high-frequency electric mass,

.. math::

   \Delta\left(\frac{E^2}{2}+\sum_m W_m\right)
   =h\bar E F-h\frac{\sigma_e}{\epsilon_0\epsilon_\infty}\bar E^2
    -\sum_m Q_m .

For one Debye pole, put :math:`a=\Delta\epsilon_r/\epsilon_\infty`.
The midpoint relation :math:`a\bar E=\bar p+\tau\Delta p/h` gives

.. math::

   W=\frac{p^2}{2a},\qquad Q=\frac{\tau(\Delta p)^2}{ha}.

For a Lorentz pole use the same :math:`a`, the scaled rate
:math:`v=\dot p/\omega` and damping :math:`\delta`. For a Drude
pole use :math:`a=1/\epsilon_\infty`, the plasma angular frequency
in :math:`v` and collision rate :math:`\alpha`. Their midpoint
equations give

.. math::

   W_{\rm Lorentz}=\frac{p^2+v^2}{2a},\qquad
   Q_{\rm Lorentz}=\frac{2h\delta}{a}\bar v^2,\qquad
   W_{\rm Drude}=\frac{v^2}{2a},\qquad
   Q_{\rm Drude}=\frac{h\alpha}{a}\bar v^2 .

All :math:`Q_m` are nonnegative for passive poles. Multiplication by
the positive clipped mass preserves this sign at faces and creases.
The identity concerns a single material update. A stability analysis
of the full algorithm must also account for the exterior Yee recurrence,
subcycling and the interface exchange.

.. _dgtd-pml-theory:

Perfectly matched layers
========================

A coordinate stretch :math:`s_i(s)=1+d_i/s` along each Cartesian axis
gives the inverse constitutive multiplier :math:`s_i/(s_j s_k)` for
component :math:`i`, where :math:`i,j,k` are cyclic. Let :math:`r` be
the unattenuated curl including its face lift. Within a tetrahedron,
the field and the two auxiliary variables use the same polynomial
basis. For a spatial coefficient :math:`a`, assemble the weighted mass
and apply the inverse element mass,

.. math::

   (M_a)_{mn} = \int_K \phi_m a \phi_n\,dV,\qquad
   D_a=M^{-1} M_a.

Write :math:`D_i=D_{d_i}` and :math:`D_{jk}=D_{d_jd_k}`. The
standalone solver advances

.. math::

   \dot v=r-(D_j+D_k)v-w,\qquad
   \dot w=D_{jk}v,\qquad r_{\mathrm{PML}}=\dot v+D_i v.

For constant coefficients, eliminating :math:`v,w` gives the specified
stretch exactly. For varying coefficients the projected multiplication
satisfies :math:`u^T M D_a u \ge 0` when :math:`a\ge 0`. Multiplying
independently at interpolation nodes can lose this property because
the nodal mass is dense. In corners, integrating the product directly
keeps the equations symmetric under exchange of :math:`j,k`.

Each damping rate rises cubically from the physical region into its
absorber. The coax backing uses an axial stretch restricted to the shielded
extension. The exterior PML uses the directional stretches of the outer
box, including their combinations at edges and corners.

The volume quadrature uses positive weights and integrates polynomial
terms through degree :math:`2p+6`, including a product of two cubics.
In elements crossing the start of a layer, the solver evaluates the
clipped profiles at those same quadrature points. On CUDA each block
reads one tetrahedron's auxiliary polynomial before updating the
field rate and histories. Both auxiliary variables use the local
RK stage or AB interval mean.

The stretched curl enters the ordinary directional constitutive update.
Thus the background conductivity and polarisation poles continue through
the layer, including at edges and corners where two or three stretches
overlap. A port backing uses one axial stretch profile shared by all
materials in the aperture.

.. _dgtd-time-theory:

Time integration and stability
==============================

Explicit time integration
-------------------------

The standalone solver defaults to third-order Adams–Bashforth with local
time stepping (``"lts-ab3"``). It uses Runge–Kutta startup steps to build
the required histories. For a uniform step choose ``"ab3"`` or ``"rk4"``.
The five-stage, fourth-order low-storage Runge–Kutta method evaluates
the element curl and face lift at every stage.

For a straight tetrahedron with isotropic material the wave and
conductivity estimate is

.. math::

   \Delta t_K = C\left[
       \frac{(p+1)^2 c_K}{d_K}
       + \max\left(\frac{\sigma_e}{\epsilon},\frac{\sigma_m}{\mu}\right)
       \right]^{-1},\qquad
   c_K=\frac{1}{\sqrt{\epsilon\mu}},\qquad
   d_K=\frac{6 |K|}{|\partial K|}.

Here :math:`d_K` is the insphere diameter. A sliver can control the time step
even when its longest edge is comparable to those of its neighbours. The
default Courant factor :math:`C` is 0.75 for RK4 and 0.25 for both
AB3 methods. See :ref:`dgtd-curved-cfl` for curved elements. Absorber
rates and synchronisation with the output or host grid can impose a
smaller step. For an explicit terminal or rational load with estimated
rate :math:`\lambda_K`, the RK step on its elements is further limited
to :math:`(1/\Delta t_K + \lambda_K/2.5)^{-1}`. This leaves room for
the wave update while resolving the local circuit dynamics. The
low-storage coefficients are given by
`Carpenter and Kennedy <https://ntrs.nasa.gov/citations/19940028444>`_.

For the spatial approximation of a terminal field and the role of
local polynomial degree, see :ref:`dgtd-feed-resolution`.

For uniform AB3, with the discrete Maxwell right-hand side :math:`F`,

.. math::

   U^{n+1}=U^n+\frac{h}{12}(23F^n-16F^{n-1}+5F^{n-2}).

The negative real stability interval ends at :math:`-6/11`. On a
flattened tetrahedron the damping from upwind fluxes alone can exceed
this limit at the wave-based step. The solver therefore also estimates
the face mass relative to the volume mass. Let :math:`T_f` be the
reference triangle mass embedded at the volume nodes on face :math:`f`.
Sort the four factors :math:`s_f=2|f|/|\det J_K|` in decreasing order
and set :math:`s_5=0`. With reference volume mass :math:`M`, define

.. math::

   b_K = \sum_{i=1}^4(s_i-s_{i+1})
          \lambda_{\max}\!\left(\sum_{j=1}^{i} T_j,M\right).

This bounds the largest generalised eigenvalue of the weighted trace
mass because each difference is nonnegative. Permuting the vertices
leaves the eigenvalues of each subset unchanged, so four reference
eigenproblems suffice for the whole mesh. For example, the electric
jump penalty on an interior face satisfies

.. math::

   \frac{\|\mathbf e^- - \mathbf e^+\|^2}{Z^-+Z^+}
   \le \frac{\|\mathbf e^-\|^2}{Z^-} + \frac{\|\mathbf e^+\|^2}{Z^+}.

The corresponding magnetic inequality uses the reciprocal impedances.
The local damping estimate starts at :math:`c_K b_K` and adds the
conductivity and pole rates and the largest directional PML damping
in the tetrahedron, including physical and virtual port backings.
Each resistive gap adds :math:`\beta/R`
to its participating elements, where :math:`\beta` is the voltage
response rate to a unit terminal current. A rational network contributes
the largest magnitude of its local gap/load eigenvalues after elimination
of the direct capacitance. The AB3 step times this sum
is capped at 0.5 on each tier. Checking the upwind and absorber rates
separately can admit an unstable sum on the slow tier. The wave and absorber
constraints still apply, and the complete coupled spectrum also depends
on the material laws and the time partition.

Local AB3 assigns a stride :math:`s\in\{1,2,4,8\}` to each element,
limited by the requested number of levels and its step estimate. The 3D
solver starts with :math:`2S` RK4 fine steps, where :math:`S` is the
largest stride actually used. The standalone 2D solver uses RK4 for the
first two output intervals, even if the slowest level is empty. Each
level saves its own history every :math:`sh`, so all levels have three
equally spaced field samples when AB3 begins.

Consider a face whose slower trace has samples
:math:`U_0,U_{-1},U_{-2}` spaced by :math:`sh`. For a step ratio
:math:`r`, the faster neighbor needs the mean over subinterval
:math:`j=0,\ldots,r-1`. Integrating the quadratic extrapolant in
units of the slower step gives

.. math::

   a_j &= \frac{j+1/2}{r},\qquad b_j=\frac{j(j+1)+1/3}{r^2},\\
   \overline U_j &= U_0 + a_j(U_0-U_{-1})
       +\tfrac12(b_j+a_j)(U_0-2U_{-1}+U_{-2}).

For :math:`r=1` this gives the AB3 weights :math:`(23,-16,5)/12`.
For :math:`r=2` the weights are :math:`(17,-7,2)/12` and
:math:`(29,-25,8)/12`. The same expression covers direct ratios of
four and eight, even when intermediate levels are empty.

In the reverse direction the slower element uses the average of the
:math:`r` fast interval means. Each pair of communicating levels has
its own accumulator. At a common endpoint, shorter steps finish first,
so the slower history remains available until the last fast prediction.
Linearity of the interior flux gives opposite integrated fluxes on the
two sides over the common interval. The temporal error still depends on
the chosen steps. See `Grote and Mitkova <https://arxiv.org/abs/1109.4480>`_
for multirate Adams–Bashforth methods.

The standalone modal port keeps launch and reference tetrahedra and
the active backing layers on the fine clock. RK startup initialises
the two auxiliary variables of each PML component. Subsequent AB steps
use their interval means with the curl on the same tier. The product of
the local step and peak directional PML damping is limited to 0.35.
The modal sheet drive is piecewise linear between recorded samples.
Every fine interval lies in one such segment, so the midpoint gives
its exact mean. Electric and magnetic modal amplitudes are projected
at the common output times.

.. _dgtd-source-integration:

Impressed sources and gated waveforms
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A point dipole tests the element basis at its physical position.
The update applies the inverse physical mass matrix, including the
Jacobian for a curved element. At a shared face, edge or vertex the
adjacent elements divide the load equally. Their constitutive laws must
agree. See :ref:`dgtd-source-placement` for placement restrictions.

On a fully active interval RK4 evaluates the waveform at each stage.
When a gate cuts a step, RK4 uses the interval mean so a pulse between
stages can still contribute. AB3 and Verlet also use interval means.
Two-point Gauss quadrature integrates the active portion and divides
by the full interval duration. This rule also applies to resistive
voltage sources, transmission lines and network drives. A hard source
constrains the endpoint voltage. Source elements advance on the
finest local time step.

Terminal and plane-wave timing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An AB step uses the same extrapolated interval mean for the gap voltage
and network pole currents. Write :math:`V` for the gap voltage, :math:`S`
for the generator voltage, :math:`F` for the free voltage rate and
:math:`I` for current into the load. For a direct conductance :math:`G`,
capacitance :math:`C` and pole currents :math:`x_j`,

.. math::

   \dot V &= F-\beta I,\\
   \dot x_j &= p_j x_j + r_j(V-S),\\
   (1+\beta C)I &= G(V-S)+\sum_j\Re x_j+C(F-\dot S).

The drive uses two-point Gauss quadrature over the fine interval. For
the capacitor, the mean of :math:`\dot S` is the endpoint difference
divided by :math:`h`. The solver imposes a hard voltage constraint after
each fine step, including the intermediate step between output samples.
At a sample time it evaluates the instantaneous free rate to recover the
constraint current into the mesh, :math:`(\dot S-F)/\beta`, without
advancing any pole state.

For a TF/SF sheet the waveform reaches each node at a different time.
The AB update integrates its delayed, piecewise linear signal over the
fine interval, clipping to the active drive window and splitting at
sample knots. Both traces of the sheet use the fine step.

Convergence of a pulsed response
--------------------------------

At a checkpoint the standalone solver integrates the instantaneous field energy
using the same nodal basis as the Maxwell update. If :math:`u_{K,c}` contains
the nodal values of field component :math:`c` on element :math:`K`, then

.. math::

   W = \tfrac12 \sum_{K,c} m_{K,c}\, u_{K,c}^{T} M_K u_{K,c},
   \qquad (M_K)_{ij} = \int_{\widehat K}
      \ell_i\ell_j\,|\det J_K|\,d\boldsymbol\xi .

Here :math:`m_{K,c}` is the instantaneous directional permittivity or
permeability. On an affine element the physical mass matrix reduces to
:math:`M_K=|\det J_K|M_{\mathrm{ref}}`. On a curved element the Jacobian
varies across the element and enters the mass integration. The sum
includes the absorber and virtual feed elements. A triangle mesh gives
energy per unit length along the invariant axis. For a dispersive material
this quantity measures the field contribution to energy.

For a monitored complex spectrum :math:`F_j(f)` at checkpoint :math:`j`,
the solver compares the norm of :math:`F_j-F_{j-1}` with the larger of the
two spectral norms at the same frequency. A relative floor of :math:`10^{-12}`
of the channel's band peak regularises spectral nulls. The solver checks
receiver and terminal traces and the incident and outgoing waves at
eigenmode ports. In 3D, NTFF uses the area-weighted spatial norm of each
tangential equivalent-current distribution. KSIR checks each field
component and its normal derivative separately on the surface. The solver
takes the largest fractional change over channels and frequencies. A check passes
when this change and :math:`W_j/\max_{k\le j}W_k` both meet their tolerances.
A sequence of passing checks terminates the solve after the excitation
has decayed. See :ref:`shared-convergence` for the stopping policy and HDF5 diagnostics.

.. _dgtd-curved-cfl:

Mapped elements and the wave step
---------------------------------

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

.. _dgtd-terminal-theory:

Terminal currents and voltages
==============================

.. _dgtd-volume-theory:

Volume ports and reciprocal work
--------------------------------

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

.. _dgtd-line-theory:

Finite-radius line ports
------------------------

A pair of end points fixes a length :math:`\ell` and an orientation
:math:`\hat{\mathbf t}`. It leaves the transverse distribution of
current unspecified. For an ideal filament in a homogeneous medium,
Ampère's law gives :math:`H_\phi=I/(2\pi r)` near the line. The magnetic
energy per unit length between radii :math:`a` and :math:`R` is

.. math::

   \int_a^R \frac{\mu}{2}|H_\phi|^2\,2\pi r\,dr
   = \frac{\mu I^2}{4\pi}\log\frac{R}{a}.

Sending :math:`a` to zero therefore has no finite self-inductance limit.
A mesh-dependent cutoff would change the input reactance on refinement.
A finite-radius line in 3D DGTD represents an impressed axial current
uniformly distributed over a disk of physical radius :math:`a`. Inside
the disk the magnetostatic field varies as :math:`Ir/(2\pi a^2)`. The
line adds no metal, wire boundary, skin effect or propagation law for
an unknown current. A model of a physical wire or antenna still needs
its conductor geometry.

Two distinct lengths
^^^^^^^^^^^^^^^^^^^^

``radius`` sets :math:`a` in metres. For ``radius="auto"`` the nominal
radius is :math:`a_0=c_0/(100 f_{\max})` using the design frequency in
:ref:`dgtd-terminal-geometry`. A two-point terminal without a known
band uses :math:`a_0=\ell/16`. A single point requires a band to infer
its length. Let :math:`d` denote the available radial clearance from the
axis. Native geometry accounts for the domain, recognised conductor end
faces and parallel neighbours. Two automatic parallel lines each receive
at most half their transverse separation. The construction uses

.. math::

   a_{\rm auto}=\min(a_0,d/4),\qquad
   B=\min(0.9d,\,3.6\max(a_0,a)).

An explicit :math:`a` replaces :math:`a_{\rm auto}`. The solver never
shrinks an explicit radius to force a fit. The numerical support radius
:math:`B` allows a smooth radial projection while leaving a margin at the
edge of the contact. The factors 3.6 and 0.9 are engineering choices for
the tested profile. They do not follow from Maxwell's equations. For a
centred gap between 4 mm square PEC contacts at 3 GHz, :math:`d=2` mm,
:math:`a=0.5` mm and :math:`B=1.8` mm. Geometry, frequency and the
user's choice determine the radius before the pilot. Neither element
size nor polynomial order enters this rule.

The solver checks for two planar PEC contacts covering the whole
support. Where they are present the compact correction requires a
single, isotropic, lossless, nondispersive medium. The derivation assumes
the longitudinal field is locally independent of the axial coordinate
between the electrodes. It approximates only the short-range part of
the response. With open ends or incomplete cap coverage the solver
integrates the physical disk directly. A time-gated ideal voltage source
also uses direct projection so that opening the circuit does not leave an
inductor carrying an undefined current. These cases require sufficient
mesh resolution at :math:`a`. Imported CAD may provide less clearance
information before meshing. Check ``FeedCompensation`` and
``FeedSupportRadius`` in the output. Use ``gap`` for a fitted distribution
in a different shape, near a material interface or for accurate local fields.

Projection and terminal power
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Set :math:`u=(r/B)^2` and :math:`\delta=(a/B)^2`. The target density
per unit :math:`u` is :math:`p(u)=1/\delta` on
:math:`0\le u<\delta` and zero elsewhere. The smooth density
:math:`q(u)=(1-u)^3\sum_{i=0}^2 c_i u^i` on the unit interval satisfies

.. math::

   \sum_{i=0}^2 {\rm B}(i+j+1,4)c_i
   = \int_0^1 u^j p(u)\,du = \frac{\delta^j}{j+1},
   \qquad j=0,1,2.

Here :math:`{\rm B}` is the Euler beta function. The first equation
normalises the total current. The next two match the second and fourth
radial moments. The polynomial can have signed lobes. It is used for the
field coupling and does not describe a physical conductor.

Let :math:`w=q(u)/(\pi B^2)` inside the support, with zero weight
outside. Direct projection uses :math:`w=1/(\pi a^2)` on the disk.
DGTD integrates each local basis function against the same density for
excitation and observation. With electric mass matrix :math:`M_\epsilon`
and field coefficients :math:`e`, define

.. math::

   b_i=-\int w\,\hat{\mathbf t}\cdot\boldsymbol\phi_i\,dV,
   \qquad V_q=b^T e,\qquad
   \left.\dot e\right|_{\rm port}=M_\epsilon^{-1} b I.

The instantaneous field work is :math:`V_q I`. Reversing the endpoints
negates both rows. For a constant axial field the measured voltage is
:math:`-\ell E_t`. The smooth projection uses volume quadrature on the
existing tetrahedra. A polar quadrature with axial integration handles
direct disk projection or a poorly sampled cutoff. It clips rays against
the barycentric faces of affine tetrahedra. Curved elements use the
physical inverse map. The line requires no cylindrical mesh partition.

Recovering the unresolved self impedance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For :math:`g=p,q` define three radial integrals

.. math::

   P_g(u)=\int_0^u g(v)\,dv,\qquad
   F_g(u)=\frac12\int_u^1\frac{P_g(v)}{v}\,dv,\qquad
   A_g(u)=\frac12\int_0^u F_g(v)\,dv.

The radial Poisson equation for the axial potential gives
:math:`F'_g=-P_g/(2u)`. The exterior logarithmic term is common to
the two unit currents. In the expansion of the transverse Green
operator :math:`(-\nabla_\perp^2+s^2\mu\epsilon)^{-1}` the leading
quadratic form is the magnetic energy, the next is the squared potential
and the third is the energy of the next Poisson solution. Subtracting
the smooth response from the physical one gives the local coefficients

.. math::

   d_0=\frac12\int_0^1\frac{P_p^2-P_q^2}{u}\,du,\quad
   d_1=\frac12\int_0^1(F_p^2-F_q^2)\,du,\quad
   d_2=\frac12\int_0^1\frac{A_p^2-A_q^2}{u}\,du.

Write :math:`K=\mu\ell/(2\pi)` and :math:`\tau=B\sqrt{\mu\epsilon}`.
Matching :math:`sK[d_0-d_1(s\tau)^2+d_2(s\tau)^4]` through fifth order
gives a series inductor and a parallel LC section in series with it,

.. math::

   Z_c(s)=s L_s+\frac{s L_p}{1+s^2 L_p C_p},\qquad
   L_p=K\frac{d_1^2}{d_2},\quad L_s=Kd_0-L_p,\quad
   C_p=\frac{\tau^2 d_2}{d_1 L_p}.

The solver requires positive coefficients and :math:`d_0d_2>d_1^2`.
For the 4 mm vacuum gap above, :math:`L_s=27.21` pH,
:math:`L_p=28.74` pH and :math:`C_p=47.73` fF. No impedance samples
enter this calculation. The expansion is local in space and in
:math:`|s\tau|`. A single transient covers a frequency band, but a
positive circuit does not establish accuracy at arbitrarily high
frequency or near its LC resonance.

Time stepping and observable voltage
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With generator :math:`S`, series resistance :math:`R` and current
positive into the field, :math:`I=(S-V_q)/(R+Z_c)` in the Laplace
domain. The reported physical terminal voltage is
:math:`V=S-RI=V_q+Z_c I`. A matched transmission line has
:math:`S=2V_{\rm inc}`. A hard source has :math:`R=0`. Its constraint
applies to the physical terminal voltage. For a rational load
:math:`Y=N/D` and :math:`Z_c=P/Q` the load current and physical voltage
obey

.. math::

   \frac{I_{\rm load}}{V_q-S}=\frac{NQ}{DQ+NP},\qquad
   \frac{V-S}{V_q-S}=\frac{DQ}{DQ+NP},\qquad I=-I_{\rm load}.

The solver advances the common poles with the fields and observes both
outputs from the same states. Standalone RK and AB runs include these
poles in the local step bound. AB3 predicts their interval means on the
fine clock. A DGTD subgrid eliminates the pole states in the electric
midpoint solve for Verlet and local Verlet. The DFT uses the resulting
physical voltage and current histories. There is no frequency-domain
adjustment to a completed simulation.

If :math:`I_p,V_p` denote the parallel inductor current and capacitor
voltage, the correction stores
:math:`U_c=(L_s I^2+L_p I_p^2+C_p V_p^2)/2`. Its power is
:math:`\dot U_c=(V-V_q)I`. For a passive spatial operator with loss
:math:`D_{\rm DG}\ge0` the combined continuous-time identity is

.. math::

   \frac{d}{dt}(U_{\rm DG}+U_c)=S I-RI^2-D_{\rm DG}.

This is a passivity result for the spatial discretisation. Explicit time
stepping still needs a stable step. Refine the tetrahedra and extend the
record independently. Compare complex input impedance and reflection at
the same radius. Near-field probes inside the numerical support see the
smooth mesh field, which can be less accurate than the terminal voltage.
For mesh controls see :ref:`dgtd-feed-resolution`.

.. _dgtd-sheet-theory:

Rectangular sheet ports
-----------------------

Use a :ref:`tagged Plate <dgtd-args-sheet>` when the current spreads
over a known width between two parallel contact edges. Let the current
direction be :math:`\mathbf t`, the gap length :math:`\ell`, the
width :math:`w` and the sheet normal :math:`\mathbf n` from the
minus to the plus side. For a current :math:`I` into the field, the
imposed surface density and jump conditions are

.. math::

   \mathbf K=\mathbf t I/w,\qquad
   \mathbf n\times(\mathbf H^+-\mathbf H^-)=\mathbf K,\qquad
   \mathbf n\times(\mathbf E^+-\mathbf E^-)=0.

This is a zero-thickness source. A finite width fixes the current
density without choosing a line radius or an extrusion thickness.
The magnetic field has a finite jump in the interior of the sheet.
The edges can still have large field gradients. The sheet prescribes
a uniform current across its width. A conductor with an unknown
surface-current distribution needs a different model.

**Upwind flux.** The mesh fits the rectangle with shared triangles.
DGTD pairs their two traces in the same node order. In a single
lossless isotropic medium of wave impedance :math:`\eta`, the
tangential electric flux is

.. math::

   \mathbf E_t^* =
   \{\mathbf E_t\}+\frac{\eta}{2}
   \left[\mathbf n\times(\mathbf H^+-\mathbf H^-)-\mathbf K\right].

Braces denote the arithmetic mean. The terminal measures
:math:`V=-\int_A\mathbf t\cdot\mathbf E_t^*\,dA/w`. Let
:math:`V_0` denote this same integral with the explicit current term
removed. Then

.. math::

   V=V_0+D I,\qquad D=\frac{\eta\ell}{2w},\qquad
   I=\frac{V_g-V_0}{R+D}.

Here :math:`V_g` is the open-circuit voltage, twice the incident
voltage for a transmission line, and :math:`R` is the source
resistance. DGTD includes :math:`D` in every circuit update.
The output restores :math:`V=V_g-RI` and uses the original reference
resistance for power waves. When the field satisfies the prescribed
jump, the two terms inside the square brackets cancel. Keeping only
the split electric source would penalise the physical magnetic jump
and introduce artificial loss.

Each neighbouring element receives half the electric source integral
and a magnetic correction with opposite signs on the two sides.
For a passive network of admittance :math:`Y(s)`, the field sees
:math:`Y/(1+D Y)`. The recorded network current enters the load, so
the physical voltage is :math:`V_0-D I_{\rm load}`. This sign change
also applies to the DFT used for convergence. In a subgrid the central
flux averages the two electric traces. The magnetic correction and
:math:`D` both vanish.

**Mesh check.** With native CAD and automatic feed grading,
the target size around the rim is the shorter side multiplied by
:math:`\min(0.5,p/6)` for field order :math:`p`. The same size bounds
and growth-rate condition as for lines apply. Refine the mesh at fixed
length and width. For the feed geometry see
:ref:`dgtd-terminal-geometry`.

**Analytical check.** The :download:`validation script
<../../testing/validation/sheet_feed.py>` places a 4 mm wide sheet
between the end plates of a 24 × 24 × 4 mm vacuum PEC cavity. It
compares the input impedance and :math:`H_x/I` 6 mm from the centre
against a separated sine-mode solution. For a square of side :math:`W`
write :math:`\gamma_m=\sqrt{(m\pi)^2+(sW/c_0)^2}` and
:math:`q_m=\sin(m\pi w/(2W))/(m\pi w/(2W))`. The impedance is

.. math::

   Z(s)=s\mu_0\ell\sum_{m=1,3,5,\ldots}
             q_m^2\,\frac{\tanh(\gamma_m/2)}{\gamma_m}.

One factor of :math:`q_m` represents the drive and the other the
voltage average. To suppress late reflections in the finite record,
the transform uses :math:`s=27\times10^9\,\mathrm{s}^{-1}+j2\pi f`
at 2.5, 7 and 11 GHz. These are damped transient checks. The results
below are the largest relative errors across those three points for
P2 fields, LTS-AB3 and a record of 0.8 ns.

.. list-table::
   :header-rows: 1

   * - Mesh target
     - Tetrahedra
     - Impedance
     - Magnetic field
   * - 4 mm
     - 800
     - 0.2833%
     - 0.2433%
   * - 2 mm
     - 1,969
     - 0.1278%
     - 0.1015%
   * - 1 mm
     - 12,318
     - 0.0492%
     - 0.0162%

.. code-block:: console

   python -m testing.validation.sheet_feed --csv sheet.csv

.. _dgtd-feed-resolution:

How DGTD resolves a feed
------------------------

For a 3D voltage source, transmission line or network terminal, give
DGTD the physical ``gap`` and direction when known. Otherwise the
solver projects a :ref:`finite-radius line <dgtd-line-theory>` onto
the tetrahedra. The warning reports the radius in metres.
Two endpoints set its length. One point centres a column of length
1/10 of the design free-space wavelength. The dimensions stay fixed
when DGTD changes the mesh. The default field order is P2. If you ask
for P1, the automatic sizing trial keeps P1.

Automatic local mesh sizing
^^^^^^^^^^^^^^^^^^^^^^^^^^^

For native 3D solids, automatic feed sizing initially requests an
element size of :math:`B\min(0.6,p/6)` near the line axis and at four
offsets of :math:`0.75B`. Here :math:`p` is the requested field order
and :math:`B` the planned support radius. The mesh size bounds still
apply. This grading requires a mesh growth rate of at least 1.2 and
``feed_refinement=True``. The support can be wider than the physical
current disk. No cylindrical interface is added to the mesh.

With native 3D solids, standalone ``lts-ab3`` and more than one time
level, DGTD checks the layer of tetrahedra touching the sides of each
feed. For lines it examines the cells carrying the projected current
and uses the actual projection radius as the reference radius. It uses
the largest outward distance from each side face to the neighbouring
cell's vertices. For a tagged volume the reference radius is
that of a circle with the same area as the gap. End caps and the length along the feed axis do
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

DGTD skips this trial for coupled subgrids, imported CAD and meshes,
STEP assemblies, eigenmode ports, prescribed local order maps and
explicit pilot refinement. It also skips remeshing when the mesh
limits leave no useful target or ``growth_rate`` is below 1.2.
For reproducing a particular fixed mesh use
``DGTDMesh(feed_refinement=False)``. All these runs still use the same
physical feed definition.

Why exterior resolution matters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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

Near a long, thin filament :math:`H_\phi \simeq I/(2\pi r)`. The
magnetic energy per unit length in an annulus is proportional to
:math:`\ln(r_{\rm outer}/r_{\rm inner})`. For zero inner radius
the energy integral contains :math:`\int_0^b dr/r`. Increasing the degree cannot
supply a missing physical length scale. See :ref:`dgtd-volume-theory`
for the voltage convention and the role of terminal charge.

A sharp radial estimate
^^^^^^^^^^^^^^^^^^^^^^^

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
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run the :download:`projection diagnostic
<../../testing/validation/feed_polynomial.py>` on a standalone 3D
solution with a tagged, convex prismatic transmission-line gap and an
affine mesh. Replace ``model.h5`` with your solution file. Select the
one-based HDF5 line index with ``--port``.

.. code-block:: console

   python -m testing.validation.feed_polynomial model.h5 --port 1 --degree 28 --csv projection.csv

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

Using a higher local order
^^^^^^^^^^^^^^^^^^^^^^^^^^

For a P2 reference and a P3 trial, set ``field_order=2`` on the solver
and ``max_order=3`` on the :ref:`joint refinement policy <dgtd-hp>`.
A P3 tetrahedron has 20 coefficients per scalar field, twice as many
as P2. Each trial also assigns its ceiling to protected cells such as
absorbing layers, terminal supports and Yee contacts. Even a small feed
can therefore make a higher ceiling expensive. Check the
:ref:`selection decision <dgtd-hp-report>` before attributing a change
in the solution to a higher local order.

Keep the CAD, radius, number of polygon sides, geometry order, UPML and
time window identical when comparing two degree maps. For a selected
mixed-order mesh, inspect
``/dgtd/hp/orders`` and ``/dgtd/hp/protected`` in the output.

In an antenna the end charges, fringing, conductor corners and return
current require a separate S-parameter convergence test.

Choosing the order with a time-step budget
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a P1 background, check the **exterior** cells first. At the 1%
radial target P1 suffices for :math:`h_r/a\le 0.328`. P2 can help
between 0.328 and 0.995. Beyond that, consider a better-shaped mesh or a
higher local order. For polygonal or square gaps use the projection
diagnostic to check the estimate. Keep P2 where it already resolves
the field. A polynomial increase can improve a near-field probe
without appreciably changing an S-parameter.

Check the response of the full solver. Verify the mesh frequency
limit in the background before increasing the field order near a source.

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

For a 4 mm vacuum gap with a cross section of 3.057 mm² and a 50 Ω
line, the load alone limits the step to about 169 fs.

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

Fitted sheet terminals
----------------------

The :ref:`sheet-port jump <dgtd-sheet-theory>` uses the central flux
inside a 3D subgrid. Each trace supplies half of the tangential electric
field. For sheet width :math:`w`, direction :math:`\mathbf t` and
rectangle :math:`A`, the voltage is

.. math::

   V=-\frac{1}{2w}\int_A \mathbf t\cdot
      (\mathbf E^-+\mathbf E^+)\,dA.

The electric mass dual injects the same half weight on each side.
Consequently the work of the sheet is :math:`VI` for current into the
field. The Verlet circuit uses this average in its midpoint solve.
Both neighbours of every sheet triangle advance on the fine clock.
The exported ``FeedFluxResistance`` is zero.

Terminals in a dispersive volume
--------------------------------

Let :math:`P` measure the terminal voltages and :math:`r` be the
open-circuit electric rate after the midpoint material solve. Let
:math:`L` be the reciprocal current lift through that same solve.
For current :math:`I` directed into the load, the corrected rate is
:math:`r-LI`. The voltage rate is :math:`F-BI` with :math:`F=P r` and
:math:`B=P L`. This also changes the electric midpoint by
:math:`-h L I/2`. The solver applies the resulting correction to every
polarisation state in the gap.

With series resistance :math:`R` and generator voltage :math:`S` at
the midpoint, the load equation becomes

.. math::

   (R+\tfrac h2 B)I=V^n+\tfrac h2 F-S .

For a matched transmission line use twice the incident voltage for
:math:`S`. Overlapping resistors are solved together. A hard source
uses :math:`R=0` and replaces the midpoint by the endpoint, giving
:math:`h B I=V^n+hF-S^{n+1}` while active.

A rational network adds a current for each pole of its admittance.
Writing :math:`w=h/2`, each midpoint pole current has the form

.. math::

   \bar x_j = a_j x_j^n+b_j(\bar V-\bar S),\qquad
   a_j=(1-wp_j)^{-1},\qquad b_j=w r_j a_j .

Define :math:`Y=G+\sum_j\Re b_j` and :math:`D=C+wY`. Elimination gives

.. math::

   (1+D B)I=Y(V^n-\bar S)+\sum_j\Re(a_jx_j^n)
             +D F-C(S^{n+1}-S^n)/h .

Here :math:`\bar S` is the average of the two generator samples.
Use the solved :math:`\bar V=V^n+w(F-BI)` to advance
:math:`x_j^{n+1}=2\bar x_j-x_j^n`. Reported currents use the
instantaneous gap equations at the host sample times.

Finite-radius lines at the midpoint
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A point or endpoint pair uses the same :ref:`radial projection
<dgtd-line-theory>` as standalone DGTD. Both ``verlet`` and
``lts-verlet`` apply the projection and its reciprocal lift on the
patch clock. The Yee exchange uses the fields on the patch boundary.
The numerical support of the line must fit entirely inside that patch.

For a compensated line, :math:`P` samples the field over the smooth
support. With load admittance :math:`Y_L` and series correction
:math:`Z_c`, insert the poles and residues of
:math:`Y_L/(1+Z_cY_L)` into the midpoint equations above. For a source
of resistance :math:`R` use :math:`1/(R+Z_c)`, including :math:`R=0`
for a continuously driven ideal source. The circuit and fields advance
together. At a host sample, the physical terminal voltage is
:math:`S+RI` for current directed into the load. The exported source
current ``Itotal`` points in the opposite direction. A network uses the
load-voltage observation derived in :ref:`dgtd-line-theory`. A directly
projected disk or a named volume uses the original midpoint equations.

.. _dgtd-mode-theory:

Eigenmode ports and modal projection
====================================

Eigenmode port
--------------

On curved triangles the solver maps the transverse Nédélec functions
with the covariant Piola transformation, which preserves tangential line
integrals. It projects the resulting fields onto the DG trace using the
physical area element. The port also uses this area element to compute
modal power and tracking overlap. Impedance walls use the arc length
along the mapped rim.

Take the guide axis to be :math:`z` and write a forward field as
:math:`\mathbf E(x,y)\exp(j\omega t-j\beta z)`. Thus attenuation
corresponds to :math:`\operatorname{Im}\beta<0`. On each aperture
triangle the solver uses :math:`\epsilon_c=\epsilon-j\sigma_e/\omega`
and :math:`\mu_c=\mu-j\sigma_m/\omega`. It represents the transverse
electric field :math:`\mathbf e` by first-kind Nédélec functions of order
:math:`r` and :math:`w=E_z/(j\beta)` by continuous degree-:math:`r`
polynomials. Here :math:`1\le r\le p` and :math:`p` is the DG field
order. On the reference triangle the transverse space is

.. math::

   [\mathcal P_{r-1}]^2 \oplus
   \{(-y,x)q : q\in\widetilde{\mathcal P}_{r-1}\},

where the tilde denotes homogeneous polynomials. Each edge carries
:math:`r` tangential controls and the triangle interior carries
:math:`r(r-1)` controls. Reversing an edge reverses its control order
and the sign of its tangential basis. The gradient of the longitudinal
space belongs to the transverse space. Both traces fit on the DG face.
At PEC rims the tangential electric degrees of freedom and the boundary
values of :math:`w` vanish. With physical transverse coordinates,
the two weak equations for test fields :math:`\mathbf v,q` are

.. math::

   \omega^2(\epsilon_c\mathbf e,\mathbf v)
   -(\mu_c^{-1}\nabla_t\times\mathbf e,\nabla_t\times\mathbf v)
   &=\beta^2\big(\mu_c^{-1}(\mathbf e+\nabla_t w),\mathbf v\big),\\
   \big(\mu_c^{-1}(\mathbf e+\nabla_t w),\nabla_t q\big)
   &-\omega^2(\epsilon_c w,q)=0.

Here each inner product integrates over the aperture with the conjugated
test function. A surface-impedance wall with impedance :math:`Z_s(\omega)`
retains the electric trace along its edge and the longitudinal electric
field. On its rim :math:`\Gamma_s` the first left-hand side gains the term
:math:`-j\omega\int_{\Gamma_s} e_t\overline{v_t}/Z_s\,dl`; the second gains
:math:`+j\omega\int_{\Gamma_s}w\overline q/Z_s\,dl`. These terms apply the
wall law to both tangential electric components. The transverse magnetic trace in isotropic media follows from
:math:`\mathbf h=\beta\,\hat{\mathbf z}\times(\mathbf e+\nabla_t w)/(\omega\mu_c)`.
The default is :math:`r=\min(p,2)`. A related mixed-element formulation and a
half-loaded waveguide benchmark appear in the
`DOLFINx waveguide demo <https://docs.fenicsproject.org/dolfinx/v0.10.0.post0/python/demos/demo_half_loaded_waveguide.html>`_.

Matching reference and launch meshes use a permutation of the DG face
nodes. For independent triangulations, let :math:`\phi_i` and
:math:`\psi_j` be the target and source basis functions. The launch trace
is the solution of :math:`M_t u_t=C u_s`, where

.. math::

   (M_t)_{ij}=\int_{K_t}\phi_i\phi_j\,dA,\qquad
   C_{ij}=\int_{K_t\cap K_s}\phi_i\psi_j\,dA .

The solver integrates each triangle intersection and checks its material
assignment. This preserves the integral of a discontinuous trace. In a
two-conductor guide the terminal voltage uses Gauss integration on each
edge of the path between conductors.

Tracking and polarization
^^^^^^^^^^^^^^^^^^^^^^^^^

The normalised aperture eigenvalues are proportional to the squared
effective indices :math:`n_i^2=(\beta_i/k_0)^2`. DGTD uses the complex
square, including its phase, to identify candidate groups. For a pair
the dimensionless separation is

.. math::

   \delta_{ij}=\frac{|n_i^2-n_j^2|}{\max(1,|n_i|^2,|n_j|^2)} .

For a larger group, the numerator is the largest pairwise difference
and the denominator uses the largest squared magnitude in the group.
The spread must stay within ``cluster_gap``, which defaults to
:math:`10^{-3}` at N1 and :math:`10^{-5}` at N2 through N4. The same
criterion applies at every anchor and during mesh verification.
Squaring removes the sign of :math:`\beta`, so the solver checks the
propagation branch separately.

Near cutoff, the square root that maps the eigenvalue to the propagation
constant magnifies small differences between the roots. Comparing the
squared indices avoids this sensitivity. A nominally repeated group has
spread at most :math:`10^{-12}`. A rotated eigenvector must also pass the
pencil residual and weak divergence checks. For a split pair within the
search window, the physical aperture and the computed fields must support
the same rotational symmetry before DGTD forms polarisation channels.

The symmetry check maps rim vertices within :math:`10^{-9}` of the aperture
width, verifies wall laws, and checks that rotations and reflections map
the material tensors to their counterparts. The same operations need a
vertex permutation preserving every triangle to count as mesh symmetries.
For a rotation through :math:`2\pi/n`, the two angular harmonics of order
:math:`m` rotate through :math:`2\pi m/n`. When the latter rotation is
:math:`\pm I`, it cannot distinguish the two directions. For example,
fourfold symmetry alone leaves the two TE21 roots free to split.

For a user-selected linear polarisation, let :math:`P` contain the two
requested unit directions in the transverse plane. A rotation or reflection
:math:`R` acts on the pair by :math:`P^{-1} R P`. For :math:`n \geq 3` the
rotation generator has the two distinct eigenvalues
:math:`\exp(\pm 2\pi i/n)`. This selects the E1 doublet of Cnv. In Cn the
two eigenvalues label separate complex singlets, so the solver also requires
a repeated root before constructing linear combinations. A pair of even
and odd Cs singlets has only a mirror to distinguish the two fields.

At each solve, the tracker verifies the action on the electric and magnetic
fields, including the sign reversal of the axial magnetic vector under
reflection. For a Cnv generator that maps between different triangulations,
the solver allows interpolation error up to the same field leakage bound
used in the harmonic search. It checks the discrete symmetry labels reported
in ``modal_basis`` at the stricter field tolerance.

The tracker reserves the members of a persistent group before assigning
individual modes. It combines the electric and magnetic fields into
:math:`(\mathbf E,\eta_0\mathbf H)`, where :math:`\eta_0` is the free-space
impedance. Let :math:`Q_1,Q_2` be the bases at two successive frequencies
after weighting by the triangle mass matrices and orthonormalising.
Their overlap score is

.. math::

   s=\sigma_{\min}^2(Q_1^H Q_2).

The weakest principal direction determines the score, so a rotation
inside the same span leaves :math:`s=1`. A passing span can continue up
to ten times the original search window, capped at :math:`10^{-3}` for
this extension, provided the symmetry check still succeeds. The default
overlap threshold is 0.8. Low scores trigger additional frequency solves.

For an isolated mode the same joint field overlap normally sets the
phase at the next frequency. Across cutoff the modal impedance changes
between reactive and real. To preserve the voltage reference, the tracker
uses the electric field overlap alone for this phase adjustment when
that overlap is nonzero. Both fields still determine the mode identity.

For a propagating pair the solver normalises its Hermitian real-power
matrix and uses a polar decomposition of transverse electric moments
to choose the requested axes. When the mean transverse field vanishes,
angular moments of the longitudinal fields can identify the higher-order
pair. At successive frequencies the solver aligns the bases by singular
value decomposition. Write :math:`b=T a` for the conversion from channel
to native amplitudes. Translation over distance :math:`d` uses

.. math::

   a(z+d)=T^{-1}\operatorname{diag}
   \big(\exp(-j\beta_i d)\big)T a(z).

The launch compensates the relative phase and attenuation over its offset.
The incident wave is measured at the reference plane. The two native
propagation constants remain separate, including when only one channel is
requested. A channel combining distinct roots can have a nonzero residual
when fitted to a single propagation constant. The native residuals in
``modal_basis`` measure the accuracy of the eigenproblem solve.

Broadband fields near cutoff
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :ref:`local Rayleigh--Ritz projection <tracking-ritz-projection>`
uses the mixed aperture unknowns :math:`(\mathbf E_t,w)`, where
:math:`E_z=j\beta Lw`. These unknowns remain available even at a zero
root. A line aperture uses its primary scalar field. At each excitation
FFT frequency between anchors the solver evaluates the boundary and
material laws, projects the aperture matrices and reconstructs the
fields from the selected roots. A split pair contributes both native
roots to the launch phase correction.

For a pulse that spans cutoff, a propagating profile carries unit forward
power. A purely evanescent profile has unit complex-power magnitude. This
keeps the below-cutoff incident field measurable without counting it as
transported power. Both scales use the conjugated Poynting integral.

The DFT frequencies in ``EigenmodeBand`` are full aperture solves.
At exact lossless cutoff the forward and backward fields coincide.
The solver keeps a finite field for tracking and omits the channel from
the reciprocal inverse and the incident power spectrum.

Projection onto port channels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For reciprocal materials define the unconjugated reaction matrix
:math:`G_{mn}=\int_A(\mathbf e_m\times\mathbf h_n)\cdot\hat{\mathbf z}\,dA`.
For the measured phasors, set
:math:`x_n=\int_A(\mathbf E\times\mathbf h_n)\cdot\hat{\mathbf z}\,dA`
and :math:`y_m=\int_A(\mathbf e_m\times\mathbf H)\cdot\hat{\mathbf z}\,dA`.
Then :math:`V=G^{-T}x`, :math:`I=G^{-1}y`, and the incoming and outgoing
coefficients are :math:`a=(V+I)/2` and :math:`b=(V-I)/2`.
Propagating profiles are scaled to unit forward time-average power.
The power test uses the *conjugated* Poynting integral. It checks whether
the forward/backward and intermodal interference terms permit the usual
squared-amplitude power interpretation. For a real time-domain field,
the positive-frequency sheet spectrum multiplies the complex modal profile
by the source spectrum. Conjugate negative frequencies supply the
corresponding in-phase and quadrature time signals.

.. _dgtd-aperture-theory:

Reduced eigenproblem on a waveguide aperture
--------------------------------------------

Shen, Zha and Podilchak, *CUDA-Accelerated Refined Arnoldi Solver for
Periodic Electromagnetic Structures*, use a quadratic pencil for the
periodic 3D field. For their companion form, applying the shift-invert
operator to :math:`[v_1;v_2]` can be done by solving

.. math::

   (A_0 + \sigma A_1 + \sigma^2 A_2) w_1
     &= -(A_1 + \sigma A_2) v_1 - A_2 v_2, \\
   w_2 &= v_1 + \sigma w_1.

This halves the dimension of that sparse factorisation. A general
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
factorisation has the original mixed dimension and the basis has only
the transverse dimension. The residual criterion uses the full equations,

.. math::

   \frac{\|Ax-\lambda Bx\|_2}
        {\max\{\|Ax\|_2+|\lambda|\,\|Bx\|_2,\,
                    10^{-2}(k_0 L)^2\|Bx\|_2\}}
       \leq \mathrm{residual\_tolerance}.

At cutoff both terms in the relative scale vanish. The second scale
measures the remaining defect in units of squared effective index, as in
the Yee test. The same scaling applies to projected fields between
anchors, with ``midpoint_tolerance`` as the in-band threshold.

The usual cutoff checks, weak Gauss diagnostics and mode tracking still
apply. The port model assumes a uniform guide along the propagation axis.
A periodic Bloch cell requires its own volume formulation.

For up to 90 transverse unknowns, the GPU applies the shifted solves
and the CPU diagonalises the full reduced matrix. Larger cuts use
restarted block Arnoldi. Given :math:`T V_m = V_{m+p} \bar H`, each
refined Ritz vector minimises :math:`\|(\bar H-\mu \bar I)y\|_2` over
unit vectors :math:`y`, where :math:`\bar I` is the identity padded with
zero rows. The smallest right singular vectors give the coefficients
of the trial loads :math:`V_m y`. A repeated root uses independent
singular vectors so that both polarisations remain available.

Lossy guides can have a dominant mode far from the real axis. The sparse solvers
centre their searches over the material loss range and expand the set of
candidates when the current search radius is too small. Expansion reuses
the sparse factorisation and stops with an error if the workspace limit
prevents coverage.

A reactive impedance wall can support a mode concentrated near the wall
whose propagation constant lies well outside the bulk range. On a line
aperture, the GPU solver uses the endpoint terms in the weak form to
enlarge the search interval. On a vector aperture, all iterative solvers
estimate transverse decay at the rim and allow for localisation near two
walls at a corner. For strong inductive loading, a small projection of
the constrained operator on the CPU also estimates distant roots. These
estimates guide the choice of shift. Each returned eigenpair still has to
pass the full residual check. A small residual alone cannot establish that
the search found every higher-ranked mode. Check mode order and field
localisation as the aperture mesh is refined.

.. _dgtd-coax-reference:

Port observables and radiation
------------------------------

The same aperture eigenproblem yields the TEM mode of a homogeneous
two-conductor line. Its transverse electric field is curl free, so the
voltage integral from the inner rim to the outer rim is independent of the
path. With the positive axis pointing into the device, define

.. math::

   V_0=\int_{\mathrm{inner}}^{\mathrm{outer}} \mathbf e\cdot d\boldsymbol\ell,
   \qquad F=\int_A(\mathbf e\times\mathbf h^*)\cdot\hat{\mathbf s}\,dA,
   \qquad Z_0=\frac{|V_0|^2}{F^*}.

DGTD integrates along a connected path of mesh edges and fixes the phase
so the inner-to-outer voltage is real and positive. The exported
``line_impedance`` is independent of the eigenvector amplitude.

For peak phasors and real :math:`Z_0`, the power waves are
:math:`a=(V+Z_0I)/(2\sqrt{2Z_0})` and
:math:`b=(V-Z_0I)/(2\sqrt{2Z_0})`. Their squared-magnitude difference is
the mean power into the device. Driving port 1 gives :math:`S_{11}=b_1/a_1`
and :math:`S_{21}=b_2/a_1`. The vacuum coax check uses radii 2 and 4.6 mm
and reference-plane separation :math:`L=12` mm. Its TEM reference is
:math:`Z_0=\eta_0\ln(4.6/2)/(2\pi)`,
:math:`S_{11}=0` and :math:`S_{21}=\exp(-j2\pi fL/c_0)`.

.. figure:: ../../examples/dgtd/coaxial_monopole/figures/through.png
   :alt: Measured input reflection, transmission magnitude and phase error of the coax through-line on Cython and CUDA for standalone DGTD.

   The finite input reflection is the numerical residual for a matched
   line. Zero dB transmission and zero phase error are the analytic
   references in the middle and right panels. The OpenMP and CUDA
   results overlap. The P2/Q2 mesh had 7,482 physical tetrahedra and
   24,840 in the two matched guides. Over 3–6 GHz the peak reflection
   was −116.48 dB. The largest transmission magnitude and phase errors
   were 0.0000419 dB and 0.000394°. The :download:`complex samples <../../examples/dgtd/coaxial_monopole/results/through.csv>`
   include the TEM reference at each measured frequency.

For a radiating device, integrate the Love currents
:math:`\mathbf J_s=\mathbf n\times\mathbf H` and
:math:`\mathbf M_s=-\mathbf n\times\mathbf E` on a closed surface in a
homogeneous, lossless medium. The two tetrahedra sharing an interior
mesh face can give different tangential fields. The native DGTD
transform pairs the face nodes and Fourier-transforms a single set of
:ref:`numerical currents <dgtd-ntff-flux>` per face. Standalone DGTD
uses the upwind flux, which includes tangential jump terms. Inside a
DGTD subgrid the centred flux uses the mean of the two traces.
The exterior Green function gives the
transverse far field at each requested angle. The :ref:`monopole comparison <dgtd-antenna>` uses both polarisations.

Plane waves and modal ports in a subgrid
----------------------------------------

The electric update uses the incident magnetic jump over the full fine
step. Each magnetic update uses the incident electric jump over its
own half step. A TF/SF drive integrates the delayed linear interpolant
over these intervals. The modal drive samples its launch signal at each
interval midpoint. An integer counter locates the substeps relative
to the host sample time.

For a planar matched guide the fill must be lossless and nondispersive.
The solver implements the single-axis stretch :math:`1+d/s` with
damping rate :math:`d` and Laplace variable :math:`s`. The tangential
components acquire a local decay rate :math:`d`. The normal component
has the factor :math:`s/(s+d)=1-d/(s+d)`, which uses one auxiliary
state. Both use the local midpoint update on the fine tier.

In a 3D modal backing PML, centred DG traces alone can excite growing
grid modes. On faces internal to the absorbing layer and its ideal end
and side walls, add the upwind jump penalty from :ref:`dgtd-interior-flux`.
This penalty depends on the field being updated. Use a trial rate to
predict that field at the midpoint and re-evaluate the local flux.
The explicit midpoint damping estimate limits :math:`h c_K b_K`
to 1.8 in the feed, using the trace bound in :ref:`dgtd-time-theory`.

The port has one axial stretch. Let :math:`D` be its projected damping
operator from :ref:`dgtd-pml-theory`, :math:`r` the corrected curl and
:math:`u` half the duration of this electric or magnetic update. The
transverse product of two different profiles vanishes. One auxiliary
polynomial :math:`v` per field component suffices. For a transverse
component, the midpoint update uses

.. math::

   y = (I+uD)^{-1}D(v^n+ur),\qquad
   r_{\mathrm{PML}} = r-y,\qquad v^{n+1} = v^n+2u(r-y).

For the axial component it uses

.. math::

   y=D(v^n+ur),\qquad
   r_{\mathrm{PML}} = r+y,\qquad v^{n+1} = v^n+2ur.

The trial leaves all histories unchanged. Where an impedance wall meets
the port absorber, the local wall solve includes the same stretch in its
magnetic lift and corrects :math:`v^{n+1}` with the final wall current.

.. _dgtd-radiation-theory:

Field spectra and the near-field to far-field transform
=======================================================

.. _dgtd-dft-theory:

Volume monitor transform
------------------------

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

.. _dgtd-ntff-flux:

Equivalent surface currents
---------------------------

Each triangle contributes once. At each synchronised sample the solver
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
centred currents, retaining the two cross products alone. In 2D the
same choice of trace supplies the scalar and its normal derivative on
each contour edge.

.. _dgtd-rcs-theory:

Bistatic radar cross section
----------------------------

A separate scattering test replaces the driven feed with an incident plane
wave and measures the scattered field. For incident amplitude :math:`E_0`,
the absolute bistatic radar cross section is

.. math::

   \sigma(\hat{\mathbf r})=4\pi\lim_{r\to\infty}
        r^2\,\frac{|\mathbf E_{\rm scat}(r\hat{\mathbf r})|^2}{|E_0|^2}.

The :ref:`TF/SF source <dgtd-scattered-plane-wave>` adds the incident
tangential electric and magnetic traces at the faces of the injection box.
The PEC sphere lies inside the box, where the wall condition enforces
zero total tangential electric field. Outside the box the unknown is the
scattered field. The NTFF monitor there supplies the distance-scaled
far field. At each frequency its RCS uses
:math:`|E_\theta|^2+|E_\phi|^2` and the incident Fourier amplitude
computed with the same time window.

.. _dgtd-cut-error:

Angular error against the Mie solution
--------------------------------------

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

.. _dgtd-subgrid-theory:

The Yee–DGTD interface
======================

At the boundary of a DGTD subgrid, Ampère's law couples the shared
electric samples to the adjacent exterior Yee magnetic samples and
the DG magnetic trace. These interface samples advance on the fine
clock. The rest of the Yee grid advances on the host clock.

The :ref:`two-target example <dgtd-targets>` uses the default
``"lts-verlet"`` integrator. The shared edges take the finest step,
while interior elements can take larger steps. With ``"verlet"`` the
whole subgrid uses the same fine step. See :ref:`dgtd-subgrid-integrator`
for the controls and :ref:`dgtd-flux-theory` for the nodal element operators.

Interior DG fluxes
------------------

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
centred averages

.. math::

   \mathbf e^* &= \frac{Z^+\mathbf e^-+Z^-\mathbf e^+}{Z^-+Z^+},\\
   \mathbf q^* &= \frac{Z^-\mathbf q^-+Z^+\mathbf q^+}{Z^-+Z^+}.

The complementary weights cancel the two elements' interface work.
At a PEC wall the traces are :math:`(0,\mathbf q^-)`, and at a PMC wall
they are :math:`(\mathbf e^-,0)`. Both give zero power through the wall.
With these choices, electric rates depend on the magnetic field and
magnetic rates depend on the electric field, apart from local
conductivity and polarisation terms.

Local sources and loads enter the appropriate electric or magnetic
update. In 3D the absorber behind a modal port also damps tangential
jumps within that layer. Neither changes the set of Yee samples used
at the six outer faces.

Projecting the electric field and returning the magnetic current
----------------------------------------------------------------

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

The alternating trace takes its electric value from the Whitney
projection and its current from the DG magnetic field. For an outward
DG normal, the trace and its corresponding weak load on the Yee grid
are

.. math::

   E_f^* = P_f e,\qquad q_f^*=-\mathbf n\times\mathbf H_D,\qquad
   j_\Gamma=\sum_f B_f^T q_f^* .

An edge shared by two box faces receives current from both faces.
Since :math:`M_f P_f=B_f`, the transposed cross-mass on the return
path cancels the semidiscrete interface work,

.. math::

   \dot{\mathcal E}_\Gamma
       =e^T j_\Gamma-\sum_f(E_f^*)^T M_f q_f^*=0.

The Yee electric update divides the resulting load by the edge mass.
This mass accounts for the exterior portion of each dual volume, including
edges and corners. For related treatments see the mass-compatible
nonconforming projection of `Kozdon and Wilcox <https://arxiv.org/abs/1410.5746>`_
and the three-dimensional Yee power balance of `Bekmambetova, Zhang and Triverio
<https://doi.org/10.1109/TAP.2018.2869617>`_.

.. _dgtd-2d-transfer:

Tangential traces in two dimensions
-----------------------------------

TM uses a separate fit for the axial electric vertices, with the three
exterior quarter cells counted at each corner. TE uses the electric edges
on each side. The broadband correction takes first differences along
each side, leaving shared TM corner vertices unchanged. Applying the
correction and its transpose in opposite directions preserves the power
pairing. The correction is fitted to reduce artificial reflections over a
pulse bandwidth. Individual frequencies and near-field samples can still
show larger errors.

In :ref:`a planar subgrid <dgtd-2d-coupling>` a side is a line.
For TM the shared electric field varies linearly between adjacent
Yee vertices. For TE the component along the side is constant on
each Yee edge. On a nonmatching mesh each DG edge can overlap several
Yee intervals. Integrating over the overlaps gives the electric drive
for the DG elements. The transpose of the same coupling matrix returns
the magnetic contribution to the Yee update. Using the same intervals
in both directions preserves the interface power balance.

For a coordinate :math:`\xi\in[0,1]` along one Yee interval, the
interpolation weights are :math:`(1-\xi,\xi)` for TM and :math:`(1)`
for TE. Let :math:`A` be the in-plane area of a Yee cell. Before
matching, each shared electric sample has exterior dual area
:math:`A/2`, except at a TM corner where three exterior quarter cells
give :math:`3A/4`. A normal TM magnetic sample on a side has area
:math:`A/2`. In TE the axial magnetic sample lies at a cell centre.

The :ref:`planar profiles <dgtd-2d-interface-matching>` use separate
mass tables for each polarisation and exterior medium. In the
:ref:`mass notation below <dgtd-interface-matching-theory>`, TM uses
:math:`C,M,R` and TE uses :math:`C,M,B`. The compact profile changes
only the masses. The broadband profile also transforms the shared
electric vector by

.. math::

   S = I + w D^T D ,

where :math:`D` takes first differences between consecutive samples
on the same side. TM omits pairs containing a corner vertex. TE uses
the distinct tangential edges on each side. The transform preserves
constant traces because :math:`D\mathbf 1=0`. Apply :math:`S^T` to
the magnetic return before dividing by the electric mass. The
:ref:`two-target model <dgtd-targets>` uses :math:`w=0.05`. The
``trace_weight`` attribute of ``/dgtd/yee_storage`` records this value.

Time stepping at the subgrid boundary
-------------------------------------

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
without necessarily lowering the edge frequencies. The subgrid
therefore limits the fine step using the DG Courant factor
:math:`\nu` and the shared-edge bound,

.. math::

   h_\Gamma = \frac{\nu}{\sqrt{L_\Gamma}}, \qquad
   h_{\rm lim} = \min(h_{\rm DG}, h_\Gamma, h_{\rm port}).

Here :math:`h_{\rm DG}` includes the element sizes, field order, wave
speeds, conductivity and pole rates. The separate 3D port limit
:math:`h_{\rm port}` takes the smaller of the jump-damping limit and
the reciprocal of the largest positive backing damping rate. In 2D
the clock uses only the element and shared-edge limits. Without a
separate limit use :math:`h_{\rm port}=\infty`. Given the host step
:math:`\Delta t`, the subgrid chooses equal substeps per host half step,

.. math::

   m=\max\!\left(1,\left\lceil\frac{\Delta t}{2 h_{\rm lim}}\right\rceil\right),
   \qquad h=\frac{\Delta t}{2m}.

For the lossless equations, mass-normalise the fields and write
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

Local steps inside the subgrid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``"lts-verlet"``, partition the fast curl by its electric columns.
Group :math:`s\in\{1,2,4,8\}` uses step :math:`sh`. The setting
``lts_levels`` limits the number of groups to between one and four.
Each local step must fit within a Yee half step. The first group
includes the shared Yee edges. Each group updates magnetic rows in its
own elements and across their faces. The shared edge columns also update
all boundary magnetic rows. The reverse update uses the matching rows
of the adjoint. This includes the flux contribution across a level
boundary even when the neighboring electric field stays fixed.

Write :math:`V_s(sh)` for one group step using the three updates above.
Compose the steps symmetrically,

.. math::

   B_1=V_1(h),\qquad B_s=B_{s/2}\,V_s(sh)\,B_{s/2}.

An empty level contributes the identity for :math:`V_s`. For example,
:math:`B_2=V_1(h)V_2(2h)V_1(h)`. One :math:`B_8` applies eight fine
steps, four double steps, two quadruple steps and one step of length
:math:`8h` when all levels are occupied.

For the largest active stride :math:`S`, the number :math:`m` of
fine steps in a Yee half step is rounded up to a multiple of :math:`S`.
Then :math:`h=\Delta t/(2m)`. Apply :math:`m/S` copies of :math:`B_S`
on either side of the exterior Yee update. Each electric
polarisation history uses its element's step. A magnetic conductivity
term must act only once per unit physical time, so a magnetically lossy
element and its face neighbours stay in the first group. The same rule
applies to impedance walls and modal port backings. Both sides of a
TF/SF sheet and all elements of each terminal gap also use :math:`h`.
Consecutive magnetic half steps with the same electric fields can
reuse the curl and the shared edge impulse when there is no magnetic
loss, impedance wall, modal port or TF/SF source. An electric terminal
still updates once per fine step, including when the magnetic curl is reused.

Limiting aliasing in the Verlet exchange
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
mass-normalised coordinates. The same substitution applies to the slow
term in the discrete energy below. Pairing these operators preserves
the work balance. The filter acts only on this slow exchange. The
shared-edge step limit applies even when the filter is inactive.

.. _dgtd-interface-matching-theory:

Matching the exterior Yee masses
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This section treats a three-dimensional box. The
:ref:`planar profiles <dgtd-2d-transfer>` share the mass convention
but use their own coefficients and a one-dimensional trace transform.

Use the Yee spacing as length unit and divide each mass by its homogeneous
full-cell value. At a flat face with exterior :math:`x<0`, the three compact rows
have indices :math:`j=0,1,2`. The electric tangential and magnetic normal
samples lie at :math:`x=-j`. The other two components lie at :math:`x=-j-1/2`.
Write :math:`f_0=1/2` and :math:`f_1=f_2=1`. In the face interior the mass
weights are

.. math::

   m_{E_t}=C_j,\quad m_{H_t}=M_j,\quad
   m_{H_n}=f_j^2/R_j,\quad m_{E_n}=1/B_j .

The normal magnetic coupling has the factor :math:`f_j` on each of the two
incidence maps. Eliminating that field gives stiffness :math:`f_j^2/m_{H_n}`.
Eliminating the normal electric field gives :math:`1/m_{E_n}`. Consequently
the baseline rows :math:`(f_j,1,f_j,1)` reproduce geometric clipping. With
oriented Faraday incidence :math:`D` including these geometric factors, each
Yee contribution uses

.. math::

   \mu\,m_H\,\dot H = D E,\qquad
   \epsilon\,m_E\,\dot E = -D^T H + j_\Gamma .

Here the incidence includes the spatial finite-difference scale and
:math:`j_\Gamma` is the DG return per unit full-cell volume. Both terms in
the electric equation use the same revised inverse mass. The normal
magnetic and tangential magnetic rates use the same magnetic weights
in both the shared and exterior parts of their stencils.

For a sample shared by several face prisms, count its incident exterior
cells. Each contributes one quarter of an electric dual volume or one
half of a magnetic dual volume. Scale the share in each prism by the
corresponding mass ratio to geometric clipping. Cells outside the box
in two or more directions keep unit ratio. For example, a tangential
edge at a box crease has two corrected quarters and one unmodified
quarter, with total weight :math:`C_0+1/4`. Sum the contributions before
applying the inverse. A single clock owns each independent sample.

In a source-free Yee cell with all six magnetic faces on the host
clock, the oriented sum of the six full electric circulations cancels.
Thus the forward difference of :math:`\mu m_H H` has zero change on
this clock. The same argument does not generally hold for
:math:`\mu H` when the six directional weights differ. In cells touching
the fine clock, synchronise all six magnetic samples before measuring
the flux and divide the mass by the exterior fraction of each sample.
Neither the exterior cancellation nor the energy invariant implies
pointwise zero divergence in the DG elements.

The ``"compact"`` profile uses fixed coefficients calibrated for both
incident polarisations at full Courant in vacuum. For a cubic host, the
dimensionless step in a lossless homogeneous background is
:math:`T=c_0\Delta t/(\Delta x\sqrt{\epsilon_r\mu_r})`.
The calibration uses :math:`T=1/\sqrt{3}`. A dielectric host changes
:math:`T` even at the same global step. The current weights are restricted
to exterior Yee layers with :math:`\epsilon_r=\mu_r=1`.
At full Courant, the fit uses oblique TE and TM waves on a periodic
tetrahedral half-space with 10 and 6 Yee cells per wavelength. It
penalises reflected power relative to geometric Whitney coupling, loss
of principal transmission, temporal sidebands and phase error. The rows
below are rounded in order from the interface outwards.

.. math::

   \begin{pmatrix}
   C_0 & M_0 & R_0 & B_0 \\
   C_1 & M_1 & R_1 & B_1 \\
   C_2 & M_2 & R_2 & B_2
   \end{pmatrix} \simeq
   \begin{pmatrix}
   0.463918 & 1.007471 & 0.386225 & 1.011903 \\
   1.157248 & 1.022403 & 1.196309 & 1.007181 \\
   0.931779 & 0.970126 & 0.917466 & 0.980916
   \end{pmatrix}.

The fit preserves the sums of :math:`M_j`, :math:`R_j` and :math:`B_j` over the three rows and
allows the sum of the electric weights :math:`C_j` to vary.
The row sums defining the exchange bound include the revised electric
and magnetic masses. Apply the original ramp and cap to this bound.
The coefficients stay fixed throughout integration, with no iteration
over the fine clock.

For a constant weighted normal flux density
:math:`\mu (m_{H_n}/f_j)H_{n,j}=\mu H_*` in the middle of a flat face,
the ordinary field samples obey

.. math::

   \frac{(H_{n,0},H_{n,1},H_{n,2},H_{n,3})}{H_*}
       = (2R_0,R_1,R_2,1) \simeq (0.7724,1.1963,0.9175,1).

The fourth sample is in the unmodified host. The half-weighted first
sample and the next two samples have the same sum as in vacuum with
Whitney coupling. Their individual differences persist under refinement
because the coefficients are fixed. Place field probes outside the
three rows when comparing with an unmodified Yee solution.

The full-precision rows are in ``gprMax/dgtd/matching.py``. Positive
masses define a storage metric. Stability of a finite box also requires
the slow and fast step bounds for the assembled operators.

Broadband matching and oblique incidence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Both broadband profiles extend the exterior ladder to
:math:`j=3` and add a transverse operator :math:`S` before Whitney
interpolation. Both the face-interior and perimeter profiles preserve the
geometric column sums of :math:`M,R,B`. The coefficients are fixed
throughout a run and require no time history.

On a flat face normal to :math:`x`, set
:math:`q=(2\sin(k_y/2),2\sin(k_z/2))^T` with wave numbers in radians
per Yee cell. In Cartesian tangential coordinates, after removing the
edge offsets, the interior symbol is

.. math::

   S = I + a q q^T + b \left((q^Tq) I - q q^T\right)
       + d (q_y^2-q_z^2) \operatorname{diag}(1,-1).

The first two corrections act on the longitudinal (TM) and transverse
(TE) components. The last distinguishes axial from diagonal propagation
in the face and can mix polarisations. The operator is the identity at
normal incidence. On the mesh, use the Gram matrices of differences
between consecutive collinear edges, differences between opposite edges
of a tile, and oriented tile circulations. Their coefficients are
:math:`a+d`, :math:`a-d` and :math:`b-a`, respectively.

For Whitney interpolation :math:`W` and its unweighted current return
:math:`J`, use :math:`WS` and :math:`S^T J`. The inverse electric mass
acts **after** the transpose. This order preserves the power pairing
where adjacent edges have different masses. Recompute the exchange bound
with both maps. The Yee incidence matrices are unchanged.

Straight edges and corners
^^^^^^^^^^^^^^^^^^^^^^^^^^

At either end of each face coordinate, the tile weights rise through
:math:`0,1/4,3/4,1` with distance from the nearer crease. For both
broadband profiles, let :math:`u,v` be the two raised-cosine
weights of a tile. Interpolate its mass ratios using three weights

.. math::

    w_f=uv,\qquad w_e=u(1-v)+(1-u)v,\qquad w_c=(1-u)(1-v).

The face interior uses ``rows``, a straight crease uses ``edge_rows``
and a corner uses ``perimeter_rows``. The weights are nonnegative and
sum to one. Average over incident tiles before inverting each mass.
On a two-by-two face the corner weight is one on every tile.
An elongated narrow face can still have a nonzero straight-edge weight.

Use the same three difference matrices as in the planar construction.
For each term its coefficient on a tile is :math:`w_f` times the planar
coefficient plus :math:`w_e` times the corresponding entry of
``edge_transverse``. The entries apply directly to collinear differences,
opposite-edge differences and circulations, in that order. For collinear
differences average the coefficients on the two tiles meeting each
electric edge, then average the two edge values at the midpoint.
This correction annihilates constant Cartesian fields and retains the
transpose pairing, including where two faces share an edge.

Only the collinear term can be negative. Each electric edge belongs to
at most two collinear pairs, so the unweighted difference Gram matrix
has norm at most four. The most negative coefficient is approximately
:math:`-0.04121`, giving a lower eigenvalue bound of 0.835 for the
transverse map. The slow time-step check below concerns the exterior
masses and curl.

The calibration used a ten-cell vacuum cube with a P2 tetrahedral mesh.
The fit used first differences of the complex scattered fields for axial,
face-diagonal and body-diagonal illumination at 10, 8 and 6 host cells per
wavelength. It penalised lateral scattering separately from the integrated
power. The face-interior symbol and the two-cell cube were held fixed.

Transmission phase through a finite box
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

At axial incidence the full-Courant Yee phase per cell is
:math:`2\arcsin(\sqrt{3}\sin(\pi/(\sqrt{3}N)))`, where :math:`N` is
the number of host cells per free-space wavelength. Its excess over
:math:`2\pi/N` is cubic at low frequency. If the tetrahedral mesh
propagates close to the vacuum phase, this error accumulates with the
distance between the two interfaces. A fixed phase adjustment at the
faces can compensate only part of the error over a range of box lengths.

The ``"broadband-phase"`` option adds a mass correction to the
``"broadband"`` profile. For each tangential electric and magnetic
component, take the three slow samples along the face normal in
rows 1, 2 and 3. Apply the difference matrix

.. math::

   D = \begin{pmatrix}1&-1&0\\0&1&-1\\1/2&0&-1/2\end{pmatrix}.

These differences vanish for a constant field. Their quadratic form
starts at second order in the normal wavenumber, allowing a cubic
leading change in phase. The correction acts on three projections
per group of samples on the face. To form these groups, divide each
transverse direction into the smallest odd number of equal intervals
with nominal width at most 16 cells. Assign the staggered samples
symmetrically. A group contains up to 17 samples along an axis,
including its endpoints.

For line :math:`i` in a group, let :math:`w_i` be the incident-cell
average of :math:`(1+u)(1+v)/4`, including the half shares at the
boundary. With :math:`W=\sum_i w_i`, define the three projections

.. math::

   P_{i0}=\frac{w_i}{\sqrt{W}},\qquad
   P_{id}=P_{i0}\sqrt{\eta_d}\frac{x_{id}-\bar{x}_d}{s_d},\quad d=1,2 .

The coordinates follow the next two Cartesian axes cyclically after
the normal. The mean and standard deviation use weights :math:`w_i/W`.
Set the slope to zero if the variance vanishes. The slope factor is
0.55 for E parallel to the slope direction or H perpendicular to it,
and 0.18 otherwise. These columns measure the spatially uniform part
and the first-order variation of the wave across the group.

Let :math:`p` be the tangential component's row of ``phase_weights``.
With :math:`L` the box
length in cells along the normal, set

.. math::

    B=\min(1,\max(0,(L-2)/6)) D^T\operatorname{diag}(p)D,\qquad
    \Delta M=(P P^T)\otimes B .

The short-path factor limits overcompensation for thin subgrids. Both
three-by-three blocks are positive semidefinite. Thus adding the
projected masses preserves the slow-curl bound of the edge profile.
The normal component and fast exchange are unchanged. The correction
to field energy is the sum of three quadratic forms in the projected
line samples. The instantaneous spatial coupling is confined to each
group and can scatter a plane wave into other transverse directions.
There is no single plane-wave reflection coefficient for the finite
group. The angular response depends on its size and on polarisation.

For a plane wave with transverse samples
:math:`z_i=\exp(\mathrm{i}\,\mathbf{q}\cdot\mathbf{x}_i)` and the
same normal profile on every line, the fraction of the corresponding
line-by-line mass correction retained by the group is

.. math::

    G(\mathbf{q})=\frac{\|P^T z\|^2}{W}
    =1-\sum_{d=1}^2 (1-\eta_d)s_d^2 q_d^2
       +O(\|\mathbf{q}\|^4).

The taper separates along the two coordinates. Consequently the mean
and centred slopes are mutually orthogonal in the weighted inner
product before multiplication by the weights. The projection bound
gives :math:`0\le G\le 1`. A uniform wave retains the entire added
mass, while the slope terms control the initial decrease with transverse
wavenumber. This fraction describes the added quadratic energy alone.

Write :math:`U=P\otimes I_3`, :math:`C=I_3\otimes B` and let
:math:`M_0` be the diagonal base mass. The inverse correction is

.. math::

   -M_0^{-1}U(I_9+C U^T M_0^{-1}U)^{-1}C U^T M_0^{-1}.

Setup solves a nine-by-nine system per group and retains two sparse
maps for each field. The CPU, CUDA and Metal updates evaluate those maps
once per host step, without additional field histories.

Slow curl at a finite box
^^^^^^^^^^^^^^^^^^^^^^^^^

The slow vacuum curl admits a local check even when the masses vary
along a face. Partition the exterior into one prism per surface tile,
as deep as the matched rows, and ordinary single cells elsewhere.
Use local electric and magnetic mass matrices :math:`D_E,D_H` and
omit the shared electric edges, which belong to the fast group.
Let :math:`K` contain the oriented face circulations. Give a face on
the boundary between two pieces half its circulation and half its
magnetic mass in each piece. Assign electric masses by the same
incident-cell fractions used in the exterior assembly.

In units of one Yee spacing and unit wave speed, the squared slow
frequency limit is :math:`4/T^2=12`. The local test is

.. math::

   \begin{pmatrix}
      12D_E & K^T \\
      K & D_H
   \end{pmatrix} \succeq 0.

The Schur complement gives :math:`K^T D_H^{-1} K \preceq 12D_E`.
The block matrix is affine in both masses, so checking each endpoint
profile covers any convex blend in mass. Identifying common degrees of
freedom and summing the blocks preserves this inequality at edges and
corners. The shared normal magnetic face has no slow circulation.
The exchange filter is contractive in mass-normalised coordinates.
The projected tangential correction is positive semidefinite, so
adding it to the diagonal base masses preserves the inequality.

The matched prism blocks are positive definite. An ordinary cell
can reach the bound, but fixing the four electric edges of one face
to zero reduces its largest squared frequency to 10. Thus a null
vector of the assembled block must vanish on the matched prisms,
then on each neighboring ordinary cell in a finite face-connected
vacuum exterior. This argument does not supply a uniform gap as the
box grows or certify the fast DG step, material updates or PML.

Discrete energy in a closed lossless cavity
-------------------------------------------

For the source-free, lossless, nondispersive problem with closed boundaries,
substitution of the three Störmer–Verlet updates shows that each group
preserves

.. math::

   Q=\tfrac12\|H\|^2+
      \tfrac12\sum_i\left(\|E_i\|^2-\tfrac{s_i^2}{4}\|C_iE_i\|^2\right).

All other electric groups stay fixed during an update, so each group
preserves the same quadratic. Include one term per active local step
size, using the curl of that group's electric columns, as well as
the exterior term with :math:`s_s=\Delta t`. It is positive when
:math:`s_i\|C_i\|_2<2` for each group. For the fast group, write the
mass-normalised curl as :math:`C_f=[C_{\rm DG}, B]`, ignoring the sign
of the magnetic rate. Then

.. math::

   h^2\|C_f\|_2^2 \le h^2\|C_{\rm DG}\|_2^2 + h^2 L_\Gamma
        \le h^2\|C_{\rm DG}\|_2^2 + \nu^2 .

The edge limit reserves at most :math:`\nu^2\le 1` of the squared
Verlet stability limit of 4 for the edge term. The volume curl still
requires its own step estimate. Ordinary field energy can oscillate
while :math:`Q` stays constant. This invariant applies to the centred
Verlet scheme. Conductivity and passive loads dissipate energy, dispersive
poles store material energy and modal backings absorb outgoing waves.

The :ref:`closed-cavity benchmark <dgtd-subgrid-ringdown>` counts each
physical volume once and independently evaluates the modified energy.
The separate PEC sphere benchmark measures angular scattering error against
Mie theory. Energy conservation alone leaves phase error, mesh geometry
error and jumps of normal magnetic flux across DG faces unconstrained.

.. _dgtd-subgrid-ringdown:

Field energy after the source switches off
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use a source checkout for the stability studies in this section.
Run the commands from the directory containing ``testing/``.

A short pulse excites a 60 mm closed PEC cavity. After the source
switches off, the fields repeatedly cross the subgrid boundary.
A sphere of radius 6 mm inside a 24 mm DGTD box exercises the curved
operators and broadband interface. The default refinement pilot retained
the coarse mesh of 1,674 P2/Q2 tetrahedra. Of these, 367 were
curved. LTS-Verlet used 40 fine steps per full-Courant Yee step.

.. code-block:: console

   python -m testing.dgtd.subgrid_stability.run_orders --gpu 0 --orders 2 --steps 50000 --interval 100 --output runs/cavity_sphere
   python -m testing.dgtd.subgrid_stability.plot_orders --runs runs/cavity_sphere --output runs/cavity_sphere

.. figure:: ../../testing/dgtd/subgrid_stability/figures/sphere_energy.png
   :alt: Field energy and discrete invariant in the cavity with a curved sphere

   The field energy oscillates after the pulse. The peak sampled
   relative deviation of the corrected invariant from the 2–6 ns median
   was :math:`8.99\times 10^{-15}` over 50,000 host steps.
   Each panel uses its own median and vertical scale.

Vacuum cavity with different interface settings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The archived cavity study compares all five interface settings at full
Courant on the same mesh of 384 P2 tetrahedra. The vacuum box spans
eight host cells along each axis, so the phase correction acts at
full strength. Each run checks the field energy and the time-discrete
invariant. The invariant includes the step-size correction.

.. code-block:: console

   python -m testing.dgtd.subgrid_stability.run_matching --gpu 0 --output runs/subgrid_stability/matching
   python -m testing.dgtd.subgrid_stability.plot --matching --runs runs/subgrid_stability/matching --output runs/subgrid_stability/matching

.. figure:: ../../testing/dgtd/subgrid_stability/figures/stability_matching.png
   :alt: Changes in field energy and the discrete invariant in a full-Courant vacuum cavity for each matching profile.

   Each profile ran for 50,000 host steps (288.875 ns) in double
   precision on CUDA. Both rows show changes relative to the
   corresponding 2–6 ns median. The separate ``"auto"`` run
   selected ``"broadband"`` and reproduced its energy record.

From 2 ns onward, the largest sampled relative deviation of the invariant
was :math:`5.77\times 10^{-15}` across all five runs. For
``"broadband-phase"``, the monitor includes the projected electric
and magnetic energies and the deviation reached
:math:`3.00\times 10^{-15}`. These measurements apply to the closed
lossless cavity over the recorded interval.

Longer runs with Whitney coupling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The archived long runs use the original two-cell box with
``--interface-matching none``. At
this width the phase correction would vanish. The first run uses
vacuum, the second places a 3 mm lossless cube of relative permittivity
4 inside the DG box, and the third uses a uniform Yee grid in vacuum.

.. code-block:: console

   python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --lts-levels 2
   python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --lts-levels 2 --loaded
   python testing/dgtd/subgrid_stability/run_fdtd.py --gpu 0
   python testing/dgtd/subgrid_stability/plot.py --runs runs/subgrid_stability --output runs/subgrid_stability

.. figure:: ../../testing/dgtd/subgrid_stability/figures/stability_lts.png
   :alt: Ringdown energy histories for the vacuum and dielectric-loaded cavities.

   The vacuum traces overlap near 0.278 nJ. Circles mark the Yee
   reference. The dielectric case uses a different pulse and stores
   about 0.114 nJ. All runs span 500,000 host steps (1.444 µs) in
   double precision on CUDA.

The field energy counts the DG volume once and clips the Yee dual
volumes at the subgrid boundary. The maximum sampled relative
deviation of the invariant from the
2–6 ns median was :math:`1.33\times 10^{-15}` in vacuum and
:math:`2.66\times 10^{-15}` with the dielectric.
In the Yee-only control it was :math:`8.88\times 10^{-16}`. This check
applies to closed, lossless, nondispersive models with centred fluxes.

The two-level LTS-Verlet run used the longer step on 24 of 168
tetrahedra in the dielectric case. On these two-cell meshes,
``--host-courant 1`` activates the exchange filter. The loaded case
then reached 2.889 µs with maximum deviations of
:math:`1.67\times 10^{-15}` for Verlet and
:math:`2.55\times 10^{-14}` for LTS-Verlet. Use a fresh output directory
for each comparison and pass the same ``--integrator`` to both DGTD
runs and the plotting script.

To exercise all four levels, add ``--graded`` to the vacuum DGTD
run. In a full-Courant P2 test, 6, 9, 354 and 33 tetrahedra used
:math:`h,2h,4h,8h` respectively. Each Yee half step contained 112
fine steps. Over 50,000 Yee steps (288.875 ns), the maximum relative
deviation of the invariant was :math:`6.44\times 10^{-15}`.
The median field energy over the final 4 ns was 0.0333% above
the 2–6 ns median.
