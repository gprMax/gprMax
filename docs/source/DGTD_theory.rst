*************************
Theory of the DGTD solver
*************************

On a Yee grid, an electric edge and its surrounding magnetic samples enter
a discrete circulation. In discontinuous Galerkin time-domain (DGTD)
models, each triangle in 2D or tetrahedron in 3D carries a polynomial
for each field component.
The two elements at a face can therefore give different tangential fields.
The standalone solver uses a Maxwell Riemann solver to supply a common
trace to both elements while keeping the volume mass matrix local.
For the :ref:`buried cylinder <dgtd-ascan>`, see the
:ref:`planar equations <dgtd-planar-theory>`. For a 3D application,
see the :ref:`monopole example <dgtd-antenna>`. A DGTD subgrid uses
centered interior traces, local damping within port absorbers and an
alternating trace at the Yee boundary. See :doc:`DGTD_subgrid_theory`
for the coupled equations.

.. contents:: On this page
   :local:
   :depth: 1

Maxwell fields on a tetrahedron
===============================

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
therefore carry 4, 10, 20, 35, 56 and 84 vector samples per field. Face neighbors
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
---------------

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
gives the oriented area vector. The centered solver integrates this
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

Directional and dispersive media
================================

A tetrahedron can carry a different material along each Cartesian axis.
For component :math:`i`, the electric equation becomes

.. math::

   \epsilon_0\epsilon_{\infty,i}\dot E_i =
      (\nabla\times\mathbf H)_i-\sigma_{e,i} E_i-\sum_m \dot P_{im}.

Each electric pole contributes a local polarization at every field node.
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
to weight its centered averages. The exact anisotropic characteristic impedance
also depends on face orientation and polarization.

The Verlet subgrid integrator uses the implicit midpoint method for
the local constitutive system. See :doc:`DGTD_subgrid_theory`. RK4
advances the poles at the same stages as the fields. AB3
stores two previous samples of every active pole on its element's time
tier. Its field and pole updates use averages over the same interval.
The local time-step estimate includes the fastest directional wave speed,
the electric and magnetic loss rates and a norm bound on the local
polarization evolution matrix.

Interior flux and walls
=======================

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
==============================

For a :ref:`two-dimensional model <dgtd-2d>` choose the cyclic
coordinate order :math:`(u,v,w)` so that :math:`w` is invariant.

The two polarizations share a scalar and vector form. In TM set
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
----------------------------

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

Explicit time integration
=========================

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
even when its longest edge is comparable to those of its neighbors. The
default Courant factor :math:`C` is 0.75 for RK4 and 0.25 for both
AB3 methods. See :ref:`dgtd-curved-cfl` for curved elements. Absorber
rates and synchronization with the output or host grid can impose a
smaller step. For an explicit terminal or rational load with estimated
rate :math:`\lambda_K`, the RK step on its elements is further limited
to :math:`(1/\Delta t_K + \lambda_K/2.5)^{-1}`. This leaves room for
the wave update while resolving the local circuit dynamics. The
low-storage coefficients are given by
`Carpenter and Kennedy <https://ntrs.nasa.gov/citations/19940028444>`_.

For the spatial approximation of a terminal field and the role of
local polynomial degree, see :doc:`DGTD_feed_resolution`.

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

This bounds the largest generalized eigenvalue of the weighted trace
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
the active backing layers on the fine clock. RK startup initializes
the two auxiliary variables of each PML component. Subsequent AB steps
use their interval means with the curl on the same tier. The product of
the local step and peak directional PML damping is limited to 0.35.
The modal sheet drive is piecewise linear between recorded samples.
Every fine interval lies in one such segment, so the midpoint gives
its exact mean. Electric and magnetic modal amplitudes are projected
at the common output times.

Terminal and plane-wave timing
-------------------------------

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
================================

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
of the channel's band peak regularizes spectral nulls. The solver checks
receiver and terminal traces and the incident and outgoing waves at
eigenmode ports. In 3D, NTFF uses the area-weighted spatial norm of each
tangential equivalent-current distribution. KSIR checks each field
component and its normal derivative separately on the surface. The solver
takes the largest fractional change over channels and frequencies. A check passes
when this change and :math:`W_j/\max_{k\le j}W_k` both meet their tolerances.
A sequence of passing checks terminates the solve after the excitation
has decayed. See :doc:`DGTD` for the stopping policy and HDF5 diagnostics.

Cartesian PML
=============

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
Thus the background conductivity and polarization poles continue through
the layer, including at edges and corners where two or three stretches
overlap. A port backing uses one axial stretch profile shared by all
materials in the aperture.

Eigenmode port
==============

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
-------------------------

The initial search compares effective indices :math:`n_i=\beta_i/k_0`
with the dimensionless separation

.. math::

   \delta_{ij}=\frac{|n_i-n_j|}{\max(1,|n_i|,|n_j|)} .

The default search window is :math:`10^{-3}` at N1 and :math:`10^{-5}`
at N2 through N4. The eigenpair residual tolerance is independent of
this window. A nominally repeated group has spread at most
:math:`10^{-12}`. A rotated eigenvector must also pass the pencil residual
and weak divergence checks. A pair with a larger separation can define two
polarization channels when the physical aperture and the computed fields
support that symmetry.

The symmetry check maps rim vertices within :math:`10^{-9}` of the aperture
width, verifies wall laws, and checks that rotations and reflections map
the material tensors to their counterparts. The same operations need a
vertex permutation preserving every triangle to count as mesh symmetries.
For a rotation through :math:`2\pi/n`, the two angular harmonics of order
:math:`m` rotate through :math:`2\pi m/n`. When the latter rotation is
:math:`\pm I`, it cannot distinguish the two directions. For example,
fourfold symmetry alone leaves the two TE21 roots free to split.

For a user-selected linear polarization, let :math:`P` contain the two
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
after weighting by the triangle mass matrices and orthonormalizing.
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

For a propagating pair the solver normalizes its Hermitian real-power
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

Projection onto port channels
-----------------------------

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

.. _dgtd-coax-reference:

Port observables and radiation
==============================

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
DGTD subgrid the centered flux uses the mean of the two traces.
The exterior Green function gives the
transverse far field at each requested angle. The monopole comparison in
:doc:`DGTD` uses both polarizations.

.. _dgtd-mie-reference:

PEC sphere and the Mie reference
================================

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

The PEC Mie series supplies the reference for a sphere of radius 16 mm in
vacuum. A pulsed plane wave illuminates the sphere through a 40 mm
total-field/scattered-field box in DGTD and a 36 mm box in FDTD. A 42 mm
NTFF box samples the scattered field in both cases.

To isolate the effect of mesh spacing, this study uses straight-sided
tetrahedra (Q1), RK4 time stepping and no refinement pilot. At each size
cap P1 and P2 use the same mesh. For curved geometry, adaptive refinement
and local time stepping, see the :ref:`order study <dgtd-sphere-orders>`.

Keeping P2 fixed and reducing the bulk mesh cap from 8 to 6 to
4 mm reduces the band RMS angular RCS error from 2.71% to 1.44% to 0.66%.
P1 on the same three meshes gives 4.89%, 2.62% and 1.27%, respectively.
At each frequency this metric is the relative :math:`L^2` error in linear
RCS over 61 directions in each principal plane. All seven frequencies
from 2 to 5 GHz carry equal weight. The 0.75 mm Yee control gave 10.37%
with the same observation surface, physical domain and record length.

.. figure:: ../../images_shared/dgtd_pec_mie_rcs.png
   :alt: Absolute bistatic RCS in two principal planes for a PEC sphere, comparing Mie theory with P1 and P2 on three tetrahedral meshes and FDTD on three Yee grids.

   The forward direction is zero degrees and backscatter is 180 degrees.
   The panels use absolute RCS in dB relative to one square metre. This
   retains amplitude errors that normalization to a pattern peak would hide.

Download the :download:`absolute RCS samples <../../testing/dgtd/pec_sphere/results/absolute_rcs.csv>`
and :download:`mesh and timing comparison <../../testing/dgtd/pec_sphere/results/comparison.csv>`.
