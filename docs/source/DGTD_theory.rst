*************************
Theory of the DGTD solver
*************************

In a Yee grid, an electric edge and its surrounding magnetic samples enter
a discrete circulation. In a tetrahedral discontinuous Galerkin time-domain
(DGTD) mesh, each element carries a polynomial for each field component.
The two elements at a face can therefore give different tangential fields.
A Maxwell Riemann solver supplies the common trace used in both updates.
This couples neighboring elements while keeping the volume mass matrix
local. The runnable antenna model is in :doc:`DGTD`.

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
are :math:`N_p=(p+1)(p+2)(p+3)/6` nodes per tetrahedron. P1 through P4
therefore carry 4, 10, 20 and 35 vector samples per field. Face neighbors
share the geometry of their triangular face and retain separate field
coefficients there. Increasing :math:`p` raises the field approximation
order on the existing planar facets.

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

Both :math:`M_{K,ij}=(\ell_i,\ell_j)_K` and the face mass :math:`M_f`
are obtained from polynomial integrals on a reference simplex and an
affine map. If :math:`R_f` restricts volume values to face nodes, the
lift :math:`M_K^{-1} R_f^T M_f` distributes the face correction among
the volume coefficients. The volume curl uses three reference derivative
matrices and the inverse element Jacobian. This is the nodal Maxwell
formulation described by
`Hesthaven and Warburton <https://doi.org/10.1006/jcph.2002.7118>`_.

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

Explicit time integration
=========================

The default five-stage, fourth-order low-storage Runge–Kutta method evaluates
the element curl and face lift at every stage. The element step estimate is

.. math::

   \Delta t_K = C\left[
       \frac{(p+1)^2 c_K}{d_K}
       + \max\left(\frac{\sigma_e}{\epsilon},\frac{\sigma_m}{\mu}\right)
       \right]^{-1},\qquad
   c_K=\frac{1}{\sqrt{\epsilon\mu}},\qquad
   d_K=\frac{6 |K|}{|\partial K|}.

Here :math:`d_K` is the insphere diameter. A sliver can control the time step
even when its longest edge is comparable to those of its neighbors. The
default Courant factor :math:`C` is 0.75 for RK4 and 0.25 for AB3. Absorber
rates and synchronization with the output or host grid can impose a
smaller step. The low-storage coefficients are given by
`Carpenter and Kennedy <https://ntrs.nasa.gov/citations/19940028444>`_.

For uniform AB3, with the discrete Maxwell right-hand side :math:`F`,

.. math::

   U^{n+1}=U^n+\frac{h}{12}(23F^n-16F^{n-1}+5F^{n-2}).

The two-rate implementation assigns step :math:`h` to fast elements and
:math:`2h` to eligible slow elements. RK startup fills the histories.
Let :math:`U_0,U_{-1},U_{-2}` be three consecutive slow traces, spaced
by :math:`2h`. During the two fast updates, the interval means obtained
from their quadratic extrapolant are

.. math::

   \overline U_1=(17U_0-7U_{-1}+2U_{-2})/12,\qquad
   \overline U_2=(29U_0-25U_{-1}+8U_{-2})/12.

The slow update uses the mean of the two fast interval traces. The interior
flux is linear in the two traces, so the two elements receive opposite
integrated flux over the common interval. This property concerns flux
balance. The temporal error still depends on the chosen step. The
multirate coefficients follow
`Grote and Mitkova <https://arxiv.org/abs/1109.4480>`_.
The PML-backed eigenmode port uses RK4.

Cartesian PML
=============

A coordinate stretch :math:`s_i(s)=1+d_i/s` along each Cartesian axis
gives the inverse constitutive multiplier :math:`s_i/(s_j s_k)` for
component :math:`i`, where :math:`i,j,k` are cyclic. If :math:`u` is
one electric or magnetic component and :math:`r` its ordinary DG update
including its face lift, the time-domain implementation advances

.. math::

   \dot u=r+\psi,\qquad
   \dot\psi=(d_i-d_j-d_k)r-d_jd_k u-(d_j+d_k)\psi.

Each damping rate rises cubically from the physical region into its
absorber. The coax backing uses an axial stretch restricted to the shielded
extension. The exterior PML uses the directional stretches of the outer
box, including their combinations at edges and corners.

In a conductive guide the backing uses a single axial stretch, common to
all materials in the aperture. Let :math:`\gamma=\sigma_e/\epsilon` for
an electric component and :math:`\gamma=\sigma_m/\mu` for a magnetic
component. The driving curl in the memory equation is then
:math:`r+\gamma u`. Applying the stretch to this curl retains the
ordinary material loss in :math:`\dot u=r+\psi`.

Eigenmode port
==============

Take the guide axis to be :math:`z` and write a forward field as
:math:`\mathbf E(x,y)\exp(j\omega t-j\beta z)`. Thus attenuation
corresponds to :math:`\operatorname{Im}\beta<0`. On each aperture
triangle the solver uses :math:`\epsilon_c=\epsilon-j\sigma_e/\omega`
and :math:`\mu_c=\mu-j\sigma_m/\omega`. It represents the transverse
electric field :math:`\mathbf e` by lowest-order Nédélec edge functions
and :math:`w=E_z/(j\beta)` by continuous linear nodal functions.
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
test function. The transverse magnetic trace follows from
:math:`\mathbf h=\beta\,\hat{\mathbf z}\times(\mathbf e+\nabla_t w)/(\omega\mu_c)`.
The aperture approximation has its own order, independent of the P2
default for the volume DG fields. A related mixed-element formulation and a
half-loaded waveguide benchmark appear in the
`DOLFINx waveguide demo <https://docs.fenicsproject.org/dolfinx/v0.10.0.post0/python/demos/demo_half_loaded_waveguide.html>`_.

The port matches successive electric fields by total overlap. At a repeated
root the vectors span the same eigenspace after any nonsingular basis change.
The first frequency uses transverse field moments to choose a basis in
physical aperture coordinates. At later frequencies a subspace alignment
preserves the tracked polarization. Neighbouring eigenvalues whose splitting
exceeds the numerical tolerance retain their own eigenvectors.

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

.. figure:: ../../testing/dgtd/coaxial_monopole/through.png
   :alt: Measured input reflection, transmission magnitude and phase error of the coax through-line on Cython and CUDA for standalone DGTD.

   The finite input reflection is the numerical residual for a matched
   line. Zero dB transmission and zero phase error are the analytic
   references in the middle and right panels. CPU and CUDA curves overlap.

For a radiating device, integrate the Love currents
:math:`\mathbf J_s=\mathbf n\times\mathbf H` and
:math:`\mathbf M_s=-\mathbf n\times\mathbf E` on a closed surface in a
homogeneous, lossless medium. The native NTFF clips the sampling surface
against the tetrahedra, interpolates the fields at quadrature points and
Fourier-transforms the currents. The exterior Green function gives the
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

The :ref:`standalone source <dgtd-scattered-plane-wave>` splits the total
field into the known vacuum incident field and the unknown scattered
field. For a lossless, nonmagnetic dielectric with permittivity
:math:`\epsilon`, the scattered electric-field update contains the source
:math:`(\epsilon_0/\epsilon-1)\,\partial_t\mathbf E_{\rm inc}`. This
term vanishes in vacuum. On a PEC face, the prescribed scattered
tangential electric field is :math:`-\mathbf E_{\rm inc,t}`, so the total
tangential field vanishes. For the broadband Ricker pulse,
:math:`E_0` in the RCS formula is the incident Fourier amplitude at the
frequency of interest. The NTFF output gives the distance-scaled
scattered far field, so the numerator uses
:math:`|E_\theta|^2+|E_\phi|^2` directly.

The PEC Mie series supplies the reference for a sphere of radius 16 mm in
vacuum. Keeping P2 fixed and reducing the bulk mesh cap from 8 to 6 to
4 mm reduces the band RMS angular RCS error from 2.74% to 1.44% to 0.67%.
At each frequency this metric is the relative :math:`L^2` error in linear
RCS over 61 directions in each principal plane. All seven frequencies
from 2 to 5 GHz carry equal weight. The 0.75 mm Yee control gave 10.37%
with the same observation surface, physical domain and record length.

.. figure:: ../../images_shared/dgtd_pec_mie_rcs.png
   :alt: Absolute bistatic RCS in two principal planes for a PEC sphere, comparing the analytic Mie series, three P2 tetrahedral meshes and three Yee grids.

   The forward direction is zero degrees and backscatter is 180 degrees.
   The panels use absolute RCS in dB relative to one square metre. This
   retains amplitude errors that normalization to a pattern peak would hide.

Download the :download:`absolute RCS samples <../../testing/dgtd/pec_sphere/absolute_rcs.csv>`
and :download:`mesh and timing comparison <../../testing/dgtd/pec_sphere/comparison.csv>`.
