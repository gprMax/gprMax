********************************
Theory of the Yee–DGTD interface
********************************

At the boundary of a DGTD subgrid, Ampère's law couples the shared
electric samples to the adjacent exterior Yee magnetic samples and
the DG magnetic trace. These interface samples advance on the fine
clock. The rest of the Yee grid advances on the host clock.

The :ref:`two-target example <dgtd-targets>` uses the default
``"lts-verlet"`` integrator. The shared edges take the finest step,
while interior elements can take larger steps. With ``"verlet"`` the
whole subgrid uses the same fine step. See :ref:`dgtd-subgrid-integrator`
for the controls and :doc:`DGTD_theory` for the nodal element operators.

.. contents:: On this page
   :local:
   :depth: 1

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

Local sources and loads enter the appropriate electric or magnetic
update. In 3D the absorber behind a modal port also damps tangential
jumps within that layer. Neither changes the set of Yee samples used
at the six outer faces.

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
===================================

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
mass tables for each polarization and exterior medium. In the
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

Local steps inside the subgrid
--------------------------------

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
polarization history uses its element's step. A magnetic conductivity
term must act only once per unit physical time, so a magnetically lossy
element and its face neighbors stay in the first group. The same rule
applies to impedance walls and modal port backings. Both sides of a
TF/SF sheet and all elements of each terminal gap also use :math:`h`.
Consecutive magnetic half steps with the same electric fields can
reuse the curl and the shared edge impulse when there is no magnetic
loss, impedance wall, modal port or TF/SF source. An electric terminal
still updates once per fine step, including when the magnetic curl is reused.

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

.. _dgtd-interface-matching-theory:

Matching the exterior Yee masses
--------------------------------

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
the fine clock, synchronize all six magnetic samples before measuring
the flux and divide the mass by the exterior fraction of each sample.
Neither the exterior cancellation nor the energy invariant implies
pointwise zero divergence in the DG elements.

The ``"compact"`` profile uses fixed coefficients calibrated for both
incident polarizations at full Courant in vacuum. For a cubic host, the
dimensionless step in a lossless homogeneous background is
:math:`T=c_0\Delta t/(\Delta x\sqrt{\epsilon_r\mu_r})`.
The calibration uses :math:`T=1/\sqrt{3}`. A dielectric host changes
:math:`T` even at the same global step. The current weights are restricted
to exterior Yee layers with :math:`\epsilon_r=\mu_r=1`.
At full Courant, the fit uses oblique TE and TM waves on a periodic
tetrahedral half-space with 10 and 6 Yee cells per wavelength. It
penalizes reflected power relative to geometric Whitney coupling, loss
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
----------------------------------------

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
in the face and can mix polarizations. The operator is the identity at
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
--------------------------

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
wavelength. It penalized lateral scattering separately from the integrated
power. The face-interior symbol and the two-cell cube were held fixed.

Transmission phase through a finite box
---------------------------------------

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
group. The angular response depends on its size and on polarization.

For a plane wave with transverse samples
:math:`z_i=\exp(\mathrm{i}\,\mathbf{q}\cdot\mathbf{x}_i)` and the
same normal profile on every line, the fraction of the corresponding
line-by-line mass correction retained by the group is

.. math::

    G(\mathbf{q})=\frac{\|P^T z\|^2}{W}
    =1-\sum_{d=1}^2 (1-\eta_d)s_d^2 q_d^2
       +O(\|\mathbf{q}\|^4).

The taper separates along the two coordinates. Consequently the mean
and centered slopes are mutually orthogonal in the weighted inner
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
-------------------------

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
The exchange filter is contractive in mass-normalized coordinates.
The projected tangential correction is positive semidefinite, so
adding it to the diagonal base masses preserves the inequality.

The matched prism blocks are positive definite. An ordinary cell
can reach the bound, but fixing the four electric edges of one face
to zero reduces its largest squared frequency to 10. Thus a null
vector of the assembled block must vanish on the matched prisms,
then on each neighboring ordinary cell in a finite face-connected
vacuum exterior. This argument does not supply a uniform gap as the
box grows or certify the fast DG step, material updates or PML.

Constitutive update for Störmer–Verlet
======================================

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
storage, conductivity and polarization current. The rates above therefore
apply to clipped electric edges, including those at box creases. On every
fine tick, center electric loss on the sum of the exterior curl and DG
return current. Center magnetic loss on each fine Faraday half step.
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
the normalized polarization forcing has weight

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
magnetic readout uses the spatial operators alone and leaves polarization
unchanged. These two discretisations of the same material law can have
different finite-step phase and amplitude errors.

Local material work
-------------------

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

Fitted sheet terminals
=======================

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
================================

Let :math:`P` measure the terminal voltages and :math:`r` be the
open-circuit electric rate after the midpoint material solve. Let
:math:`L` be the reciprocal current lift through that same solve.
For current :math:`I` directed into the load, the corrected rate is
:math:`r-LI`. The voltage rate is :math:`F-BI` with :math:`F=P r` and
:math:`B=P L`. This also changes the electric midpoint by
:math:`-h L I/2`. The solver applies the resulting correction to every
polarization state in the gap.

With series resistance :math:`R` and generator voltage :math:`S` at
the midpoint, the load equation becomes

.. math::

   (R+\tfrac h2 B)I=V^n+\tfrac h2 F-S .

For a matched transmission line use twice the incident voltage for
:math:`S`. Overlapping resistors are solved together. A hard source
uses :math:`R=0` and replaces the midpoint by the endpoint, giving
:math:`h B I=V^n+hF-S^{n+1}` while active.

For a rational network use the gap equations in :doc:`DGTD_theory`.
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
------------------------------------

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

Impedance walls
================

Start with a centered PEC magnetic rate :math:`r_H`. In tangential
coordinates let :math:`P_H H` give the outgoing surface current and
:math:`-L_H v` the magnetic rate due to wall voltage :math:`v`.
On a magnetic step of length :math:`\tau=h/2` the trapezoidal wall
realization is :math:`x'=F_s x+G_s\bar q` and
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
-----------------------------

The :ref:`planar impedance condition <dgtd-wall-theory>` relates
the tangential electric field to the surface current at each edge
quadrature point.

In a coupled solve, each Verlet magnetic half step evaluates the current
and wall state at its midpoint. A local linear solve includes all
impedance edges of the same triangle and its magnetic conductivity.
Local time stepping places those triangles and their immediate neighbours
on the finest tier so the history advances once per magnetic half step.

Plane waves and modal ports
============================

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

In a 3D modal backing PML, centered DG traces alone can excite growing
grid modes. On faces internal to the absorbing layer and its ideal end
and side walls, add the upwind jump penalty from :doc:`DGTD_theory`.
This penalty depends on the field being updated. Use a trial rate to
predict that field at the midpoint and re-evaluate the local flux.
The explicit midpoint damping estimate limits :math:`h c_K b_K`
to 1.8 in the feed, using the trace bound in :doc:`DGTD_theory`.

The port has one axial stretch. Let :math:`D` be its projected damping
operator from :doc:`DGTD_theory`, :math:`r` the corrected curl and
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

Discrete energy in a closed lossless cavity
============================================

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
mass-normalized curl as :math:`C_f=[C_{\rm DG}, B]`, ignoring the sign
of the magnetic rate. Then

.. math::

   h^2\|C_f\|_2^2 \le h^2\|C_{\rm DG}\|_2^2 + h^2 L_\Gamma
        \le h^2\|C_{\rm DG}\|_2^2 + \nu^2 .

The edge limit reserves at most :math:`\nu^2\le 1` of the squared
Verlet stability limit of 4 for the edge term. The volume curl still
requires its own step estimate. Ordinary field energy can oscillate
while :math:`Q` stays constant. This invariant applies to the centered
Verlet scheme. Conductivity and passive loads dissipate energy, dispersive
poles store material energy and modal backings absorb outgoing waves.

The :ref:`closed-cavity benchmark <dgtd-subgrid-ringdown>` counts each
physical volume once and independently evaluates the modified energy.
The separate PEC sphere benchmark measures angular scattering error against
Mie theory. Energy conservation alone leaves phase error, mesh geometry
error and jumps of normal magnetic flux across DG faces unconstrained.
