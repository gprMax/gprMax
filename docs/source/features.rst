.. _capabilities:

*****************
Software Features
*****************

This section highlights some of the key features of gprMax that are useful for GPR modelling as well as more general electromagnetic simulations.

Python API
==========

The :ref:`Python API <input-api>` includes the input file (hash) commands
and additional features. Choose ``Domain`` for FDTD on a Yee grid or
``DGTDDomain`` for :doc:`standalone DGTD <DGTD>` on triangles or
tetrahedra. Add ``SubGridDGTD`` to an FDTD scene to fit a mesh around
one or more local features. For a shared model,
:ref:`dgtd-migration` shows how to change the domain, preview settings and
compare the results. The Python API also supports the following workflows.

* Import a supported CST frequency-domain project with the :doc:`CST
  toolbox <inc_CST>`. Run standalone 3D DGTD and view the exported
  S-parameters, fields and radiation patterns in CST.
* Reuse geometry and materials across models, for example by importing
  a target and an antenna from separate Python modules.
* Schedule repeat measurements with :doc:`studies` or use SciPy to
  optimise the dimensions of a parametric antenna.
* Check settings with ``scene.validate()`` before building a mesh. See
  :ref:`dgtd-api-reference` for command placement and defaults.

Two-dimensional TM and TE modes
===============================

Models that are invariant in one Cartesian direction can use either a
transverse-magnetic (TM) or transverse-electric (TE) field reduction. The
invariant axis is declared with ``inf`` in ``#domain`` and the polarisation is
selected with ``#domain_mode``. The same modes are available through the
Python API. Sources, receivers, snapshots, material construction, fractal
geometry, and imported geometry objects observe the reduced component set.
See :ref:`input-hash-cmds` and :ref:`guidance` for the command syntax and field
equations.

Symmetry boundaries
===================

PEC and PMC symmetry planes can replace the PML on selected model faces. PMC
planes use an image-theory ghost-node update, while PEC planes constrain the
tangential electric field through the Yee material construction. Multiple
planes may be combined. KSIR transforms using an NTFF integration surface can
use a symmetry plane as an omitted face that is completed by image theory. See
``#symmetry_boundary`` in :ref:`input-hash-cmds` for supported solvers and
current restrictions.

Excitation options
==================

Models can be excited using the range of local sources available in gprMax:
Hertzian electric and magnetic dipoles, hard or resistive voltage sources, and
one-dimensional transmission-line feeds, coaxial magnetic-frill feeds and
rational lumped-network terminals. The dipoles provide idealised local
radiators, while voltage and transmission-line sources can feed explicit
antenna geometries. In 3D, voltage sources, transmission lines and
network terminals support a named volume feed on a
:ref:`voxelised Yee grid <fdtd-volume-terminal>` or a
:ref:`conformal DGTD mesh <dgtd-terminal-geometry>`. The 3D DGTD
solvers also support :ref:`finite-radius lines and rectangular sheet
feeds <dgtd-terminal-geometry>`.

An ``EigenmodePort`` launches or measures guided modes in 2D TM, 2D TE
and 3D models. On a Yee grid, gprMax solves the finite-difference
frequency-domain modes of the transverse cross-section. In a
:ref:`broadband run <eigenmode-first-model>`, automatic anchors choose
where to solve the modes. :doc:`Mode tracking <eigenmode_tracking>`
follows each channel across the band and adds intermediate solves
where needed. The S-parameters stay on the requested frequency grid.
Degenerate modes can be tracked together, with physical polarisation
labels for a 3D pair.

DGTD uses a finite-element aperture solve at every measurement
frequency. For the differences in mode tracking and verification,
see :ref:`dgtd-eigenmode-port`.

Set ``matched=True`` to attach a uniform guide and its absorber
automatically. For a driven antenna the auxiliary grid can keep the
launch plane outside a closed near-to-far-field surface. Passive
:doc:`surface-impedance walls <impedance_surfaces>` can end exactly at
an internal matched plane on CPU, CUDA and Apple Metal. See
:ref:`virtual-waveguide` for supported placements and
:doc:`eigenmode_port_theory` for the coupling equations.

Plane-wave excitation is available through a total-field/scattered-field
(TFSF) surface. gprMax uses the finite-difference time-domain discrete plane
wave (FDTD-DPW) formulation of Tan and Potter [TAN2010]_. Its auxiliary
one-dimensional FDTD grid reproduces the numerical propagation of the main
grid, forming a nearly perfectly matched TFSF source with very low numerical
leakage into the scattered-field region. Plane waves can be specified by
propagation angles or an integer direction vector in a homogeneous background;
an axial form is available for normally incident layered-media models.

See :doc:`sources_ports` for source selection, automatic versus explicit
ports, passive receiver loading, signal timing and output processing.
The source, eigenmode and plane-wave syntax is in :ref:`input-hash-cmds`
and :ref:`input-api`.

Reusable studies
================

Five study families reuse built geometry for point-source acquisitions,
fixed terminal drives, voltage-port S matrices, modal S matrices/array
synthesis, and incident plane-wave sweeps. Each manages its own per-case
source and output state. See :doc:`studies` for task selection, CSV/Python
examples, backend restrictions, restart and processing. Geometry/material
optimisation requires separate model builds and is described in
:doc:`inc_Optimisation`.

.. _ntff-formulations:

Near-to-far-field transformations
=================================

gprMax provides two complementary surface formulations. The Kirchhoff
surface-integral representation (KSIR) reconstructs finite-distance fields as
well as far fields in the time and frequency domains. The conventional
Love-equivalent-current formulation provides an independent far-zone result
in either domain. Time-domain NTFF is therefore available through both KSIR
and equivalent currents; only KSIR also reconstructs finite-distance fields.
A closed ``NTFFSurface`` can be reused by both formulations, so their results
can be compared without changing the FDTD model or integration surface.

The available formulations are summarised below.

.. list-table:: NTFF formulations
   :header-rows: 1
   :widths: 22 22 16 18 22

   * - Formulation
     - Result
     - Domain
     - Finite distance
     - Implementation notes
   * - KSIR
     - Electric and magnetic fields
     - Time or frequency
     - Yes
     - Symmetry completion is supported
   * - Love currents
     - Far-zone fields
     - Frequency
     - No
     - Any user-selected nonempty subset of the six faces
   * - Love currents
     - Far-zone fields
     - Time
     - No
     - CPU/CUDA/OpenCL/Metal; six physical faces are required
   * - Planar-layered Love currents [CAP2012]_
     - Far-zone fields
     - Frequency
     - No
     - TE/TM propagation through lossy or dispersive planar stacks
   * - Planar-layered direct Love currents [CAP2007]_
     - Far-zone fields
     - Time
     - No
     - Lossless nondispersive stacks; CPU/MPI/CUDA/OpenCL/Metal

Definitions and conventions
---------------------------

For KSIR and transient equivalent-current transforms, the integration surface
:math:`S` must enclose all radiating sources, or the complete TFSF box and
scatterer for a scattering calculation. A frequency-domain Huygens surface
may instead omit one to five physical faces. This permits, for example, a
feed-through surface with both waveguide ends open or a surface that terminates
on a PEC backplane. An impressed source outside the Huygens volume must enter
through one of the omitted faces; a uniform feed should continue directly into
the corresponding PML, which absorbs backward guide waves.

For KSIR and the homogeneous equivalent-current formulations, every sampled
face lies in a homogeneous, linear, lossless and non-dispersive background
with

.. math::

    c_b=\frac{1}{\sqrt{\mu_b\epsilon_b}},\qquad
    \eta_b=\sqrt{\frac{\mu_b}{\epsilon_b}},\qquad
    k=\frac{\omega}{c_b}.

The planar-layered transforms are exceptions to the homogeneous background
restriction: their surfaces may cross the declared interfaces. The direct
time-domain transform additionally requires lossless, nondispersive layers.
Ramahi/KSIR requires a closed six-face surface, independently of source type.
An auxiliary guide lets an eigenmode-fed antenna retain a matched guide port
while placing all six surface faces in the homogeneous main-domain exterior.

The unit normal :math:`\hat{\mathbf n}` points out of the enclosed volume,
:math:`\mathbf r'` denotes a source point on :math:`S`, and
:math:`\mathbf r_0` is the phase origin (the surface centre for hash-command
inputs). Spherical angles use :math:`\theta` from ``+z`` and :math:`\phi`
from ``+x`` towards ``+y``.

Frequency-domain results use the electrical-engineering convention

.. math::

    \mathbf E(t)=\Re\{\widetilde{\mathbf E}(\omega)e^{+j\omega t}\},
    \qquad
    \widetilde{\mathbf E}(\omega)=
    \int \mathbf E(t)e^{-j\omega t}\,\mathrm dt,

so an outward wave contains :math:`e^{-jkr}`. Far-zone datasets store the
range-normalised quantities

.. math::

    \mathbf F_E(\hat{\mathbf r},\omega)
    =\lim_{r\rightarrow\infty}r e^{+jkr}
      \widetilde{\mathbf E}(\mathbf r,\omega),\qquad
    \mathbf F_H=\frac{1}{\eta_b}\hat{\mathbf r}\times\mathbf F_E.

They therefore have no observation-radius parameter. KSIR finite-distance
receivers instead retain the physical ``1/R`` and ``1/R**2`` dependence.

KSIR
----

The Kirchhoff surface-integral representation (KSIR) in gprMax is based on the
formulation introduced by Ramahi [RAM1997]_. For any Cartesian electric- or
magnetic-field component :math:`\psi`, the time-domain field outside a closed
surface :math:`S` is

.. math::

    \psi(\mathbf r,t) = \frac{1}{4\pi}\oint_S
    \left[
    -\frac{1}{R}\frac{\partial\psi(\mathbf r',t_R)}{\partial n'}
    + \frac{\hat{\mathbf n}'\mathbin{\cdot}\hat{\mathbf R}}{R^2}
      \psi(\mathbf r',t_R)
    + \frac{\hat{\mathbf n}'\mathbin{\cdot}\hat{\mathbf R}}{c_b R}
      \frac{\partial\psi(\mathbf r',t_R)}{\partial t}
    \right] \mathrm{d}S',

where :math:`\mathbf R=\mathbf r-\mathbf r'`, :math:`R=|\mathbf R|`,
:math:`\hat{\mathbf R}=\mathbf R/R`, :math:`\hat{\mathbf n}'` is the outward
surface normal, :math:`t_R=t-R/c_b` is the retarded time, and :math:`c_b` is
the wave speed in the homogeneous background medium. Each requested field
component is reconstructed independently from that component and its
outward-normal derivative; KSIR does not require equivalent electric and
magnetic surface currents.

gprMax extends the original time-domain presentation by directly accumulating
frequency-domain surface phasors. With the electrical-engineering convention
:math:`\psi(t)=\Re\{\widetilde{\psi}(\omega)e^{+j\omega t}\}` and forward
transform kernel :math:`e^{-j\omega t}`, the exact finite-distance form used
by gprMax is

.. math::

    \widetilde{\psi}(\mathbf r,\omega) = \frac{1}{4\pi}\oint_S
    e^{-j k R}
    \left[
    -\frac{1}{R}\frac{\partial\widetilde{\psi}(\mathbf r',\omega)}
      {\partial n'}
    + (\hat{\mathbf n}'\mathbin{\cdot}\hat{\mathbf R})
      \left(\frac{1}{R^2}+\frac{j k}{R}\right)
      \widetilde{\psi}(\mathbf r',\omega)
    \right] \mathrm{d}S',

where :math:`k=\omega/c_b`. Its far-zone limit supplies the range-normalised
radiation and scattering fields.

The implementation also uses a Yee-aware interpolation approach. The common
logical box defines six closed faces, but each Cartesian component is sampled
on its own correctly offset Yee surface; the six components are not first
forced onto one Huygens surface. For each component and face, two samples of
that *same* component straddle the mathematical component surface and are
centred and differenced as

.. math::

    \psi_S = \frac{\psi_{\mathrm{out}}+\psi_{\mathrm{in}}}{2},
    \qquad
    \frac{\partial\psi_S}{\partial n'} =
    \frac{\psi_{\mathrm{out}}-\psi_{\mathrm{in}}}{\Delta n}.

This retains a centred normal derivative without introducing cross-component
spatial interpolation. Electric samples remain at integer Yee time levels
and magnetic samples at half-integer levels; the frequency transform includes
those actual sample times. Time-domain fractional propagation delays are
deposited between their two neighbouring output samples.

A reusable integration surface can feed multiple Cartesian or spherical
observation points and frequency transforms. CPU collection is implemented
with Cython/OpenMP; CUDA, OpenCL, and Metal keep collection state and
time-domain storage on the device during the FDTD iterations. See the KSIR
command reference in :ref:`input-hash-cmds` and the HDF5 schema in
:ref:`output`.

Equivalent electric and magnetic currents
-----------------------------------------

Unlike KSIR, the equivalent-current formulation first collocates the
tangential Yee fields at common cell-face centres. Arithmetic interpolation
is used only in the directions required by the Yee staggering. The outward
Love currents are then

.. math::

    \mathbf J_s=\hat{\mathbf n}\times\mathbf H,
    \qquad
    \mathbf M_s=-\hat{\mathbf n}\times\mathbf E.

Equivalent-current outputs are far-zone quantities and therefore have no
radius parameter. KSIR remains the appropriate choice when finite-distance or
near-field reconstruction is required. The frequency-domain, homogeneous
transient, and planar-layered transient equivalent-current collectors support
CPU, CUDA, OpenCL, and Metal; MPI is available with the CPU solver. Angular
frequency-domain evaluation remains Cython/OpenMP post-processing, while
accelerator transient collectors retain their sampled currents and accumulated
far-field traces on the device until finalisation.

Frequency-domain far field
^^^^^^^^^^^^^^^^^^^^^^^^^^

The frequency-domain transform follows the conventional FDTD construction of
Luebbers *et al.* [LUE1991]_. It can integrate a closed six-face surface or any
user-selected nonempty subset of its faces. A feed crossing an omitted face
continues into the PML. Define

.. math::

    \mathbf N(\hat{\mathbf r},\omega)=
    \oint_S\mathbf J_s(\mathbf r',\omega)
    e^{+jk\hat{\mathbf r}\cdot(\mathbf r'-\mathbf r_0)}\,\mathrm dS',
    \qquad
    \mathbf L(\hat{\mathbf r},\omega)=
    \oint_S\mathbf M_s(\mathbf r',\omega)
    e^{+jk\hat{\mathbf r}\cdot(\mathbf r'-\mathbf r_0)}\,\mathrm dS'.

For the engineering convention stated above, the stored electric far field is

.. math::

    \mathbf F_E=-\frac{jk}{4\pi}
    \left[
    \eta_b\left(\mathbf N-
    \hat{\mathbf r}(\hat{\mathbf r}\cdot\mathbf N)\right)
    -\hat{\mathbf r}\times\mathbf L
    \right].

This supplies radiation patterns, antenna quantities, and RCS independently
of the scalar KSIR construction. Direct frequency accumulation avoids storing
the complete surface-field history.

.. _ntff-equivalent-current-time:

Time-domain far field
^^^^^^^^^^^^^^^^^^^^^

The equivalent-current formulation also computes transient far fields
directly, without a frequency transform, using the time-domain surface
integral of Luebbers *et al.* [LUE1991]_. For a homogeneous background, let
:math:`\tau=t-r/c_b` be reduced time and let a dot denote a time derivative.
The range-normalised electric field is

.. math::

    \mathbf F_E(\hat{\mathbf r},\tau)
    =-\frac{1}{4\pi c_b}\oint_S
    \left[
    \eta_b\dot{\mathbf J}_{s,t}
    -\hat{\mathbf r}\times\dot{\mathbf M}_s
    \right]
    \left(\tau+\frac{\hat{\mathbf r}\cdot
    (\mathbf r'-\mathbf r_0)}{c_b}\right)\,\mathrm dS',

where :math:`\mathbf J_{s,t}` is the component of :math:`\mathbf J_s`
transverse to the observation direction. The magnetic far field follows
from :math:`\mathbf F_H=(\hat{\mathbf r}\times\mathbf F_E)/\eta_b`.

gprMax applies the small modification described by Giannopoulos *et al.*
[GIAFF1997]_ to this homogeneous time-domain calculation: the electric and
magnetic current derivatives retain their natural Yee time staggering,
avoiding an additional interpolation onto a common time level. Fractional
propagation delays still use linear interpolation. This is a refinement of
the equivalent-current method, not a separate NTFF formulation or a
modification of the planar-layered method of Çapoğlu described below.

Use ``NTFFTimeFarField`` or ``NTFFTimeFarFieldArray`` (hash commands
``#ntff_time_far_field`` and ``#ntff_time_far_field_array``) with a closed
six-face surface. Only the interval supported by every integration patch is
returned, excluding the range-dependent zero prefix and incomplete
retarded-time tail.

Planar-layered frequency-domain far field
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The planar-layered extension follows the transmission-line dyadic Green
function of Çapoğlu *et al.* [CAP2012]_. It retains the same sampled Love
currents and direct surface DFT, but replaces the homogeneous propagation
factor by TE and TM responses of a stack normal to ``x``, ``y``, or ``z``.
Materials are ordered from the positive-axis exterior towards the
negative-axis exterior.

For observation angle :math:`\theta` relative to the positive stack normal,
normalise layer :math:`n` to the observation half-space, and define

.. math::

    q_n=\sqrt{\epsilon_n\mu_n-\sin^2\theta},\qquad
    \beta_n=k_o q_n,

.. math::

    \eta_n^{\mathrm{TM}}=\frac{q_n}{\epsilon_n},\qquad
    \eta_n^{\mathrm{TE}}=\frac{\mu_n}{q_n}.

The square-root branch has non-positive imaginary part for the
``exp(+j*omega*t)`` convention. Input impedances and travelling-wave
amplitudes are propagated through the finite layers. For example, for an
observation direction in the positive-axis exterior, the upward impedance
recursion is

.. math::

    Z_{n-1}=\eta_n
    \frac{Z_n-j\eta_n\tan(\beta_n d_n)}
         {\eta_n-jZ_n\tan(\beta_n d_n)},

with the appropriate TE or TM line impedance. The resulting voltage- and
current-source responses weight each Cartesian component of
:math:`\mathbf J_s` and :math:`\mathbf M_s` at its physical depth before the
surface integral. In a homogeneous medium these dyadics reduce to the
identity and the implementation reproduces the conventional transform above
for both observation half-spaces.

One end of the declared stack may instead terminate at a PEC plane. For a
short-circuited terminal layer of thickness :math:`d`, the recursion starts
from

.. math::

    Z_{\mathrm{in}}=-j\eta\tan(\beta d)

when the open observation region is on the positive-axis side (the mirrored
recursion applies on the other side). No field may be requested through the
PEC. Radiation power is then integrated only over the open hemisphere, while
directivity retains its conventional :math:`4\pi U/P_{\mathrm{rad}}`
definition. The two-exterior regional outputs do not apply to a terminated
stack.

Finite internal layers may be conductive or electrically dispersive. The two
semi-infinite observation media must be lossless so that a conventional far
field and real wave impedance exist. Exact grazing directions are singular
in this representation and are rejected; internal full-sphere quadrature
therefore uses an even Gauss--Legendre order which does not sample the
equator. Range normalisation uses the wavenumber of the observation
half-space, and radiation intensity uses its direction-dependent impedance.
Ordinary far fields, directivity, gain, and efficiency may use different
exterior impedances. Coherent array-codebook synthesis currently requires the
two exterior impedances to be equal and frequency independent because its
retained linear basis has one scalar reference impedance.

When requested, the same streamed full-sphere integration also separates the
radiated power and pattern maximum in the positive- and negative-stack-axis
exteriors. With an antenna-port association it reports the fraction of
accepted and incident power coupled into each exterior. These are regional
power balances with conventional full-sphere directivity and gain
normalisation; they are not hemisphere-normalised directivities. No second
field collection or retained full-sphere field array is required.

A genuinely lossy semi-infinite observation region has no conventional real
wave impedance and no ordinary :math:`1/r` radiative far field. It therefore
cannot be assigned standard gain or directivity by this transform. Such a
problem should instead use a finite lossy layer above a lossless exterior, or
report finite-depth fields, interface-crossing power, or absorbed-power and
radiometric quantities without labelling them as far-field antenna gain.

Planar-layered direct time-domain far field
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a positive, lossless, nondispersive planar stack, the transmission-line
Green functions also have a direct time-domain representation [CAP2007]_.
For observation angle :math:`\theta` relative to the stack normal, each layer
has real axial slowness and real TE/TM line impedance

.. math::

    s_n=\frac{\sqrt{\epsilon_n\mu_n-\sin^2\theta}}{c_o},
    \qquad
    \eta_n^{\mathrm{TM}}=
    \frac{\sqrt{\epsilon_n\mu_n-\sin^2\theta}}{\epsilon_n},
    \qquad
    \eta_n^{\mathrm{TE}}=
    \frac{\mu_n}{\sqrt{\epsilon_n\mu_n-\sin^2\theta}}.

The interface reflection and voltage-transmission coefficients are

.. math::

    \Gamma_{n,n+1}=\frac{\eta_{n+1}-\eta_n}{\eta_{n+1}+\eta_n},
    \qquad
    T_{n,n+1}=\frac{2\eta_{n+1}}{\eta_{n+1}+\eta_n},

evaluated independently for TE and TM polarisation. Because these
coefficients are frequency independent and propagation is a pure delay, each
of the four scalar voltage/current-source Green responses is a sparse train

.. math::

    v(t)=\sum_p A_p\,\delta(t-\tau_p).

The path amplitude :math:`A_p` is the product of its interface coefficients,
and :math:`\tau_p` is the sum of its layer traversal times. gprMax enumerates
these multiple-reflection paths down to a user-controlled relative amplitude
tolerance, coalesces coincident path events and impulses, then convolves them
directly with the time derivatives of the six-face Love currents. The electric
and magnetic current derivatives retain their natural Yee half-step
placement; generally fractional propagation delays are linearly deposited
between output samples.

At a terminal PEC the travelling voltage wave reflects with coefficient
minus one. For example, a dielectric slab of thickness :math:`h` produces
the grounded echo series [CAP2007]_

.. math::

    V^p(t)=\sum_{n=0}^{\infty}
    \Upsilon^p_{10}(-\Gamma^p_{10})^n
    \delta\!\left(t-\frac{2nh}{v_1}\right).

The series is truncated by the same relative impulse tolerance as an open
multilayer. A transform face that coincides exactly with the PEC plane may be
omitted: the grounded Green function enforces the required image
cancellation. Other omitted faces remain invalid for a direct time-domain
transform.

This direct construction avoids a bank of per-frequency surface DFTs and
returns a broadband transient in one run. It is intentionally not applied to
lossy or dispersive layers, where the Green responses are no longer delayed
impulse trains, or to a direction which is evanescent in any layer. Those
cases remain available through the planar-layered frequency transform. Exact
grazing is singular. CPU and MPI execution use a Cython/OpenMP accumulation
kernel; CUDA, OpenCL, and Metal use device-resident collection and deposition.

Subgridding
===========

Including finely detailed objects or regions of high dielectric strength in FDTD modelling can dramatically increase the computational burden of the method. This is because the conditionally stable nature of the algorithm requires a minimum time step for a given spatial discretisation. Thus, when the spatial discretisation is lowered, either to reduce numerical dispersion or include small-sized features, the time step must be reduced. Also, the number of spatial cells is increased. One approach to reducing the overall computational cost is to introduce local finely discretised regions into a coarser finite-difference grid. This approach is known as subgridding. The computing time is reduced since there are fewer cells to solve. Also, there are fewer iterations since the coarse time step is maintained in the coarse region. Early gprMax subgridding research used an ADI-FDTD formulation developed by Diamanti and Giannopoulos [DIA2009]_. The current code uses a Huygens subgridding (HSG) algorithm with an artificial-loss mechanism called switched Huygens subgridding (SHSG), developed by Hartley *et al.* [HAR2021]_.

Refining HSG regions (``ratio`` greater than one) use double precision
on CPU and CUDA. Apple Metal supports native single precision and a
hybrid double-precision mode with OpenMP interface updates. The default
interpolation is linear with a stabilising filter. The Python API also
exposes experimental spline degrees 2–5 on all three backends.
HSG does not support OpenCL or distributed MPI execution.

Setting ``ratio=1`` creates an equal-resolution embedded region: the HSG
ownership and coupling machinery is retained, but field transfer is direct
and no subgrid-boundary PML, filter, spatial interpolation, or temporal
interpolation/subcycling is used. This mode inherits the main grid's
precision. Explicit internal PML slabs remain active.
Examples are in :ref:`Advanced features <examples-subgrid>`; configuration
details and restrictions are in :doc:`input_api`.

A main Yee grid can also host one or more :doc:`DGTD subgrids <DGTD_subgrid>`.
Gmsh fits triangles in 2D or tetrahedra in 3D to the material interfaces.
Each subgrid takes local steps and exchanges fields with the Yee grid at
its boundary. The surrounding grid keeps its coarser time step.
The :ref:`two-target example <dgtd-targets-comparison>` compares echo
error and CPU time against standalone DGTD and FDTD. Native DGTD fields
use double precision on Cython/OpenMP and NVIDIA CUDA, independently of
the Yee precision flags. :ref:`Apple Metal <dgtd-subgrid-metal>` defaults
to single precision.
On all three backends, standalone DGTD supports P1–P6 and a DGTD subgrid
supports P1–P4. Standalone models also support :ref:`mixed field precision
<dgtd-mixed-precision>`, using hybrid Metal/OpenMP on Apple Silicon.
See :doc:`DGTD_subgrid` for setup and :ref:`dgtd-subgrid-theory` for the
surface updates.

Dispersive materials
====================

gprMax has always included the ability to represent dispersive materials using a single-pole Debye model. Many materials can be adequately represented using this approach for the typical frequency ranges associated with GPR. However, multi-pole Debye, Drude and Lorentz functions are often used to simulate the electric susceptibility of materials such as: water [PIE2009]_, human tissue [IRE2013]_, cold plasma [LI2013]_, gold [VIA2005]_, and soils [BER1998]_, [GIAK2012]_, [TEI1998]_. Electric susceptibility relates the polarisation density to the electric field, and includes both the real and imaginary parts of the complex electric permittivity variation. In the new version of gprMax a recursive convolution based method is used to express dispersive properties as apparent current density sources [GIA2014]_. A major advantage of this implementation is that it creates an inclusive susceptibility function that holds, as special cases, Debye, Drude and Lorentz materials. For further details see the :ref:`material commands section <materials>`.

Realistic soils, heterogeneous objects and rough surfaces
=========================================================

The inclusion of improved models of soils is important for many GPR simulations. gprMax can now be used to create soils with more realistic dielectric and geometrical properties. A semi-empirical model, initially suggested by [DOB1985]_, is used to describe the dielectric properties of the soil. The model relates relative permittivity of the soil to bulk density, sand particle density, sand fraction, clay fraction and water volumetric fraction. Using this approach, a more realistic soil with a stochastic distribution of the aforementioned parameters can be modelled. The real and imaginary parts of this semi-empirical model can be approximated using a multi-pole Debye function plus a conductive term. This can now be achieved in gprMax using the new dispersive material functionality. For further details see the :ref:`material commands section <materials>`.

Fractals are scale invariant functions which can express the topography of the earth for a wide range of scales with sufficient detail [TUR1987]_. For this reason fractals have been chosen to represent the topography of soils. Fractals can be generated by the convolution of Gaussian noise with an inverse Fourier transform of :math:`\frac{1}{kb}`, where :math:`k` is the wavenumber and :math:`b` is a constant related to the fractal dimension [TUR1997]_. gprMax can now generate heterogeneous volumes (boxes) with realistic soil properties that can have rough surfaces applied. For further details see the :ref:`fractal object building commands section <fractals>`.

Fractal correlated noise [TUR1997]_ is used to describe the stochastic distribution of the properties of soils. This approach has been chosen because it has been shown that soil-related environmental properties frequently obey fractal laws [BUR1981]_, [HILL1998]_. For further details see the :ref:`material commands section <materials>` and the :ref:`fractal object building commands section <fractals>`.

.. _antennas:

Library of antenna models
=========================

gprMax includes Python modules with pre-defined models of antennas that behave
similarly to commercial antennas [STA2017]_. The library contains models
similar to 1.5 GHz, 2 GHz palm, and 400 MHz antennas from Geophysical Survey
Systems, Inc. (GSSI), and a 1.2 GHz antenna from MALA Geoscience. The Python
API allows these complex structures to be positioned and reused without
building them primitive by primitive. See the :doc:`GPR Antenna Models toolbox
<inc_GPRAntennaModels>` for the available models, attribution, supported
resolutions, and usage examples.

Anisotropic materials
=====================

It is possible to specify objects that have diagonal anisotropy which allows materials such as wood and fibre-reinforced composites, often imaged with GPR, to be more accurately modelled. Standard isotropic objects specify one material identifier that defines the same properties in x, y, and z directions. However, every volumetric object building command can also be specified with three material identifiers, which allows properties for the x, y, and z directions to be separately defined.

Helical wire geometry
=====================

A dedicated helical-wire primitive builds a circular-cross-section wire wound
around an arbitrary axis from a base point, coil radius, pitch, number of
turns, wire radius, and handedness. It supports fractional turns, a
zero-pitch closed ring, dielectric smoothing, geometry tags, directional
materials, and distributed MPI execution. See :doc:`helix`.

Dielectric smoothing
====================

At the boundaries between different materials in a model there is the question of what electric and magnetic material properties to use?

* Should the last object to be defined at that location dictate the electric and magnetic properties?
* Should an average set of electric and magnetic properties of the materials of the objects that share that location be used?

This latter option is often referred to as dielectric smoothing and has been shown to result in more accurate simulations [LUE1994]_ [BOU1996]_ [WHI2009]_. To address this question gprMax includes an option to turn dielectric smoothing on or off for volumetric object building commands. The default behaviour (if no option is specified) is for dielectric smoothing to be on. The option can be specified with a single character ``y`` (on) or ``n`` (off) given after the material identifier in each object command. When dielectric smoothing is on, gprMax uses an arithmetic mean for the four cells surrounding each electric-field edge and, by default, a harmonic mean for the two cells normal to each magnetic-field edge. The harmonic magnetic average follows continuity of the normal magnetic flux density. The earlier arithmetic magnetic behaviour remains available for reproducing results from older versions; see ``#magnetic_averaging`` in :ref:`input-hash-cmds`.

Debye, Lorentz, and Drude media can also participate in the arithmetic
electric-edge average. The Debye formulation follows [HAR2020]_, while the
general extension uses the inclusive susceptibility representation of
[GIA2014]_. High-frequency permittivity, conductivity, and inclusive pole
residues are weighted by the surrounding-cell fractions; every distinct pole
location is retained. Dispersive averaging is disabled by default because the
exact compound can increase the model-wide pole count and memory allocation.
Enable it with ``#dispersive_averaging: y`` when improved interface accuracy
justifies that cost; see :ref:`input-hash-cmds`.

Perfectly Matched Layer (PML) absorbing boundary conditions
===========================================================

With increased research into quantitative information from GPR, it has become
necessary for models to have more efficient and better-performing Perfectly
Matched Layer (PML) absorbing boundary conditions. Since 2005 gprMax has
featured PML absorbing boundary conditions based on the uniaxial PML (UPML)
[GED1998]_ formulation. A PML based on a recursive integration approach to the
complex frequency shifted (CFS) PML has been adopted since the major
redevelopment of gprMax (v3), and it is used exclusively.

Both Higher-Order Recursive Integration PML (HORIPML) [GIA2012]_ and Multipole
Recursive Integration PML (MRIPML) [GIA2018]_ formulations are available. The
higher-order formulation combines CFS stretching functions as a product,
whereas the multipole formulation combines constituent CFS poles as a sum and
can provide advanced broadband and late-time boundary absorption. First- and
second-order configurations are currently supported.

The formulation, thickness on each model boundary, and the parameters of every
CFS term are fully customisable. Advanced users can set the minimum and maximum
values, polynomial grading profile, and grading direction independently for
:math:`\alpha`, :math:`\kappa`, and :math:`\sigma`. This allows the PML to be
optimised for a particular application. RIPML corrections are applied after
the standard FDTD field updates and are agnostic to the underlying medium, so
the same formulation can be used with dispersive and anisotropic materials.
See the PML command reference in :ref:`input-hash-cmds`.

Open source, robust, file formats
=================================

Alongside improvements to the input file there is a new output file format – `HDF5 <http://www.hdfgroup.org/HDF5/>`_ – to manage the larger and more complex data sets that are being generated. HDF5 is a robust, portable and extensible format with a number of free readers available. For further details see the :ref:`Simulation Output <output>` section.

In addition, the `Visualization Toolkit (VTK) <http://www.vtk.org>`_ is being used for improved handling and viewing of the detailed 3D FDTD geometry meshes. The VTK is an open-source system for 3D computer graphics, image processing and visualisation. It also has a number of free readers available including `Paraview <http://www.paraview.org>`_. For further details see the :ref:`geometry view command <geometryview>`.

.. note::

    As of June 2025, gprMax uses version 2.2 of the `VTKHDF file format
    <https://docs.vtk.org/en/latest/design_documents/VTKFileFormats.html#vtkhdf-file-format>`_
    rather than the previous `XML file format
    <https://docs.vtk.org/en/latest/design_documents/VTKFileFormats.html#xml-file-formats>`_
    in order to better support parallel I/O. ParaView 5.12 or newer is
    required; 5.12 was the first ParaView release to register the standard
    ``.vtkhdf`` extension, and the corresponding VTK 9.3 reader can read the
    files produced by gprMax. The gprMax macro and its source/receiver geometry
    representations have been tested directly with ParaView 6.0.1. ParaView
    5.11 and older cannot reliably read these files.
