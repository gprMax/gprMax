.. _eigenmode-theory:

**********************
Eigenmode port theory
**********************

On a Yee grid, the source and monitor use the same transverse electric
and magnetic fields. A finite-difference frequency-domain (FDFD) solve on the sampled
cross-section gives those fields at each anchor. Their relative phase
and magnitude determine both the launched waveform and the separation
of incident and outgoing waves.

Choose the scalar or vector eigenproblem for your model. For the signs
of phase and attenuation, see :ref:`eigenmode-conventions`. For the
power normalization and scattering data in a run, compare
:ref:`eigenmode-power` with :ref:`eigenmode-results`. The
:doc:`eigenmode_port` guide includes complete Python models. For a
:ref:`DGTD port <dgtd-eigenmode-port>`, see the finite-element aperture
equations in :doc:`DGTD_theory`.

.. contents:: On this page
   :local:
   :depth: 1

Waveguide cross-section and frequency conventions
=================================================

The dimension of the cross-section determines the eigenproblem.

.. list-table::
   :class: api-parameters
   :header-rows: 1

   * - Time-domain model
     - Modal cross-section
     - Solver
   * - 2D TM or TE
     - :ref:`One physical transverse coordinate <eigenmode-scalar-operator>`
     - ``FDFD_1D_mode_solver``
   * - 3D
     - :ref:`Two physical transverse coordinates <eigenmode-vector-operator>`
     - ``FDFD_2D_mode_solver``

Both solvers operate directly on component-sampled Yee grids, accept complex
permittivity and permeability, enforce PEC and PMC constraints at the
corresponding component locations, select the passive effective-index branch,
and return either real-power-normalised or E/H-balanced modal fields. Only the
propagating, real-power-normalised subset can be used by ``EigenmodeSource``.

.. _eigenmode-frequency-symbols:

Frequency and wavenumber convention
-----------------------------------

Both FDFD solvers distinguish the physical solve frequency from the symbols
of the FDTD differences. For a solve at frequency :math:`f` in hertz, let
:math:`c` be the vacuum speed of light. The physical angular frequency
:math:`\omega` and vacuum wavenumber :math:`k_0` are

.. math::

   \omega = 2\pi f, \qquad k_0 = \frac{\omega}{c}.

These physical quantities are exposed as ``solver.omega`` and ``solver.k0``.

Given the owning grid's time step :math:`\Delta t`, the eigenproblem and
field reconstruction use the leapfrog temporal symbol

.. math::

   \Omega = \frac{2}{\Delta t}\sin\left(\frac{\omega\Delta t}{2}\right),
   \qquad k_{0,\mathrm{operator}} = \frac{\Omega}{c}.

These are exposed as ``solver.operator_omega`` and ``solver.operator_k0``.
The transverse operators retain their component-sampled Yee differences. The eigenvalue
determines the longitudinal difference symbol :math:`K_w`, rather than the
phase propagation constant :math:`\beta` directly:

.. math::

   \lambda&=-n_{\mathrm{operator}}^2,
   \qquad n_{\mathrm{operator}}=\frac{K_w}{k_{0,\mathrm{operator}}},\\
   \beta&=\frac{2}{\Delta w}\sin^{-1}\left(\frac{K_w\Delta w}{2}\right),
   \qquad n_{\mathrm{eff}}=\frac{\beta}{k_0}.

Here :math:`\Delta w` is the normal cell spacing. The inverse-sine branch is
chosen for passive forward propagation, including decay for evanescent
modes. ``solver.beta`` stores the phase propagation constant. Field
reconstruction uses ``operator_neff``; the public ``complex_neff`` and
``modal_real_neff`` describe its effective index. This distinction keeps the
E/H amplitude relationship consistent with the discrete curls while supplying
the correct phase to source and monitor staggering.

Lossless modes at or beyond the longitudinal spatial band edge
:math:`|K_w\Delta w/2|\geq1` are retained for inspection but have
``power_valid=False`` and cannot be used for source injection.

Eigenmode sources pass the owning grid's time step and normal spacing
automatically, including a subgrid's own values. Direct low-level callers
enable the same convention with ``fdtd_dt`` and ``propagation_spacing``.
Omitting ``fdtd_dt`` uses :math:`\Omega=\omega` and makes ``operator_k0`` equal
to ``k0``; omitting ``propagation_spacing`` uses :math:`\beta=K_w`. Omitting both preserves the
continuum time and longitudinal conventions of earlier low-level calls.
Waveforms, Fourier transforms, and half-time-step phase factors always use
the physical frequency :math:`\omega`.

The source material extraction also includes the midpoint factor in static
electric and magnetic conductivity, including static electric conductivity
in dispersive media. Bulk material poles and their associated Drude or
inclusive conductivity terms are still evaluated from their analytic
physical-frequency response, rather than the exact FDTD ADE transfer.
Dispersive materials therefore retain a time-discretization mismatch in
their pole response that should be checked by convergence.

.. _eigenmode-scalar-operator:

Scalar eigenproblem for a 2D model
==================================

``fdfd_1d_mode_solver.py`` supplies the scalar, Yee-staggered mode solve used
by eigenmode sources in gprMax 2D TM and TE domains.

.. _eigenmode-1d-coordinates:

1D coordinates and Yee grid shapes
----------------------------------

The local basis is ``(t, a, w)``:

``t``
    The one physical transverse coordinate.

``a``
    The invariant 2D axis.

``w``
    The in-plane propagation direction and source normal.

For ``N`` cells along ``t``, the native staggered shapes are:

.. list-table::
   :class: api-parameters
   :header-rows: 1

   * - Material array
     - Field component
     - Shape
   * - ``eps_r_t``
     - ``E_t``
     - ``(N,)``
   * - ``eps_r_a``
     - ``E_a``
     - ``(N + 1,)``
   * - ``eps_r_w``
     - ``E_w``
     - ``(N + 1,)``
   * - ``mu_r_t``
     - ``H_t``
     - ``(N + 1,)``
   * - ``mu_r_a``
     - ``H_a``
     - ``(N,)``
   * - ``mu_r_w``
     - ``H_w``
     - ``(N,)``

The TM reduction solves the node-sampled scalar field ``E_a`` and reconstructs
``H_t`` and ``H_w``. The TE reduction solves the cell-sampled scalar field
``H_a`` and reconstructs ``E_t`` and ``E_w``. No derivative is taken through
gprMax's artificial one-cell TM or two-cell TE invariant-axis thickness.

1D solver inputs
----------------

The constructor signature is:

.. code-block:: text

   FDFD_1D_mode_solver(
       frequency,
       dt,
       mode_index,
       polarization,
       eps_r_t,
       eps_r_a,
       eps_r_w,
       mu_r_t,
       mu_r_a,
       mu_r_w,
       pec_t_mask=None,
       pec_a_mask=None,
       pec_w_mask=None,
       pmc_t_mask=None,
       pmc_a_mask=None,
       pmc_w_mask=None,
       guess=None,
       *,
       artificial_pec_masks=None,
       fdtd_dt=None,
       propagation_spacing=None,
       surface_boundary=None,
       mode_solver="cpu",
   )

``frequency``
    Modal solve frequency in Hz.

``dt``
    Yee-cell spacing along the physical transverse coordinate ``t``, in
    metres. Despite its name, this is a spatial step rather than a time step.

``mode_index``
    Zero-based requested mode. The solver computes ``mode_index + 1`` modes
    and exposes the selected one through ``modal_Et``, ``modal_Ea``,
    ``modal_Ew``, ``modal_Ht``, ``modal_Ha``, ``modal_Hw`` and
    ``modal_real_neff``.

``polarization``
    ``TM`` selects the ``E_a`` scalar problem. ``TE`` selects the ``H_a``
    scalar problem.

``eps_r_*`` and ``mu_r_*``
    Complex relative material arrays sampled at the component locations in
    :ref:`eigenmode-1d-coordinates`.

``pec_*_mask`` and ``pmc_*_mask``
    Optional boolean masks at the matching electric or magnetic component
    locations. Non-finite values in the corresponding material arrays are
    also interpreted as constraints.

``guess``
    Optional spectral shift. If omitted, the solver derives a shift from the
    largest finite bulk material magnitude, before SIBC adds surface
    admittance to the electric coefficients. SIBC remains in the eigenproblem.

``mode_solver``
    Use the CPU by default. The :ref:`CUDA and Metal solvers <eigenmode-port-cuda>`
    use the same scalar operator and shift. For a constant mode exactly
    at the bulk shift, all paths move the shift away from the pole
    before inverse iteration.

``artificial_pec_masks``
    Three masks for the native electric components in local ``(t, a, w)``
    order. The port supplies the window constraints separately from material
    PEC so the confinement check can identify physical walls.

``surface_boundary``
    Optional compiled SIBC rows for the active layer of a reduced TE/TM
    guide. These supply the clipped circulation and discrete surface admittance.

``fdtd_dt``
    Optional keyword-only FDTD time step in seconds. A positive finite value
    enables the leapfrog frequency symbol and requires ``frequency`` below
    temporal Nyquist. This is distinct from the transverse spatial ``dt``.

``propagation_spacing``
    Optional keyword-only positive finite cell spacing along ``w``, in
    metres. Enables conversion from the longitudinal difference symbol to
    the phase propagation constant. See :ref:`eigenmode-frequency-symbols`.

1D eigenproblem and constraints
-------------------------------

The solver constructs a node-to-cell difference operator ``D_nc`` and its
negative adjoint. Both use the spatial step ``dt`` in metres and the
:ref:`discrete wavenumber <eigenmode-frequency-symbols>` for normalization.

.. code-block:: text

   D_nc : node fields -> cell fields
   D_cn = -D_nc.H : cell fields -> node fields

Each ordinary difference is divided by ``operator_k0 * dt``. The Ampère
operator ``D_AMPERE`` starts as a copy of ``D_cn``. On a surface-impedance
wall it uses the clipped circulation, while Faraday's law retains
``D_nc``. The TM eigenproblem acts on the ``E_a`` nodes.

.. code-block:: text

   A_TM = -mu_t [D_AMPERE inv(mu_w) D_nc + eps_a]
   A_TM E_a = lambda E_a

For TE, it is assembled on the ``H_a`` cells:

.. code-block:: text

   A_TE = -eps_t [D_nc inv(eps_w) D_AMPERE + mu_a]
   A_TE H_a = lambda H_a

In both cases:

.. code-block:: text

   operator_neff = sqrt(-lambda)

The solver selects the initial square root and checks the direction of
real power after reconstructing the fields. A purely evanescent mode
decays in positive ``w``. See :ref:`eigenmode-conventions` for the sign
choice and :ref:`eigenmode-frequency-symbols` for the conversion to
``complex_neff``.

PEC constraints remove electric scalar degrees of freedom from the TM
problem, while PMC constraints remove magnetic scalar degrees of freedom from
the TE problem. Longitudinal inverse-material operators are evaluated only on
unconstrained degrees of freedom: constrained entries receive a zero inverse.
After the reduced sparse eigenproblem is solved, the eigenvectors are expanded
back to their full node or cell arrays and every constrained field component
is explicitly zeroed.

1D field reconstruction
-----------------------

For TM, the selected ``E_a`` eigenvector gives:

.. code-block:: text

   H_t = -operator_neff E_a / (eta0 mu_t)
   H_w = i inv(mu_w) D_nc E_a / eta0

For TE, the selected ``H_a`` eigenvector gives:

.. code-block:: text

   E_t = eta0 operator_neff H_a / eps_t
   E_w = -i eta0 inv(eps_w) D_AMPERE H_a

The other three field components are identically zero for the selected 2D
polarization. The reconstructed electric fields are in V/m and magnetic
fields are in A/m.

1D normalization and phase alignment
------------------------------------

Each propagating mode is normalised to one watt per metre of invariant-axis
length. A non-propagating mode instead uses the positive E/H-balanced scale
defined in :ref:`eigenmode-power`; it is retained
as a monitor reference but is not a one-watt power wave. For TM, node-sampled
``E_a`` and ``H_t`` are first averaged onto transverse cells:

.. code-block:: text

   P_TM = 0.5 Re sum(-E_a H_t*) dt

For TE, ``E_t`` and ``H_a`` already share the cell locations:

.. code-block:: text

   P_TE = 0.5 Re sum(E_t H_a*) dt

If a passive branch has negative real power along the solver's forward axis,
the propagation-constant branch is reversed and its dependent fields are
reconstructed before normalisation. Each complex mode is then phase-rotated
to a deterministic real-profile convention used for tracking and, for a
propagating source anchor, FDTD injection.

Applying the 1D solution to a port
----------------------------------

``EigenmodeSource`` samples component materials from the mode's live invariant
layer, supplies the corresponding PEC/PMC masks, and maps the returned line
profiles back into the thin 3D Yee arrays used by the FDTD source kernels.
The TM source uses the single live invariant layer; the TE source uses the
shared interior layer of its two-cell invariant thickness. Inactive components
and TE outer boundary planes are explicitly zero.

Modes are selected using the same shift-invert convention as the full-vector
2D solver. ``plot_fields`` writes one row per computed mode with line plots of
all three active fields, including their node- or cell-sampled locations.

.. _eigenmode-vector-operator:

Full-vector eigenproblem for a 3D model
=======================================

``fdfd_2d_mode_solver.py`` contains ``FDFD_2D_mode_solver``, the full-vector
solver used when a gprMax eigenmode source has two physical transverse
coordinates.

.. _eigenmode-2d-coordinates:

2D coordinates and Yee grid shapes
----------------------------------

The solver works in a local coordinate system rather than the global gprMax
``x``, ``y`` and ``z`` axes:

``u``
    First transverse source-plane axis.

``v``
    Second transverse source-plane axis.

``w``
    Propagation-normal axis.

For example, a source normal to global ``z`` uses local ``u=x``, ``v=y`` and
``w=z``. A source normal to global ``x`` uses local ``u=y``, ``v=z`` and
``w=x``.

The solver is built on a true staggered Yee grid. Material arrays supplied to
the constructor must already be sampled at the corresponding local field
component locations. The solver does not average cell-centred material data and
it does not collapse all fields onto a common rectangular array.

For a transverse source region containing ``Nu`` by ``Nv`` Yee cells, the
expected local component shapes are:

.. list-table::
   :class: api-parameters
   :header-rows: 1

   * - Array
     - Field component
     - Shape
   * - ``eps_r_uu``
     - ``E_u``
     - ``(Nu, Nv + 1)``
   * - ``eps_r_vv``
     - ``E_v``
     - ``(Nu + 1, Nv)``
   * - ``eps_r_ww``
     - ``E_w``
     - ``(Nu + 1, Nv + 1)``
   * - ``mu_r_uu``
     - ``H_u``
     - ``(Nu + 1, Nv)``
   * - ``mu_r_vv``
     - ``H_v``
     - ``(Nu, Nv + 1)``
   * - ``mu_r_ww``
     - ``H_w``
     - ``(Nu, Nv)``

The returned modal fields use the same native Yee shapes:

.. list-table::
   :class: api-parameters
   :header-rows: 1

   * - Modal field
     - Shape
   * - ``modal_Eu``
     - ``(Nu, Nv + 1)``
   * - ``modal_Ev``
     - ``(Nu + 1, Nv)``
   * - ``modal_Ew``
     - ``(Nu + 1, Nv + 1)``
   * - ``modal_Hu``
     - ``(Nu + 1, Nv)``
   * - ``modal_Hv``
     - ``(Nu, Nv + 1)``
   * - ``modal_Hw``
     - ``(Nu, Nv)``

Only transverse fields participate in gprMax eigenmode source injection. The
longitudinal fields ``E_w`` and ``H_w`` are still reconstructed because they
are part of the full-vector mode solution, but the TF/SF correction kernels use
only the tangential/transverse modal components.

2D solver inputs
----------------

The constructor signature is:

.. code-block:: text

   FDFD_2D_mode_solver(
       frequency,
       du,
       dv,
       mode_index,
       eps_r_uu,
       eps_r_vv,
       eps_r_ww,
       mu_r_uu,
       mu_r_vv,
       mu_r_ww,
       pec_u_mask=None,
       pec_v_mask=None,
       pec_w_mask=None,
       pmc_u_mask=None,
       pmc_v_mask=None,
       pmc_w_mask=None,
       guess=None,
       surface_boundary=None,
       *,
       artificial_pec_masks=None,
       fdtd_dt=None,
       propagation_spacing=None,
       pmc_edges=(),
       mode_solver="cpu",
   )

``frequency``
    Modal solve frequency in Hz.

``du``, ``dv``
    Local transverse cell sizes in metres. The solver normalises finite
    differences by ``operator_k0 * du`` and ``operator_k0 * dv``.

``mode_index``
    Zero-based modal index requested by the caller. The solver computes
    ``mode_index + 1`` modes, then exposes the requested mode through
    ``modal_Eu``, ``modal_Ev``, ``modal_Ew``, ``modal_Hu``, ``modal_Hv``,
    ``modal_Hw`` and ``modal_real_neff``.

``eps_r_*`` and ``mu_r_*``
    Complex relative permittivity and permeability arrays sampled at the local
    Yee component locations listed in :ref:`eigenmode-2d-coordinates`.

``pec_u_mask``, ``pec_v_mask``, ``pec_w_mask``
    Optional explicit boolean masks for constrained electric degrees of
    freedom. They must match the ``E_u``, ``E_v`` and ``E_w`` shapes.

``pmc_u_mask``, ``pmc_v_mask``, ``pmc_w_mask``
    Optional explicit boolean masks for constrained magnetic degrees of
    freedom. Non-finite entries in the matching permeability arrays are also
    interpreted as PMC.

``guess``
    Optional spectral shift. If omitted, the solver chooses a conservative shift
    from the largest finite bulk material magnitude, before SIBC adds surface
    admittance to the electric coefficients. SIBC remains in the eigenproblem.

``mode_solver``
    Select ``"cpu"``, ``"cuda"`` or ``"metal"`` for the aperture eigensolve. The
    :ref:`time-stepping device <eigenmode-port-cuda>` is independent.

``surface_boundary``
    Optional compiled impedance-volume boundary. See :doc:`impedance_surfaces`
    for retained-component masks and clipped curl rows.

``artificial_pec_masks``
    Three masks for the native electric components in local ``(u, v, w)``
    order. The port supplies the window constraints separately from material
    PEC so the confinement check can identify physical walls.

``pmc_edges``
    Transverse edges on domain PMC symmetry planes. The port supplies the
    corresponding local names (``u_min``, ``u_max``, ``v_min``, ``v_max``).
    The solver applies magnetic image symmetry at those edges.

``fdtd_dt``
    Optional keyword-only FDTD time step in seconds. A positive finite value
    enables the leapfrog frequency symbol and requires ``frequency`` below
    temporal Nyquist.

``propagation_spacing``
    Optional keyword-only positive finite cell spacing along ``w``, in
    metres. Enables conversion from the longitudinal difference symbol to
    the phase propagation constant. See :ref:`eigenmode-frequency-symbols`.

2D array ordering
-----------------

All component arrays are flattened with Fortran order:

.. code-block:: python

   flat = array.ravel(order='F')

and modal vectors are reshaped back with:

.. code-block:: python

   array = vector.reshape((*shape, num_modes), order='F')

There is no axis-order switch. gprMax must pass local ``u``/``v`` slices in the
same native transverse ordering used by the extracted source plane.

Electric walls and magnetic symmetry planes
-------------------------------------------

A PEC removes the tangential electric degrees of freedom at the wall. A
window edge on a declared PMC symmetry plane has the complementary magnetic
symmetry. The full-vector solver releases the artificial electric clamp
there and uses the reflected tangential H sample in the difference stencil.
An SIBC crossing that plane retains its boundary equation. A physical PEC
constraint, including one at a corner shared with a PEC edge, still applies.

The solver detects electric PEC in two ways:

1. Explicit electric masks passed through ``pec_u_mask``, ``pec_v_mask`` and
   ``pec_w_mask``.
2. Non-finite values, normally ``np.inf + 0j``, in the electric material arrays.

For example:

.. code-block:: python

   eps_r_uu[pec_u_mask] = np.inf + 0j
   eps_r_vv[pec_v_mask] = np.inf + 0j
   eps_r_ww[pec_w_mask] = np.inf + 0j

Each electric component is treated independently:

* ``pec_u_mask`` constrains ``E_u`` to zero.
* ``pec_v_mask`` constrains ``E_v`` to zero.
* ``pec_w_mask`` constrains ``E_w`` to zero.

Port extraction uses the final native Yee electric material IDs, including
samples shared by neighbouring geometry objects. It does not expand
cell-centred PEC voxels into extra electric constraints. Consequently an air
bore carved with averaging disabled is solved with the same electric clamps
as its FDTD update. Averaging and object order can still change the represented
geometry and its cutoff.

After masks are built, PEC material entries are replaced by finite placeholders
before matrix assembly:

.. code-block:: python

   eps_r_uu[self.pec_u_mask] = 1.0 + 0j

The physics is carried by removed/constrained degrees of freedom, not by the
placeholder value. Large finite values such as ``1e8`` or ``1e10`` are ordinary
finite material values and are intentionally not treated as PEC.

2D eigenproblem
---------------

The solver constructs rectangular sparse derivative matrices between true Yee
component grids. The core local operators are:

.. code-block:: text

   DEU_EW_TO_EU : E_w -> E_u
   DEV_EW_TO_EV : E_w -> E_v
   DEU_EV_TO_HW : E_v -> H_w
   DEV_EU_TO_HW : E_u -> H_w

and their adjoint magnetic-grid counterparts:

.. code-block:: text

   DHU_HV_TO_EW = -DEU_EW_TO_EU.H
   DHV_HU_TO_EW = -DEV_EW_TO_EV.H
   DHU_HW_TO_HU = -DEU_EV_TO_HW.H
   DHV_HW_TO_HV = -DEV_EU_TO_HW.H

Stack the transverse electric samples as a column vector
:math:`E_{uv} = [E_u, E_v]^T`.

The solver forms the standard full-vector FDFD ``P`` and ``Q`` matrices and
solves:

.. code-block:: text

   transverse_product = P * Q
   transverse_product * Euv = eigenvalue * Euv  (on free electric rows)

where the operator index is recovered from:

.. code-block:: python

   operator_neff = sqrt(-eigenvalue)

Here :math:`P` maps transverse magnetic samples to electric rows and
:math:`Q` maps electric samples to magnetic rows. Their product acts on
the electric field. Restricting the product to the free electric unknowns
gives the operator :math:`A` used in :ref:`tracking-anchor-residuals`.
The vector solver checks the same :ref:`phase and power conventions
<eigenmode-conventions>` as the scalar solver. It recovers the public
``complex_neff`` as described in :ref:`eigenmode-frequency-symbols`.

A field concentrated near a conductor may be a physical wall mode.
The checks in :ref:`tracking-anchor-residuals` evaluate its discrete field
equations, and :doc:`eigenmode_tracking_theory` describes how mesh and window
comparisons test its sensitivity to the port cross-section.

Eliminating constrained degrees of freedom
------------------------------------------

PEC constraints are applied by removing constrained transverse electric degrees
of freedom from the eigenproblem:

.. code-block:: python

   A = transverse_product[self.free_euv_mask, :][:, self.free_euv_mask]

Removing electric samples does not, in general, justify setting their paired
transverse magnetic samples to zero. Write :math:`s=i n_{\mathrm{op}}` and use
the solver's normalized transverse magnetic vector :math:`h`, so that the
unconstrained equations are :math:`s e=P h` and :math:`s h=Q e`. Split magnetic
samples into :math:`a`, whose paired transverse electric update is live, and
:math:`c`, whose paired electric sample is PEC. The latter have no live Ampere
equation, but Faraday's law at the clamped electric sample still requires

.. math::

   P_{ca}h_a+P_{cc}h_c=0,\qquad
   s h_a=Q_a e,\qquad
   s h_c=-P_{cc}^{-1}P_{ca}Q_a e.

Here the first index of :math:`P` selects electric rows (free :math:`f` or
constrained :math:`c`); the second selects magnetic samples. The exact reduced
electric operator is therefore

.. math::

   \left(P_{fa}Q_a-P_{fc}P_{cc}^{-1}P_{ca}Q_a\right)e
   =s^2 e=-n_{\mathrm{op}}^2 e.

For conventional voxel PEC walls the forcing :math:`P_{ca}Q_a` vanishes on the
free electric columns, and the usual sparse product suffices. Otherwise the
solver applies this Schur complement through a sparse factorization of
:math:`P_{cc}`. With spectral shift :math:`\lambda_{\rm shift}`, shift-invert iteration factors the sparse block system

.. math::

   \begin{pmatrix}
   P_{fa}Q_a-\lambda_{\rm shift} I & P_{fc}\\
   P_{ca}Q_a & P_{cc}
   \end{pmatrix},

whose upper inverse block is the shifted reduced inverse. No dense Schur
matrix is formed for the sparse eigensolve. The same static reconstruction
supplies the modal H fields and the operator used for tracking residuals.
A singular reconstruction is a numerical failure. Actual PMC constraints and
impedance-volume retained-sample masks continue to exclude their own magnetic
degrees of freedom.

When the reduced matrix has only one more degree of freedom than the requested
mode count, the solver uses a dense eigensolve because ARPACK requires
``k < N - 1``. For larger systems the default CPU path uses shift-invert
ARPACK and retries with a
roundoff-scale shift perturbation if the original shift produces a singular
factorisation.

With ``mode_solver="cuda"`` or ``"metal"``, the block system above has an identity
mass matrix on the free electric rows and zeros on the static rows.
The :ref:`GPU solver <dgtd-cuda-modes>` iterates on the electric
unknowns and recovers the static variables through the shifted solve.
It selects the roots nearest the requested shift and checks both the
mixed equations and the reduced Yee residual. A scalar line problem
has no static block.

The reduced eigenvectors are then expanded back to the full
transverse field-vector size and constrained fields are explicitly zeroed.

The inverse ``eps_r_ww`` and ``mu_r_ww`` operators are built only on free
longitudinal degrees of freedom. Constrained entries receive zero inverse
values so that no division by ``np.inf`` or placeholder data affects the
reconstructed fields.

2D field reconstruction
-----------------------

After solving the eigenproblem, the solver reconstructs:

* ``E_u`` and ``E_v`` directly from the transverse eigenvector.
* ``H_u`` and ``H_v`` from ``Q * Euv / sqrt(eigenvalue)``, using the branch
  ``sqrt(eigenvalue) = +j*operator_neff`` selected by the propagation convention.
* ``E_w`` from transverse magnetic curl terms.
* ``H_w`` from transverse electric curl terms.

Magnetic fields are converted to physical A/m using ``eta0``:

.. code-block:: python

   H = 1j * H_normalized / eta0

The solver then zeroes all constrained fields to ensure returned modal fields
satisfy the enforced constraints exactly.

2D normalization and phase alignment
------------------------------------

Propagating modes are normalised to carry one watt of time-average power.
Non-propagating modes instead use the finite E/H-balanced scale defined in
:ref:`eigenmode-power`; they can enter the tracked
monitor-reference bank but not the source/power bank. Real power is computed
from cell-centred transverse Poynting flux by averaging the staggered
transverse fields onto local cells:

.. code-block:: text

   P = 0.5 * Re integral((E_u * H_v* - E_v * H_u*) dA)

If a passive branch carries negative real power along the solver's forward
axis, the propagation-constant branch is reversed and all dependent fields
are reconstructed before normalisation. Each complex mode is then
phase-rotated to a deterministic real-profile convention. This makes plotted,
tracked, and (for propagating source anchors) injected fields easier to
compare.

Applying the 2D solution to a port
----------------------------------

``sources.py`` extracts complex material tensors from ``G.ID`` after the Yee
grid has been built. This is the correct integration point because ``G.ID`` is
already sampled at Yee component locations.

For a source plane, ``sources.py`` maps global components into local
``u``/``v``/``w`` components:

.. code-block:: python

   local_to_global = (
       self.transverse_axes[0],
       self.transverse_axes[1],
       self.normal_axis,
   )

It then extracts six native Yee slices:

* electric local ``u`` component: ``(Nu, Nv + 1)``
* electric local ``v`` component: ``(Nu + 1, Nv)``
* electric local ``w`` component: ``(Nu + 1, Nv + 1)``
* magnetic local ``u`` component: ``(Nu + 1, Nv)``
* magnetic local ``v`` component: ``(Nu, Nv + 1)``
* magnetic local ``w`` component: ``(Nu, Nv)``

For electric materials:

* finite conductivity is folded into complex permittivity,
* ``se == inf`` is converted to ``np.inf + 0j``, which the solver treats as
  PEC.

For magnetic materials:

* finite magnetic conductivity is folded into complex permeability,
* ``sm == inf`` is converted to ``np.inf + 0j``, which the solver treats as
  PMC.

PMC constraints, like PEC constraints, follow the final native Yee component
material IDs. Cell-centred PMC voxels are not expanded into additional magnetic
constraints, including when reducing the port cross-section to a 1D solve.

After solving, ``sources.py`` maps local modal fields back to global component
slots. The Cython injection kernels consume the transverse components with
their native staggered shapes; longitudinal modal fields are stored but are not
used for TF/SF source corrections.

.. _eigenmode-source-theory:

From solved fields to a broadband source
========================================

The source must turn the complex fields at the anchors into real
tangential fields at staggered FDTD times and positions. The phasor
convention fixes the signs used for propagation, attenuation and the
in-phase and quadrature (I/Q) components of the incident wave.

.. _eigenmode-conventions:

Phasor, Fourier and propagation conventions
-------------------------------------------

gprMax advances real fields in time. Whenever a complex frequency-domain
field is used, it follows the electrical-engineering convention

.. math::

   \mathbf{E}(u,v,w,t)
   = \operatorname{Re}\left\{
       \widetilde{\mathbf{E}}(u,v,\omega)
       \exp(+j\omega t-j\beta w)
     \right\}.

The forward Fourier transform uses the complementary negative-sign kernel,

.. math::

   X(\omega)=\int_{-\infty}^{\infty}x(t)\exp(-j\omega t)\,dt,

so NumPy's ``rfft`` returns the positive-frequency coefficients used by this
phasor convention, and ``irfft`` reconstructs the real signal with positive
frequency time dependence ``exp(+j*omega*t)``. The FFT sign is not a second
physical convention: it is the analysis kernel paired with the phasor
synthesis sign.

With ``exp(+j*omega*t)``, the continuum Maxwell curl equations are

.. math::

   \nabla\times\widetilde{\mathbf{E}}
   &= -j\omega\widetilde{\boldsymbol{\mu}}
      \widetilde{\mathbf{H}},\\
   \nabla\times\widetilde{\mathbf{H}}
   &= +j\omega\widetilde{\boldsymbol{\epsilon}}_c
      \widetilde{\mathbf{E}}.

Their continuum electric and magnetic conductivity terms are

.. math::

   \epsilon_{r,c}(\omega)
   &= \epsilon_r(\omega)
      -j\frac{\sigma}{\omega\epsilon_0},\\
   \mu_{r,c}(\omega)
   &= \mu_r(\omega)
      -j\frac{\sigma_m}{\omega\mu_0}.

For nondispersive material extraction on an FDTD grid, the solver instead
uses the exact midpoint conductivity terms

.. math::

   \epsilon_{r,c}^{\mathrm{Yee}}
   &= \epsilon_r-j\frac{\sigma\cos(\omega\Delta t/2)}{\Omega\epsilon_0},\\
   \mu_{r,c}^{\mathrm{Yee}}
   &= \mu_r-j\frac{\sigma_m\cos(\omega\Delta t/2)}{\Omega\mu_0},

with the temporal symbol from :ref:`eigenmode-frequency-symbols`.
Low-level callers supply their own complex relative material arrays; passing
``fdtd_dt`` does not reinterpret those arrays as conductivity parameters.

For a forward passive mode,

.. math::

   \beta=k_0n_{\mathrm{eff}}=\beta_r-j\alpha,
   \qquad \alpha\geq 0,

and therefore

.. math::

   \exp(-j\beta w)
   =\exp(-j\beta_r w)\exp(-\alpha w).

For passive propagation, :math:`\operatorname{Im}(n_{\mathrm{eff}})\leq 0`.
A purely evanescent mode uses ``Im(n_eff) < 0`` so it decays in positive
local ``w``. In an ordinary propagating mode, phase and power both travel
forward and ``Re(n_eff) > 0``. They can point in opposite directions in
a backward-wave medium. If the initial branch carries negative real
power and reversing it preserves passivity, the solver reverses the
operator index and reconstructs the fields. The resulting mode carries
power forward even though its phase travels backward.

As a continuum example, at 5 GHz a homogeneous material with
``epsilon_r=9`` and ``sigma=2 S/m`` has

.. math::

   \epsilon_{r,c}\simeq 9-j7.190,
   \qquad
   n\simeq 3.203-j1.122.

This gives :math:`\alpha=-k_0\operatorname{Im}(n)\simeq
117.6\ \mathrm{m}^{-1}`. The field magnitude after 0.5 mm is approximately
``exp(-alpha * 0.5e-3) = 0.943``.

Preparing the source
--------------------

The source is prepared after geometry construction, when material IDs already
refer to their final Yee-component locations. The workflow is:

1. Validate the source plane, requested direction, mode index, waveform, and
   one or more solve frequencies.
2. Choose local coordinates ``(u, v, w)``. The ``u`` and ``v`` axes lie in the
   source plane and ``w`` is normal to it. In a 2D TM or TE model, one of the
   transverse axes is the invariant axis and only one is physical.
3. Extract complex relative permittivity and permeability at every native Yee
   component position on the source plane. PEC and PMC cells become explicit
   component constraints.
4. At each requested frequency, solve either the 1D scalar TM/TE problem for a
   2D FDTD model or the 2D full-vector problem for a 3D FDTD model, using the
   owning grid's time step and normal cell spacing.
5. Reconstruct all modal E and H components, zero constrained degrees of
   freedom, apply either real-power or balanced E/H normalization, and choose
   a consistent global phase.
6. Map local modal arrays back to global x/y/z component slots. If the local
   coordinate mapping is left-handed, reverse H so that the Poynting direction
   remains correct.
7. Assemble the modal bank. With automatic tracking, match fields across
   anchors, select a basis in each persistent degenerate group and test
   interpolation at interval midpoints. The source and receiver share the
   aligned fields. See :doc:`eigenmode_tracking_theory` for these steps.
8. Select real-only, single-frequency I/Q, or multi-anchor broadband synthesis.
9. During time stepping, apply the tangential incident fields as TF/SF
   corrections on the appropriate side of the source plane.

The modal solution describes the cross-section at the source reference plane.
Propagation away from that plane is performed by the FDTD grid itself. The
explicit propagation constant is used in the broadband E/H staggering and in
frequency interpolation, not to overwrite fields throughout the guide.

.. _eigenmode-power:

Mode selection, fields and power
--------------------------------

Port mode numbers are one-based. The sparse shift-invert solver targets
eigenvalues near a material-derived guess and returns an ordered list at
each anchor. Legacy tracking uses those ranks. With ``tracking="auto"``, a
label originates at the reference anchor and follows the associated fields,
even if another mode overtakes it in the ordered list. The solver arrays use
zero-based indices internally.

For a 3D model, transverse modal power is evaluated on local cells as

.. math::

   P=\frac{1}{2}\operatorname{Re}
   \sum_{u,v}
   \left(E_uH_v^*-E_vH_u^*\right)\Delta u\Delta v.

The native Yee components are averaged only as needed to place each product on
the same transverse cell. For a 2D model, the equivalent line integral gives
power per metre along the invariant axis. If a passive branch initially has
negative real power along the solver's forward axis, gprMax reverses its
propagation-constant branch and reconstructs the dependent fields. A
propagating mode is then scaled to one watt in 3D or one watt per metre in 2D.
A non-propagating mode has no independent forward real power and instead
receives a finite balanced E/H field scale for tracking and diagnostics; that
scale is not a one-watt normalization.

This normalization defines the scale of the modal profile at the source
plane. Multiplying the source waveform amplitude by a factor multiplies both
incident E and H by that factor; for a monochromatic mode, time-average power
therefore scales with the square of the waveform amplitude only where the
mode has valid real-power normalization.

The one-watt propagating profiles form the source-synthesis and real-power
bank. Modal monitoring also retains a second, tracked reference bank. Before
a reference profile is used in a generalized-only bin, both its E and H
fields are multiplied by the same factor so that

.. math::

   P_\mathrm{bal}=\frac{1}{4\eta_0}\int
   \left(|\mathbf E_t|^2+\eta_0^2|\mathbf H_t|^2\right)\,dA=1

(or the corresponding 2D line integral). This positive balanced quantity is
a field-scale convention, not transported real power. Applying it to both
propagating and evanescent monitor references prevents their original solver
scales from introducing an artificial coefficient-scale jump. It does not
license interpolating through the cutoff singularity: propagating and
evanescent references remain in separate interpolation branches.

The solver returns the positive-local-``w`` mode. A source requested in the
negative global direction retains the electric profile and reverses the
magnetic orientation in the TF/SF updates, as required for the opposite
Poynting vector.

Global phase and the real-only test
-----------------------------------

An eigenvector has arbitrary complex phase. Before deciding how to inject a
single-frequency profile, gprMax finds the phase rotation that makes all
*tangential* E and impedance-scaled H components as real as possible. If
:math:`F_q` denotes every such component sample, with H samples first scaled
by :math:`\eta_0`, the rotation is

.. math::

   \phi=-\frac{1}{2}\arg\left(\sum_q F_q^2\right),
   \qquad F_q' = F_q\exp(j\phi).

Only tangential components enter this test because longitudinal mode
components can be intrinsically in quadrature while not participating in the
TF/SF correction. After rotation, the normalized imaginary residual is

.. math::

   r=\sqrt{
     \frac{\sum_q\left[\operatorname{Im}(F_q')\right]^2}
          {\sum_q\left|F_q'\right|^2}
   }.

If ``r <= 1e-8``, the tangential spatial profiles are effectively real. gprMax
stores their real parts and multiplies them directly by the requested real
waveform. The H waveform is evaluated with its Yee half-time-step and
half-normal-cell phase delay. This path avoids unnecessary FFT preparation for
ordinary lossless fixed-profile modes.

Why complex modes need I/Q injection
------------------------------------

A single real scalar waveform cannot reproduce a general complex spatial
profile. At one field sample let :math:`F_R` and :math:`F_I` be the real
and imaginary parts of the mode, with :math:`j^2=-1`. Let :math:`C(\omega)`
be the one-sided drive spectrum and :math:`Z(t)` its real time-domain
waveform, obtained by the inverse real Fourier transform,

.. math::

   F=F_R+jF_I,
   \qquad Z(t)=\operatorname{irfft}\{C(\omega)\}.

The desired real field is

.. math::

   \operatorname{Re}\{F C(\omega)\exp(j\omega t)\}.

gprMax realizes this with two real bases:

.. math::

   F_R\operatorname{irfft}\{C\}
   +F_I\operatorname{irfft}\{jC\}.

Because ``irfft(j*C)`` is the negative quadrature of ``irfft(C)``, this sum is
exactly the required real part. No complex values are passed to the real FDTD
update arrays.

When the single-frequency residual exceeds the tolerance, gprMax uses this
I/Q construction with one modal anchor. The same solved profile and
``n_eff`` are used for every significant FFT bin of the waveform. This is a
fixed-profile approximation: use multiple solve frequencies when the modal
shape or propagation constant varies appreciably across the waveform
bandwidth.

Spectrum and piecewise-linear modal interpolation
-------------------------------------------------

For the automatic waveform, gprMax first forms the requested smooth spectral
magnitude and finds the circular time support of its zero-phase analytic
envelope. It then applies the earliest discrete delay that places all envelope
samples above the significance threshold inside the causal record. This keeps
the requested spectrum while reserving as much of the simulation window as
possible for the packet to traverse the model and decay.

The real waveform is sampled at the FDTD interval for the requested number of
iterations. It is zero-padded to the next power of two at least twice as long
as the simulation record, and transformed with ``numpy.fft.rfft``. For FFT
bin :math:`m`, let its frequency and coefficient be :math:`f_m` and :math:`S_m`.
Non-finite samples and a zero or non-finite spectrum are errors; gprMax does
not replace the excitation with a zero-valued source.

For source synthesis, piecewise-linear weights :math:`w_{k,m}` interpolate
between surrounding propagating source anchors and satisfy

.. math::

   \sum_k w_{k,m}=1.

Below or above the anchor range, the nearest endpoint receives weight one.
This avoids a hard spectral truncation. Significant waveform energy outside
the anchor range is governed by the spectrum-coverage policy: the default is
an error, while an explicit ``warn`` policy permits endpoint extrapolation
with a warning. The source-interpolated fields and propagation constant are

.. math::

   \mathbf{E}_m &= \sum_k w_{k,m}\mathbf{E}_k,\\
   \mathbf{H}_m &= \sum_k w_{k,m}\mathbf{H}_k,\\
   n_{\mathrm{operator},m} &= \sum_k w_{k,m}n_{\mathrm{operator},k},\\
   K_m &= \frac{\Omega(f_m)}{c}n_{\mathrm{operator},m},\\
   \beta_m &= \frac{2}{\Delta w}\sin^{-1}\left(\frac{K_m\Delta w}{2}\right).

The inverse spatial difference is evaluated at each FFT bin after operator
index interpolation, including endpoint extrapolation. Single-frequency I/Q
sources, banks with only one retained anchor, and downstream solvers without
operator-index metadata retain the constant/legacy physical-index convention
:math:`\beta_m=2\pi f_m n_m/c`. In particular, a single-frequency source holds
its physical phase index constant across the pulse.

Significant source energy in the longitudinal grid stop band is an error:
refine the normal cell spacing or narrow the excitation bandwidth.
Sub-threshold tails in that stop band are discarded; the scalar waveform
reconstruction error includes their removal. DC and Nyquist bins are excluded
before this propagation calculation.

Linear interpolation of individually normalized modes does not in general
preserve unit power. gprMax constructs the cross-power matrix

.. math::

   P_{kl}=\frac{1}{2}\int
   \left(\mathbf{E}_k\times\mathbf{H}_l^*\right)
   \cdot\hat{\mathbf{w}}\,dA

(or the corresponding 2D line integral), and calculates

.. math::

   p_m=\operatorname{Re}
   \left\{\sum_{k,l}w_{k,m}P_{kl}w_{l,m}\right\},
   \qquad a_m=\frac{1}{\sqrt{p_m}}.

Here :math:`k,l` index the solved anchors, :math:`p_m` is the real power
of the interpolated profile in frequency bin :math:`m`, and :math:`a_m`
is the amplitude factor that restores unit power. Invalid or nearly
zero interpolated power is an error because a finite fallback would no longer
represent the requested one-watt incident wave.

Yee time and space staggering
-----------------------------

Electric and magnetic fields are offset by half a time step and their
tangential samples at the TF/SF surface are offset by half a normal cell. For
each bin, gprMax applies the magnetic staggering factor

.. math::

   M_m=\exp\left[j\left(
       \frac{\omega_m\Delta t}{2}
       +\frac{\beta_m\Delta w}{2}
   \right)\right].

Here :math:`\omega_m=2\pi f_m` is the physical angular frequency, and
:math:`\beta_m` is recovered from the longitudinal difference symbol. The
temporal difference symbol :math:`\Omega` is not a phase frequency.

The local coordinate is defined in the requested propagation direction. The
tangential H correction lies half a cell on the incident side of the electric
reference plane, giving the positive spatial phase in this relative factor.
For a lossy mode this local factor can have magnitude greater than one because
the incident-side sample precedes the reference plane; this does not represent
growth in the forward direction. Forward propagation over a positive distance
``d`` is always tested by ``exp(-j*beta*d)``, whose magnitude is below one for
a passive mode.

The spectral coefficients assigned to anchor ``k`` are therefore

.. math::

   C^E_{k,m} &= w_{k,m}S_m a_m,\\
   C^H_{k,m} &= w_{k,m}S_m a_m M_m.

Each anchor field is split into real and imaginary arrays, and each coefficient
set is inverse-transformed both normally and after multiplication by ``j``.
The FDTD source update then sums the two I/Q bases over all anchors.

DC and, for an even transform length, the Nyquist bin are self-conjugate. They
cannot carry a general complex modal coefficient while preserving a real time
record, so gprMax discards those two bins. Significant DC or Nyquist energy
produces a warning that the requested excitation has been changed. Use a
band-limited waveform; for a finite frequency band,
``EigenmodeExcitation(..., waveform='auto')`` synthesizes one automatically.

TF/SF injection into the FDTD updates
-------------------------------------

The source plane is a total-field/scattered-field interface. In continuous
form, the incident mode corresponds to equivalent surface currents

.. math::

   \mathbf{J}_s &= \hat{\mathbf{n}}\times\mathbf{H}_{\mathrm{inc}},\\
   \mathbf{M}_s &= -\hat{\mathbf{n}}\times\mathbf{E}_{\mathrm{inc}}.

The discrete implementation applies the equivalent correction directly to
the curl updates adjacent to the plane:

* the magnetic-field update uses the incident tangential E profile;
* the electric-field update uses the incident tangential H profile;
* the side of the plane and correction sign depend on ``+`` or ``-`` source
  direction;
* only transverse/tangential components are injected. Longitudinal fields are
  reconstructed and retained for diagnostics but do not enter these TF/SF
  corrections.

Because modal fields are stored on their native Yee component grids, the
source does not resample every component onto a common rectangle. The update
kernels consume the component-specific array shapes documented earlier in
this page. This preserves PEC/PMC constraints, tangential staggering, and the
mode solver's discrete curl relationships.

For real-only sources, one real modal array per component is multiplied by the
waveform value. For I/Q and broadband sources, each update sums all anchor and
quadrature contributions prepared by the inverse FFT. In both cases, source
activation is clipped to the configured waveform start and stop times.

Single-frequency sources record ``single_frequency_iq_reasons`` and log the
individual selection reasons alongside the measured modal-profile residual:
``complex modal profile``, ``drive phase/delay``, and/or
``complex longitudinal staggering``. A small modal residual can therefore
coexist with I/Q injection. Negative real propagation is handled by the
signed real-only time shift and does not itself require I/Q. Eigenmode
solvers, source staggering, and monitor propagation use the active simulation's
``em_consts["c"]`` for the speed of light.

Reduced-mode surface impedance
------------------------------

The 1D solver accepts an optional ``surface_boundary`` in its local
``(t, a, w)`` basis. gprMax projects this from the compiled SIBC geometry,
retaining only the live invariant layer. The TM electric scalar and TE
longitudinal electric rows use the clipped Ampere derivative and the exact
discrete surface-ADE admittance. Faraday retains its ordinary Yee derivative;
the two derivatives need not be negative adjoints at a clipped wall.
``resistance=float('inf')`` gives exactly zero surface admittance.

In a reduced 2D guide the modal window spans the invariant storage
dimension. Its artificial PEC constraint applies only at the two physical
transverse ends. An SIBC electric row on an artificial edge takes the PEC
condition. Include at least one opaque cell beyond the wall to retain its
surface admittance. For an interior row, gprMax rejects a window that
omits a magnetic sample needed by the clipped circulation.

CPU, CUDA and Metal matched guides support all 2D TE/TM orientations.
At an internal matched aperture the auxiliary guide continues the
device-side wall and retained medium uniformly through its own PML.
Both direct and matched-port sources apply the modal forcing and ADE
correction to the surface rows. See :ref:`sibc-port-aperture` for setup and
:ref:`impedance-pml-theory` for the coupled update.

.. _eigenmode-virtual-coupling:

Matched-guide aperture coupling
-------------------------------

For ``EigenmodePort(..., matched=True)`` the guide continues the device
material into an auxiliary grid. At Yee plane :math:`p`, the device cell
is :math:`p` for a positive direction and :math:`p-1` for a negative
direction. The normal E and transverse H material samples come from this
cell. The transverse E and normal H samples use a one-sided material
stencil at the aperture, retaining transverse averaging. This allows a
material change behind the port. A surface-impedance wall can end at an
internal aperture, as described in :ref:`impedance-pml-theory`. A port
clear of such walls can also sit on a domain face. The :ref:`legacy FDTD
declaration <legacy-virtual-waveguide>` requires a uniform internal cut.

The TF/SF incident-mode correction acts on an internal plane of the
auxiliary grid. Let
:math:`w` be the port-normal coordinate and :math:`u,v` the transverse
coordinates. Let :math:`\Gamma` denote the aperture where the main grid
meets the auxiliary grid. The grids share the normal magnetic sample there,

.. math::

   H_w^{\mathrm{aux}}\big|_{\Gamma}
   = H_w^{\mathrm{main}}\big|_{\Gamma},

and the aperture updates for :math:`E_u` and :math:`E_v` use the ordinary Yee
curl with the two normal-neighbour magnetic samples taken from different
grids. Here :math:`n` counts time steps, :math:`C_A` multiplies the old
electric field, and :math:`C_u,C_v,C_w` weight the magnetic differences
along the indicated axes. The transverse differences :math:`\Delta_u` and
:math:`\Delta_v` act on neighbouring samples of the normal magnetic field.
The aperture update is

.. math::

   E_u^{n+1}\big|_{\Gamma}
   &= C_A E_u^n\big|_{\Gamma}
      + C_v\,\Delta_v H_w
      - C_w\left(H_v^{\mathrm{aux}}-H_v^{\mathrm{main}}\right),\\
   E_v^{n+1}\big|_{\Gamma}
   &= C_A E_v^n\big|_{\Gamma}
      + C_w\left(H_u^{\mathrm{aux}}-H_u^{\mathrm{main}}\right)
      - C_u\,\Delta_u H_w.

The signs reverse consistently for the opposite port direction. The updated
tangential E samples are shared with the main-grid aperture. At an internal
cut the duplicate main-grid continuation behind the aperture is disconnected.
At an exterior face the rear normal E sample belongs to the auxiliary grid. The
3D axis/direction variants use compiled Cython kernels. Reduced 2D coupling
uses vectorized operations on the live field layer, preserving its native
staggering without introducing invariant-axis side walls.

On CPU, CUDA and Metal without MPI, bulk electric dispersion is supported in
both 3D and reduced TE/TM matched guides. Conductivity and instantaneous
polarization storage are included in the electric update coefficients. For
each dispersive aperture sample, the curl result above is completed by

.. math::

   h_{\rm bulk}^n &= \sum_m \operatorname{Re}(a_m T_m^n),\\
   E^{n+1} &= E_{\mathrm{curl}}^{n+1} - C_{\rm hist}h_{\rm bulk}^n,\\
   T_m^{n+1} &= d_m T_m^n + b_m(E^n-E^{n+1}).

For material pole :math:`m`, :math:`T_m^n` is its stored state at step
:math:`n`, :math:`a_m` weights its contribution to the bulk history, and
:math:`b_m` weights the change in electric field that drives the next
state. :math:`E_{\rm curl}^{n+1}` is the electric update before the history
correction. The factor :math:`d_m` multiplies the previous pole state, and
:math:`C_{\rm hist}` converts the accumulated bulk history
:math:`h_{\rm bulk}^n` to an electric-field correction. The coefficients
are the same as in the bulk ADE update. The auxiliary boundary owns this history because the ordinary bulk
kernels omit tangential E on its outer plane. The final corrected field is
shared with the main grid. For SIBC contact rows, the auxiliary guide instead
copies the complete sparse constitutive equation, including every retained
bulk pole and independent Foster history, and uses the coupled sparse solve.
This also applies inside its longitudinal PML. OpenCL and MPI do not
support dispersive aperture coupling.

.. _eigenmode-measurement-theory:

Modal reception and scattering coefficients
===========================================

Each port measures the Fourier components of the fields at its
reference plane. All ports sample the output frequencies of one
``EigenmodeBand``. Automatic ports share candidate frequencies, while
ports with explicit anchors retain their own lists. Each port resolves
the tracked modes, validity masks and any fallback independently.

A single driven channel supplies the incident reference for one
column of the S matrix. Simultaneous drives give active reflection
ratios for that combined state. To recover the complete matrix, use
:ref:`independent excitations <eigenmode-study>`. A passive FDTD run
requires a matched guide at every modal port and writes the raw spectra
without an S matrix.

For each requested frequency :math:`f_q`, let :math:`x_n` be a sampled
field component at step :math:`n` and :math:`X_q^{(n)}` the complex
Fourier sum accumulated before that sample. The recursive update is

.. math::

   X_q^{(n+1)}=X_q^{(n)}
     +\Delta t\,x_n\exp(-j2\pi f_q n\Delta t).

The phase factor is advanced once per bin and time step. To bound complex64
recurrence drift in long simulations, both oscillators are reconstructed from
their physical times every 1024 iterations using float64 argument reduction;
the HDF5 ``PhaseReanchorInterval`` attribute records this interval. Electric
fields use integer FDTD times, while magnetic fields use their half-time-step
phase.
Transverse Yee components are averaged to common cells only inside the
projection. A passive receiver samples the magnetic reference plane half a
normal cell upstream of the electric plane. At a TF/SF source, H is sampled
half a cell downstream so that both fields are on the total-field side. The
final decomposition corrects either offset using each mode's propagation
constant.

The DFT-bin monitor basis is selected independently from source synthesis. A
power-wave-valid bin uses the interpolated one-watt propagating bank. A
generalized-only bin uses ``anchor_mode_reference_valid`` instead. It first
selects the applicable contiguous evanescent reference run inside the solved
candidate range; interpolation never crosses cutoff or spans disconnected
evanescent runs. Outside that range, it uses the nearest tracked reference
endpoint. Every selected anchor E/H pair is divided by the square root of its
``anchor_balanced_power``, then E, H, and the operator index are
interpolated with identical branch-local weights. The propagation constant is
mapped at each DFT frequency using the same discrete symbols as source
synthesis; branches retaining only one anchor keep their physical phase
index constant. The interpolated
cell-centred E/H pair is balanced once more before its Gram matrices are
formed. Keeping all three quantities on the same tracked branch is essential
below cutoff, where modal admittance becomes reactive; interpolating only the
propagation constant while retaining a propagating endpoint E/H pair would
not correctly separate forward and backward amplitudes at one plane.

A bin that enters the numerical spatial stop band after interpolation loses
power-wave validity. It retains its selected propagating-bank weights,
fields, and propagation constant, with final cell-centred balanced
normalization for generalized coefficients. It does not select a different
physical-cutoff branch. Existing conditioning and separation checks still
determine whether those coefficients can be reported.

The HDF5 port group preserves ``anchor_complex_neff`` as the physical phase
index. When available, ``anchor_operator_neff`` stores the corresponding
dimensionless operator indices with the same anchor/mode axes. ``beta``
records the actual propagation constant used at every DFT bin, in radians
per metre, with frequency/mode axes. These datasets also describe runs that
reuse cached modal anchors.

For several requested modes, independent overlaps are insufficient when the
discrete profiles are not exactly orthogonal. At each frequency gprMax forms
electric and magnetic Gram matrices,

.. math::

   G^E_{mn}
     &= \frac{1}{2}\int
        (\mathbf E_n\times\mathbf H_m^*)\cdot\hat{\mathbf w}\,dA,\\
   G^H_{mn}
     &= \frac{1}{2}\int
        (\mathbf E_m^*\times\mathbf H_n)\cdot\hat{\mathbf w}\,dA,

and solves both systems for the total electric and magnetic modal
coefficients. For each mode, let :math:`a` be the complex amplitude of
the wave travelling in the declared port direction and :math:`b` the
amplitude travelling back. The electric coefficient is :math:`x=a+b`.
The staggered magnetic coefficient is
:math:`y=p_+a-p_-b`, where :math:`p_+` and :math:`p_-` are the forward
and backward half-cell phase factors, then

.. math::

   a=\frac{y+p_-x}{p_++p_-},\qquad b=x-a.

With port directions defined into the device, driving mode :math:`n`
at port 1 gives the following scattering coefficient for mode :math:`m`
at receiving port :math:`j`,

.. math::

   S_{j m,\,1 n}(f)=\frac{b_{j,m}(f)}{a_{1,n}(f)}.

Consequently the explicitly numbered source port gives S11 and a downstream
multimode port gives one S21 result for every requested destination mode.
These are generalized modal-amplitude ratios. ``reference_basis_valid`` records
only pre-solve reference eligibility. ``coefficient_valid`` then marks each
coefficient that survives both the electric and magnetic conditioned solves,
finite half-cell phase reconstruction, and finite-value checks.
``coefficient_valid_S`` additionally requires a usable source coefficient and
a -60 dB incident-spectrum floor evaluated separately for power-wave and
generalized-only source bins. Bins remain present in the arrays, but unusable
S entries are NaN. ``power_wave_valid`` further requires destination-mode
power-wave support and a valid destination power matrix. ``power_wave_valid_S`` includes
those destination gates and additionally requires the launched source mode and
its power matrix to be physically valid.

For each electric or magnetic Gram matrix, a singular value is retained only
when

.. math::

   s_i > \max\left(
      \frac{p_{\rm mach}}{10^{-3}},
      \frac{s_{\max}}{\kappa_{\mathrm{lim}}}
   \right),
   \qquad
   \kappa_{\mathrm{lim}}=\min\left(10^{10},\frac{10^{-3}}{p_{\rm mach}}\right),

Here :math:`s_i` is a singular value and :math:`p_{\rm mach}` is the gap
between 1 and the next larger representable number in the stored field precision. If all
singular values pass, gprMax solves the complete system directly. If not, a
truncated full-system SVD fallback is considered only when the active set
contains both power-wave and generalized-only coordinates. The discarded
right-singular subspace must have Frobenius projection no larger than
:math:`10^{-3}` onto the power-wave coordinates; otherwise the complete solve
is rejected. Among accepted fallbacks, only coordinates whose ambiguity in
the discarded subspace is no larger than :math:`10^{-3}` in *both* the
electric and magnetic solves become ``coefficient_valid``. This can preserve a
power-wave coordinate when only a generalized-only coordinate is singular,
but it rejects a nullspace that mixes physical modes.

``condition_number`` reports the larger electric/magnetic full-system
condition number for a direct solve. For a successful truncated fallback it
instead reports the larger condition number of the two retained singular
subspaces, not the singular original system; it is infinite when no
coefficient survives. The small Gram systems and SVD are evaluated in
complex128 even when the stored FDTD fields and Gram entries use complex64.

A below-cutoff mode can therefore produce finite incident/outgoing
coefficients and a continuous S21 amplitude. In a uniform guide its forward
amplitude varies as :math:`\exp(-\alpha L)` for
:math:`\beta=-j\alpha`; this is the attenuation of a field coefficient, not
the transport of real power by an isolated evanescent wave. At exact cutoff,
:math:`\beta=0` and the true forward/backward eigenmode basis coalesces. An
E/H-balanced reference may approach a finite limiting coefficient there, but
the directional decomposition is not unique and must be treated as
conditioning-sensitive.

The same Gram matrices define the Hermitian forward-wave power form

.. math::

   W=\frac{1}{2}\left(G^E+G^H\right),\qquad
   P(c)=\operatorname{Re}\{c^\mathrm{H}Wc\}.

The implementation symmetrizes :math:`W` against round-off and checks that it
is finite and positive semidefinite. Keeping the off-diagonal terms is
essential for degenerate, nearly degenerate, or merely non-orthogonal
finite-grid profiles. Individual coefficient magnitudes therefore are not
additive modal powers. A pure evanescent mode has zero independent real power,
so ``coefficient_valid_S`` may be true while
``power_basis_valid`` and ``power_wave_valid_S`` are
false. In particular, :math:`|S|^2` must not be used as an evanescent power
fraction.

For net accepted power, let :math:`x=a+b` be the total electric coefficient
and :math:`y=a-b` the co-located total magnetic coefficient after the
half-cell correction. The direct time-average flux is

.. math::

   P_{\mathrm{acc},p}
     =\operatorname{Re}\{y_p^\mathrm{H}G^E_p x_p\}.

This reduces to :math:`P(a_p)-P(b_p)` when :math:`G^E_p` is Hermitian.
For a lossy port, its anti-Hermitian part supplies a forward/backward
interference term which must be retained.

At each frequency this quadratic form is evaluated on the valid propagating
mode subspace. All off-diagonal terms within that subspace are retained, but
generalized-only rows and columns are excluded. An invalid propagating mode
invalidates the accepted-power result rather than being silently omitted.

For active port :math:`p`, let :math:`D_p` select its explicitly driven modes.
The externally driven incident power is

.. math::

   P_{\mathrm{inc}}
     = \sum_{p\,\mathrm{active}}
       \operatorname{Re}\!\left\{
       a_{p,D_p}^{\mathrm{H}}W_{p,D_pD_p}a_{p,D_p}\right\}.

Thus a one-channel run retains the previous single-mode definition, while a
simultaneous multimode run keeps the cross terms between non-orthogonal driven
modes on the same physical port. Passive modal receivers have zero generator
incident power, but their signed accepted power remains in the multiport
balance used for gain. This distinction makes realized gain use launched
source power while gain uses the net power accepted by the radiating
structure. The power adapter applies the power-normalization and power-matrix
masks, so generalized below-cutoff coefficients do not enter gain,
accepted-power, or energy-balance normalization.

Interpreting a lossy mode
-------------------------

For a passive lossy mode with phase and power travelling in the same
direction, check the following properties.

* positive ``Re(n_eff)`` for the selected forward phase branch;
* negative ``Im(n_eff)``;
* positive modal power in the requested source direction;
* a forward magnitude factor
  ``abs(exp(-j*k0*n_eff*d)) < 1`` for ``d > 0``;
* a nonzero complex-profile residual in general, causing I/Q injection;
* downstream attenuation to be produced by the FDTD material updates after
  the mode has been launched.

The port-mode field plots show tangential E and H vectors for every retained
anchor and report the complex effective index. E and H magnitudes are
normalised independently in their panels. A nonzero receiver field alone does
not validate a lossy mode: sign-sensitive validation must also check
``Im(n_eff)``, modal power direction, and forward attenuation.

Interpolation and discretisation errors
---------------------------------------

Material dispersion is sampled at each anchor. Between anchors the port
interpolates the aligned fields and operator index. The midpoint residual
tests this approximation against the discrete Maxwell equations at an
unsolved frequency. A large value calls for closer anchor spacing even if
the tracked profiles at the two ends have high overlap. See
:ref:`tracking-midpoint-theory` for the test and its refinement policy.

Spatial and temporal discretisation also affect a measurement. For example,
the bulk pole model uses the physical-frequency material response, whereas
FDTD advances its bulk ADEs at a finite time step. Refine the mesh, time
step and frequency spacing separately when checking scattering convergence.

Complete matrices, active reflection, and antenna normalization
---------------------------------------------------------------

Consider a device with a left port numbered 1 and a right port numbered 2,
with one propagating mode at each. At a particular frequency, let
:math:`a_1,a_2` be the complex amplitudes (magnitude and phase) of waves
travelling toward the device and :math:`b_1,b_2` those travelling away from it.
The matrix relation is

.. math::

   \begin{bmatrix}b_1\\b_2\end{bmatrix}
   =
   \begin{bmatrix}S_{11}&S_{12}\\S_{21}&S_{22}\end{bmatrix}
   \begin{bmatrix}a_1\\a_2\end{bmatrix}.

The first index of :math:`S_{ij}` names the **output** channel and the second
names the **input** channel. Driving port 1 while no wave enters from port 2
sets :math:`a_2=0`, giving :math:`b_1=S_{11}a_1` and
:math:`b_2=S_{21}a_1`. Measuring both ports therefore determines the first
column. It does not reveal how the device responds to a wave entering from
port 2.

For independent cases, assemble the measured incident and outgoing columns
into :math:`A(f)` and :math:`B(f)`. The complete matrix satisfies

.. math::

   B = S A.

Solving this system accounts for measured incident waves at nominally passive
channels. A missing or ill-conditioned incident basis invalidates the affected
matrix bins. For reciprocal linear, time-invariant materials and consistent
modal normalization, phase conventions, and reference planes,
:math:`S_{ij}=S_{ji}`. Reciprocity alone does not require
:math:`S_{11}=S_{22}`; that equality in example 4 additionally follows from
the device's symmetry.

A simultaneous drive q has spectral multiplier

.. math::

   w_q(f) = A_q\exp(j\phi_q)\exp(-j2\pi f\,t_{\mathrm{delay},q}).

The API takes :math:`\phi_q` in degrees and :math:`t_{\mathrm{delay},q}` in seconds.
For a coherent incident vector :math:`a`, active reflection is

.. math::

   \Gamma_{\mathrm{active},q} = \frac{b_q}{a_q}
       = \frac{\sum_j S_{qj}a_j}{a_q}.

Its coefficient and power-wave masks also require an adequately excited
denominator. It depends on the incident vector, so it cannot replace the
independent cases used to determine :math:`S`.

For the array along y in example 5, spacing d and constant progressive phase
:math:`\Delta\phi` give the ideal forward xy-plane maximum

.. math::

   \sin\phi_{\mathrm{peak}}(f)
       = -\frac{\Delta\phi}{k(f)d},\qquad k(f)=\frac{2\pi f}{c}.

The phase increment is in radians in this equation. Positive observation
angle is measured from +x toward +y. For d = 18 mm and an increment of -108
degrees, the predicted angles at 8, 9, 10, 11, and 12 GHz are approximately
38.7, 33.7, 30.0, 27.0, and 24.6 degrees. These ideal array-factor angles do
not include the aperture element pattern or mutual coupling.

For radiation intensity U, total radiated power :math:`P_{\mathrm{rad}}`,
accepted power :math:`P_{\mathrm{acc}}`, and externally driven incident power
:math:`P_{\mathrm{inc}}`, the antenna quantities are

.. math::

   D = \frac{4\pi U}{P_{\mathrm{rad}}},\qquad
   G = \frac{4\pi U}{P_{\mathrm{acc}}},\qquad
   G_{\mathrm{realized}} = \frac{4\pi U}{P_{\mathrm{inc}}}.

The power adapter uses the physical power-wave subspace and its full power
matrix. Finite below-cutoff coefficients do not enter gain or energy-balance
normalization. The ``port_power/modal_ports`` output repeats the modal waves,
mode indices, power matrix, and physical masks at the NTFF frequencies so
that the normalization can be audited.

Material and sampling assumptions
---------------------------------

* Material tensors are diagonal in the local ``u``/``v``/``w`` basis.
* The finite-difference operators use first-order sparse Yee-grid differences.
* Each bulk dispersive pole is evaluated at the physical frequency.
  The SIBC port operator uses the harmonic response of the discrete surface
  update, as derived in :doc:`impedance_surfaces_theory`.
* A single anchor supplies a fixed modal profile across the pulse spectrum.
  Multiple anchors resolve its frequency dependence within connected
  intervals of usable fields. The pulse synthesis discards DC and Nyquist
  bins and warns when they contain significant energy.

The :ref:`tracking checks <tracking-open-guide>` test window sensitivity
separately from the :ref:`power-wave validity checks <eigenmode-results>`.
For the discretization and measurement settings to vary in a convergence
study, see :ref:`eigenmode-convergence`.
