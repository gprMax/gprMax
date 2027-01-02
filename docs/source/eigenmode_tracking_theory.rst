.. _eigenmode-tracking-theory:
.. _eigenmode-auto-tracking-theory:

*************************
Eigenmode tracking theory
*************************

At each frequency anchor the :doc:`Yee port eigenproblem <eigenmode_port_theory>`
supplies a new set of fields. The tracker must decide which fields to
associate across frequencies and whether several fields can be mixed
without violating Maxwell's equations. This distinction matters at
crossings and in guides with repeated eigenvalues.

The first seven sections follow the decisions made by ``tracking="auto"``.
Use :ref:`the datasets by stage <tracking-dataset-reference>` to connect
a diagnostic to its test. See the :doc:`eigenmode_tracking` guide for
input choices, worked models and field plots. For ports on a fitted
mesh, see the :ref:`DGTD port solver <dgtd-eigenmode-port>`.

.. contents:: On this page
   :local:
   :depth: 1

1. Solve and validate the anchor modes
======================================

At each frequency anchor the port solves the transverse eigenproblem for the
requested channels and nearby candidates. Their sampled fields and propagation
constants are the input to branch association.

By default, ``extra_candidates`` requests four additional eigenpairs per
solve, subject to the number of free degrees of freedom. The full-vector
solver also enlarges the Arnoldi search space in its sparse eigensolve.
These settings address different problems. Extra candidates bring nearby
branches into the comparison. The larger search space helps retain all
independent vectors of a repeated eigenvalue through an Arnoldi restart.
If the returned group lacks a partner, a rotation within its span cannot
recover the missing field.

A search candidate can supply a missing partner without creating a public
source or monitor channel.

.. _tracking-anchor-residuals:

Eigenpair and Maxwell residuals for a raw mode
----------------------------------------------

At a solved anchor, two residuals measure the accuracy of a mode.
The eigenpair residual :math:`r_{\rm eig}` tests the reduced problem
solved for the mode. The Maxwell residual :math:`r_{\rm M}` tests the
fields reconstructed from that solution. Both use the default anchor
tolerance ``1e-7``.

Let :math:`u,v` be the two axes across the port and :math:`w` its normal.
For a full-vector port, stack the native transverse components in Yee
sample order as :math:`e_t=(E_u,E_v)^{\mathsf T}` and
:math:`h_t=-i\eta_0(H_u,H_v)^{\mathsf T}`, where :math:`\eta_0` is the
free-space impedance and :math:`i^2=-1`. The superscripts
:math:`\mathsf T` and :math:`\mathrm H` denote transpose and conjugate
transpose, respectively. Let :math:`P` map magnetic samples to electric rows
and :math:`Q` map electric samples to magnetic rows, with the port's wall
constraints included. The first-order Maxwell equations are

.. math::

   P h_t=\zeta e_t,\qquad Qe_t=\zeta h_t,\qquad
   \zeta=i n_{\rm op},\qquad \lambda=\zeta^2=-n_{\rm op}^2.

Here :math:`n_{\rm op}` is the effective index of the discrete operator
before conversion to the FDTD phase propagation constant. Applying :math:`P`
to the second equation and substituting the first gives
:math:`P Q e_t=\zeta^2 e_t` on the free electric rows. The eigensolver
stores only those electric unknowns. The **insertion matrix** :math:`S`
maps their vector :math:`v` back to the full transverse electric grid.
If there are :math:`N` electric samples and :math:`n` free samples at
grid indices :math:`i_1,\ldots,i_n`, then :math:`S` is the
:math:`N\times n` matrix formed from columns :math:`i_1,\ldots,i_n` of
the identity matrix, in the order used by the solver. Thus :math:`S v`
inserts zeros at clamped samples, and :math:`S^{\mathrm H}` extracts the
free entries. For example, if samples 1 and 3 are free and sample 2 is
clamped, the two maps are

.. math::

   S=\begin{bmatrix}1&0\\0&0\\0&1\end{bmatrix},\qquad
   S\begin{bmatrix}v_1\\v_2\end{bmatrix}
      =\begin{bmatrix}v_1\\0\\v_2\end{bmatrix},\qquad
   S^{\mathrm H}\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix}
      =\begin{bmatrix}x_1\\x_3\end{bmatrix}.

The reduced operator first inserts the electric unknowns, applies the two
transverse Maxwell operators and then extracts the free electric rows,

.. math::

   A=S^{\mathrm H}P Q S,\qquad A v=\lambda v.

Here the product uses the free magnetic samples. When a PEC clamp couples
to a static magnetic component, :math:`Q` includes its reconstruction
from the wall equation, as derived in :doc:`eigenmode_port_theory`.
For a computed eigenpair :math:`(v,\lambda)`, the normalised defect is

.. math::

   r_{\mathrm{eig}} =
   \frac{\|Av-\lambda v\|_2}
        {\max(\|Av\|_2+\|\lambda v\|_2,\;10^{-2}\|v\|_2)}.

The reduced eigenvalue is dimensionless. The denominator floor provides an
absolute-defect scale per unit vector norm at cutoff, while the first term
preserves the relative test away from cutoff. An exact zero eigenpair with a
nonzero vector has zero residual. Zero vectors and nonfinite defects are
assigned an infinite residual. Each mixed vector uses the same formula with
its assigned eigenvalue.

To evaluate the Maxwell residual :math:`r_{\rm M}`, write each discrete
field equation as :math:`a=b`. Here :math:`a` and :math:`b` are the
vectors obtained by evaluating the left- and right-hand sides on the same
retained Yee samples for one mode. For example, in
:math:`P h_t=\zeta e_t`, the magnetic field gives :math:`a=P h_t`, and
the electric field gives :math:`b=\zeta e_t`. Their difference is the
error in this equation. With :math:`\|\cdot\|_2` denoting the Euclidean
norm and :math:`s` a lower bound on the normalisation scale, the
dimensionless defect is

.. math::

   d(a,b;s)=\frac{\|a-b\|_2}{\max(\|a\|_2+\|b\|_2,\,s)}.

For a nonzero root the solver obtains :math:`h_t=Qe_t/\zeta`, so it
tests the remaining equation :math:`P h_t=\zeta e_t`. At a verified
zero root the two equations decouple and the solver tests both. With
:math:`s_0=\|e_t\|_2+\|h_{t,\mathrm{free}}\|_2`, the raw-mode Maxwell
residual is

.. math::

   r_{\rm M}=
   \begin{cases}
     d(P h_t,\zeta e_t;10^{-2}s_0), & \zeta\ne 0,\\
     \max\{d(P h_t,0;10^{-2}s_0),\,d(Qe_t,0;10^{-2}s_0)\}, & \zeta=0.
   \end{cases}

The :math:`P` comparison uses the retained electric rows, including static
Faraday equations at PEC samples, and excludes rows paired with PMC
constraints. The :math:`Q` comparison uses the free magnetic rows. A zero
field norm or a nonfinite defect or denominator gives an infinite raw
residual. The larger of :math:`r_{\rm eig}` and :math:`r_{\rm M}` determines
numerical validity. The scalar 1D solver reconstructs the complementary
fields directly from its scalar eigenvector and records
:math:`r_{\rm M}=r_{\rm eig}` for a raw mode.

The full-vector solver reconstructs numerical-zero modes directly from the
first-order transverse equations. It tests the eigenvalue and the
unit-vector defect at zero against a roundoff scale based on the spectral
shift and transverse Yee stencil. If the reduced nullspace has basis
:math:`X`, the range of :math:`QX` gives the magnetic cutoff fields and
the right nullspace of :math:`QX` gives the coefficients of the electric
cutoff fields in :math:`X`. The magnetic fields retain the corresponding
reduced preimages for eigenpair checks.

A valid zero-root mode can be tracked through cutoff. Source eligibility
still requires positive forward power.

2. Follow branches and degenerate spans across frequency
========================================================

The anchor nearest the band centre seeds the public labels, with the lower
frequency chosen on a tie. Tracking proceeds towards both band edges. Each
assignment compares the complex E/H fields and the predicted eigenvalue.
A candidate can remain unmatched when the evidence is ambiguous.

Field overlap and eigenvalue prediction
---------------------------------------

Field overlap measures how similar two patterns are after ignoring an
arbitrary overall phase. It allows an x-like mode to match the next x-like
mode even when their raw solution numbers differ. The propagation-constant
trend provides another clue; neither the list position nor that trend alone
decides the match.

For candidate :math:`i` at anchor :math:`k`, concatenate the native physical
electric and impedance-scaled magnetic fields into a normalised column:

.. math::

   q_{k,i} = \frac{(\mathbf E_{k,i},\eta_0\mathbf H_{k,i})}
                   {\|(\mathbf E_{k,i},\eta_0\mathbf H_{k,i})\|_2},
   \qquad
   O_{ij}=|q_{k,i}^{\mathrm H}q_{k+1,j}|^2.

The :ref:`CUDA and Metal aperture solvers <eigenmode-port-cuda>` can
form the complex inner products for large candidate sets on the GPU.
The CPU handles smaller products and assigns the channels.
The squared overlap is insensitive to arbitrary complex phase and is clipped
to :math:`[0,1]` against round-off. Invalid or nonfinite field columns cannot
provide a valid matched anchor. With two previously tracked anchors, the
native eigenvalue is predicted by linear extrapolation in frequency:

.. math::

   \widehat\lambda_i(f_{k+1}) = \lambda_i(f_k)
     + \frac{f_{k+1}-f_k}{f_k-f_{k-1}}
       [\lambda_i(f_k)-\lambda_i(f_{k-1})].

The first step uses the previous eigenvalue without extrapolation. The same
rule applies while traversing anchors toward lower frequencies. For an
individual-mode candidate, the assignment cost is

.. math::

   d_{ij} &= \frac{|\lambda_j(f_{k+1})-\widehat\lambda_i(f_{k+1})|}
                       {\max(1,|\lambda_i(f_k)|)},\\
   C_{ij} &= 1-O_{ij}+0.1\min(d_{ij}^2,4).

Candidates below ``tracking_overlap`` (default squared overlap 0.8) are
excluded. Additional unmatched columns have cost ``unmatched_cost`` (0.65).
A minimum-total-cost one-to-one assignment prevents two public labels from
claiming the same candidate. For each proposed individual match, the solver
repeats assignment with that edge forbidden. The increase in total cost must
be at least ``assignment_margin`` (0.02); otherwise the identity remains
unmatched. Thus a locally strong overlap is insufficient if an almost equally
good competing assignment exists.

Following the span of a repeated eigenvalue
-------------------------------------------

The two TE11 fields in a circular guide span the same space whether the
solver returns x/y polarisations or two diagonal polarisations. The overlap
of individual fields depends on that choice. Comparing the spans gives the
same result for either basis, including when the raw columns are
nonorthogonal. Singular value decomposition (SVD) supplies orthonormal
columns for this comparison.

Let :math:`F\in\mathbb C^{N\times r}` contain the flattened E/H field columns
for an :math:`r`-mode group. Candidate assignment uses the normalised columns
:math:`q_i` above; alignment uses the full E/H frame at its current scaling.
In the reduced singular value decomposition, the columns of :math:`U`
and :math:`V` are the left and right singular vectors of the field matrix
:math:`F`. The diagonal of :math:`\Sigma` contains its singular values,

.. math::

   F=U\Sigma V^{\mathrm H},\qquad
   \Sigma=\operatorname{diag}(s_1,\ldots,s_r),\qquad
   s_1\ge\cdots\ge s_r\ge0.

The implementation requires finite singular values and
:math:`s_r>s_1/10^8`. It rejects rank loss or excessive conditioning instead
of silently dropping a partner and changing the group's dimension. The
orthonormal span basis and its transformation from the input columns are

.. math::

   Q=U,\qquad B=V\Sigma^{-1},\qquad FB=Q,\qquad Q^{\mathrm H}Q=I.

This Euclidean E/H normalisation compares spans and conditions the power
check; it does not by itself give unit transported power.

For equal-rank spans at two anchors, a second SVD gives their principal angles:

.. math::

   Q_a^{\mathrm H}Q_b=L\,\operatorname{diag}(s_1,\ldots,s_r)
                       R^{\mathrm H},\qquad
   s_i=\cos\theta_i.

The smallest singular value measures the least well matched direction. The
automatic candidate-assignment score is

.. math::

   O_{\mathrm{span}} = s_{\min}^2(Q_a^{\mathrm H}Q_b).

Identical spans have score one even if their input columns have unrelated
phases, ordering, rotations, or nonorthogonal bases. A missing or substantially
changed direction lowers the smallest singular value even when the other
directions match well. Assignment compares the squared score against
``tracking_overlap`` (default 0.8). The later aligned-group continuity check
uses the unsquared :math:`s_{\min}` with its separate 0.9 warning and
0.6 rejection thresholds.

Recovering incoming groups at a crossing
----------------------------------------

The candidate gap ``cluster_gap`` (``1e-5``) is an upper limit on grouping,
not evidence that every nearby mode belongs to one degenerate eigenspace.
Span reservation uses whole-group eigenvalue spreads no larger than the
smaller of this gap and the ``1e-8`` degeneracy tolerance. Previously tracked
members must meet that bound in both their last solved and predicted
eigenvalues; new groups are checked at the new anchor. Complete-link admission
prevents a chain of close eigenvalues from joining resolved endpoints.

A persistent pair may temporarily share an eigenvalue cluster with a crossing
branch. When group sizes differ, project each column of the larger group onto
the smaller span, and select as many columns as the smaller span's dimension.
The squared projection scores of the last selected and first excluded columns
must differ by at least ``subspace_margin`` (0.02). The selected equal-size
spans must then pass the usual smallest-principal-angle overlap test. The
operation is symmetric for merging and splitting clusters. Group selection
remains sequential, prioritising the largest admissible match, then assignment
cost and overlap; there is no global group-assignment margin. Matched members
are reserved, and remaining modes enter individual assignment. No fields are
mixed by this subset-selection step.

At a crossing, the eigensolver can return arbitrary combinations of all
coincident modes. A recovery pass first continues the fields from a resolved
neighbour through this full span. If :math:`Q` is an orthonormal basis for the
new cluster, :math:`F` contains its original E/H columns, and :math:`R`
contains the neighboring reference fields, recovery uses

.. math::

   Y=QQ^{\mathrm H}R,\qquad T=F^{+}Y.

Here :math:`Y` contains the projected reference fields, :math:`F^+` is
the Moore--Penrose pseudoinverse, and the columns of :math:`T` give the
coefficients of those fields in the original cluster basis.

When the cluster merges previously resolved groups, successful raw-column
assignment alone does not bypass recovery. Each assigned subgroup must match
the projected reference span to a projector tolerance of ``1e-8``; otherwise
the full-span projection above restores its identity.
For frequency-dependent subspaces this is a finite-anchor transport
approximation; its projector error must be controlled by anchor refinement,
even when the mixed eigen-residual vanishes at an exact coincidence.

The same transformation :math:`T` is applied to every E/H component. Projection
preserves reference subgroups without forcing distinct subgroups to be mutually
orthogonal. Recovery requires full rank, sufficient complete-span overlap,
compatible propagation roots, and a mixed eigen-residual within
``residual_tolerance`` (default ``1e-7``).
Both the reference candidates and the new cluster must pass the solver's
spatial-resolution check when that diagnostic is available; a small
eigenproblem residual alone does not establish spatial resolution.
The 2D solver also reevaluates
the reconstructed transverse and longitudinal Maxwell equations. The accepted
fields then enter the usual association procedure. Failed checks follow the
normal refinement/failure policy.

Transport starts at the anchor with the least total degeneracy; ties favor
the requested reference frequency and then the lower anchor index. Public
labels still originate at the requested reference anchor. A recovered cluster
can be continued across several consecutive coincident anchors. The HDF5
``mode_tracking/subspace_recovery`` records the original candidate slots,
reference slots, transformations, and residuals before final reordering.

Recovery uses field history, without TE/TM labels or spatial symmetry tests.
A persistent four-dimensional degeneracy with no resolved neighboring
subgroups remains one tracking group. There is no imposed two-mode limit.
Independent longitudinal/gradient separation and detection of the supported
native symmetry groups can subsequently decompose its source span. Detection
uses sampled materials, boundary constraints, and positioned operations at
every anchor, followed by modal closure, power, continuity, and residual
checks. If no symmetry decomposition passes, any validated independent
separation is retained; remaining unresolved blocks use smooth continuation.

After association, automatic mixing groups are partitioned using their
eigenvalue trajectories throughout the solved bank, with the tighter ``1e-8``
whole-group spread bound at every anchor. This retains persistent subgroups
even if the reference anchor coincides with a crossing. Field mixing still
requires the propagation-branch, positive-power, rank, and mixed-residual
checks in :ref:`eigenmode-degenerate-theory`. Independently established groups
may share an eigenvalue at a crossing: their complete coincident field bank
must remain full rank and have a positive, well-conditioned power form. Each
group is whitened separately; the complete bank retains cross-group power
terms for receiving decomposition.

Refining an ambiguous association
---------------------------------

An ambiguous interval triggers a solve at its midpoint. The
default limits are eight refinement levels, a minimum relative frequency
step of ``1e-5``, and 200 additional solves per port, shared with verification.
Required primary anchors are not removed to meet that budget. Persistent
ambiguity follows the anchor policy: automatic anchors may fall back to a
single band-centre profile; multiple explicit anchors raise an error.
For an ambiguous interval :math:`[f_a,f_b]`, the next frequency is
:math:`f_m=(f_a+f_b)/2`; subdivision stops when
:math:`(f_b-f_a)/\max(|f_m|,1\,\mathrm{Hz})\le10^{-5}` or a configured limit
is reached. A midpoint solve uses the same extra-candidate allowance and the
assignment is reevaluated across the bank. The current algorithm does not
increase that allowance automatically on each retry. Increase
``extra_candidates`` explicitly if inspection indicates missing candidates.

If automatic anchor selection falls back to the centre profile, the port uses
that one field across the band and records the unresolved interval. Inspect
the fields on either side before using that fixed-profile approximation.

.. _eigenmode-degenerate-theory:

3. Build a channel basis within each persistent span
====================================================

An isolated mode needs only a phase convention. A persistent degenerate
span admits many bases with the same propagation constant. To assign a
field to each port channel, gprMax normalises the span by forward power,
then examines its longitudinal fields and their transverse variation. These
steps can resolve families even in a guide with no spatial symmetry.

For example, the same eigenvalue in a square guide can belong to both TE
and TM fields. Mixing them gives another valid eigenfield but changes what
the source launches. Separating them by longitudinal content first preserves
the two families when symmetry or a requested polarisation is applied later.

Fields can mix only within a group whose native eigenvalue spread is below
:math:`10^{-8}\max(1,\max|\lambda|)`, and mixed-mode relative eigen-residuals
must satisfy ``residual_tolerance`` (default :math:`10^{-7}`). Resolved splitting in a declared group is an
error; automatic tracking keeps split branches as independent modes.
Each field keeps its own propagation constant. Modes on opposite propagation
branches remain separate even if their squared eigenvalues coincide.

Continuity is measured using the smallest principal subspace-overlap singular
value: below 0.9 warns, and below 0.6 rejects an in-band match. Legitimate
automatic guard trimming and cutoff exclusion apply to the whole group;
failed groups never silently fall back member by member. Non-propagating
group anchors are excluded from excitation and power waves. Automatic
tracking carries the polarisation basis into the evanescent span by
unitary alignment of the joint E/H fields. A group that still satisfies
the eigenpair residual can supply generalised monitor references.

Construct a repeatable reference frame
--------------------------------------

For generic alignment, gprMax constructs a repeatable basis from the subspace projector
:math:`\Pi=QQ^{\mathrm H}`. Let :math:`e_\ell` be a coordinate vector in the
flattened E/H sample order, and let :math:`W` contain the canonical columns
already selected. For each unused coordinate, form

.. math::

   z_\ell=(I-WW^{\mathrm H})\Pi e_\ell.

Choose the largest :math:`\|z_\ell\|_2`, breaking an exact tie by the lowest
coordinate index. Normalise it and multiply by a complex phase so its selected
coordinate is positive real. Repeat until there are :math:`r` columns.
The implementation applies the projector through :math:`Q` without forming
the dense :math:`N\times N` matrix. A missing independent direction is an
error.

For the resulting frame :math:`F_c`, a least-squares solve determines
:math:`T_c=F^\dagger F_c`, so :math:`FT_c=F_c` up to numerical precision.
Because the projector depends on the span, this construction avoids choosing
an orientation from arbitrary raw eigenvectors. The fixed sample ordering
defines the orientation of this reference frame.
Power normalisation is then applied before transport.

Power conditioning and normalization
------------------------------------

For group coefficients :math:`c`, define the discrete cross-power matrix
using the port's propagation direction :math:`\hat{\mathbf w}` and its Yee
field quadrature:

.. math::

   C_{ij}=\frac12\int
       (\mathbf E_j\times\mathbf H_i^*)\cdot\hat{\mathbf w}\,dA,\qquad
   P=\frac{C+C^{\mathrm H}}{2},\qquad
   P(c)=c^{\mathrm H}Pc.

The 1D cross-section uses its corresponding line quadrature and power per
unit invariant length. A change of basis :math:`F\mapsto FT` transforms this
Hermitian power form as :math:`P\mapsto T^{\mathrm H}PT`.

Testing power directly in a poorly conditioned solver basis can exaggerate
conditioning because the quadratic form contains that basis twice. The code
first uses the SVD preconditioner :math:`B=V\Sigma^{-1}` and tests
:math:`P_B=B^{\mathrm H}PB`. Its eigenvalues must be finite and satisfy
:math:`p_{\min}>p_{\max}/10^8`, ensuring an independent positive-power basis.
A small eigenvalue residual does not substitute for this power test.

For generic subspace alignment, the canonical basis constructed above has
transform :math:`T_c` and power matrix
:math:`P_c=T_c^{\mathrm H}PT_c=Z\operatorname{diag}(p_j)Z^{\mathrm H}`.
The implementation normalises the complete power form:

.. math::

   T=T_cZ\operatorname{diag}(p_j^{-1/2})Z^{\mathrm H},\qquad
   T^{\mathrm H}PT=I.

When directions are prescribed, the solver normalises each column to unit power.
Orthogonal integrated moments do not by themselves guarantee power orthogonality
in a general guide; any off-diagonal power terms are retained.

.. _tracking-independent-separation-theory:

Longitudinal-field families
---------------------------

Let :math:`E_w` and :math:`Z_{\rm ref}H_w` contain native longitudinal field
samples, with one column per mode in the power-whitened parent basis.
The reference impedance :math:`Z_{\rm ref}=\eta_0` scales H to the same
units as E. For a column :math:`c` of coefficients specifying a linear
combination of modes, form

.. math::

   L_E=E_w^{\mathrm H}E_w,\qquad
   L_H=Z_{\rm ref}^2H_w^{\mathrm H}H_w,\qquad M=L_E+L_H,
   \qquad L_Ec=w_E Mc.

The eigenvalue :math:`w_E` is the electric fraction of the squared longitudinal field norm, with the magnetic component scaled by the
reference impedance. The common cell-area factor cancels. Values near zero identify a subspace
with negligible longitudinal electric field; values near one identify a
subspace with negligible longitudinal magnetic field. In a uniform metallic
guide these recover TE and TM families. Intermediate values describe hybrid
longitudinal content. The HE/EH naming convention is explained in
:ref:`tracking-hybrid-conventions`.

The metric must have condition number below :math:`10^8` and maximum
eigenvalue above :math:`10^{-12}\|F\|_F^2`, where F is the full E/H frame.
Complete-link clusters of the electric fraction with whole-cluster spread at most :math:`10^{-8}`
define families in the absence of an SIBC. For an SIBC group, the tolerance is
the largest relative imaginary part of its eigenvalues,
:math:`\max_j |\operatorname{Im}\lambda_j|/\max(|\lambda_j|,10^{-300})`,
bounded below by :math:`10^{-8}` and above by :math:`10^{-3}`. This allows
weakly lossy partners to have slightly different longitudinal content.
If the longitudinal metric is singular or negligible, the parent span stays
intact. Equal scores with a usable metric leave a family that the transverse
gradient tests can still resolve.

Each family is power-whitened separately. Cross-family terms remain in the
full Hermitian power matrix; whitening the complete bank again would mix
the selected physical families. The usual mixed-vector and reconstructed
Maxwell residual checks apply to the final E/H fields.

.. _tracking-gradient-separation-theory:

Directional and total gradient separation
-----------------------------------------

For :math:`F_E=E_w` and :math:`F_H=Z_{\rm ref}H_w`, use native forward
differences :math:`D_u,D_v`, divided by their respective grid spacings:

.. math::

   K_u=\sum_{b\in\{E,H\}}(D_uF_b)^{\mathrm H}D_uF_b,
   \qquad
   K_v=\sum_{b\in\{E,H\}}(D_vF_b)^{\mathrm H}D_vF_b.

Let :math:`g_{\rm dir}` be the signed directional score and
:math:`g_{\rm tot}` the total gradient score. Within each longitudinal
family, solve :math:`(K_u-K_v)c=g_{\rm dir} Mc`.
Within each block with tied directional scores, solve
:math:`(K_u+K_v)c=g_{\rm tot}Mc`. Complete-link spectral spreads are compared to
:math:`10^{-8}` times the largest absolute total-gradient generalized eigenvalue
in the family. A tied spectrum preserves its block rather than assigning
individual identities to arbitrary eigenvectors. Subgroups are continued by
principal-angle overlap, with phase or within-block alignment at neighboring
anchors. A changing block dimension or insufficient overlap rejects the trial.

This hierarchy is not a complete set of mode identifiers. For example, the
exact circular TE21 cosine/sine pair has equal longitudinal electric fractions, zero projected directional
difference, and total gradient proportional to M. It remains one block until
symmetry resolves its B1/B2 singlets. Higher odd angular orders can similarly
remain E doublets with zero electric moments.

The gradient comparisons use the same longitudinal metric M. If M is
insignificant, singular, or ill-conditioned, the independent stage returns
the parent block without attempting either gradient eigenproblem. Equal electric fractions with a usable M instead retain a family on which both gradient tests
can operate. The hierarchy is a sequence of restricted generalised
eigenproblems, not an assumption that all three operators have a complete
common eigenbasis.

.. _tracking-reconstructed-maxwell:

Maxwell residual for a rotated or reconstructed field
-----------------------------------------------------

A rotation mixes the six field components from several solved modes.
Interpolation combines the six components from neighbouring anchors. To
test either trial field, gprMax evaluates :math:`r_{\rm M}` at the trial
frequency using its assigned :math:`n_{\rm op}`. Here the Maxwell residual
tests both transverse equations explicitly and also checks the two
longitudinal components against the discrete curls. With the scaling
defined in :ref:`tracking-anchor-residuals`, set :math:`e_w=E_w` and
:math:`h_w=-i\eta_0 H_w`. The curls predict

.. math::

   \widehat e_w &= \varepsilon_{ww}^{-1}
          (D^H_u h_v-D^H_v h_u),\\
   \widehat h_w &= \mu_{ww}^{-1}
          (D^E_u e_v-D^E_v e_u).

Here :math:`D^H` and :math:`D^E` differentiate the sampled H and E
components on their respective staggered grids. The operators :math:`\varepsilon_{ww}^{-1}` and :math:`\mu_{ww}^{-1}` are
the inverse longitudinal relative permittivity and permeability operators
on the respective samples. All operators use the test frequency.
For the longitudinal electric check, the two sides of the defect are
:math:`a=\widehat e_w`, reconstructed from the transverse magnetic field,
and :math:`b=e_w`, supplied by the trial field. The magnetic check pairs
:math:`\widehat h_w` with :math:`h_w` in the same order. For each mode
column, :math:`r_{\rm M}` is the largest of the four equation defects.
All four use the full transverse field scale :math:`s_F` shown below.
The raw-mode check used :math:`10^{-2}s_0`.

.. math::

   r_{\rm M}=\max\big\{&
      d(P h_t,\zeta e_t;s_F),\ d(Q e_t,\zeta h_t;s_F),\\
      &d(\widehat e_w,e_w;s_F),\ d(\widehat h_w,h_w;s_F)\big\},\qquad
   s_F=\max(\|e_t\|_2+\|h_t\|_2,10^{-300}).

Each comparison uses its own active rows. The transverse equations use the
retained Faraday rows and free magnetic rows, respectively. The
longitudinal comparisons use retained non-PEC electric samples and retained
non-PMC magnetic samples. The full transverse norm in the denominator
gives a meaningful scale even for a TE or TM mode with a vanishing
longitudinal component. A rotated column must pass both this test and the
reduced eigenpair test with its assigned eigenvalue.

.. _tracking-symmetry-theory:

4. Identify invariant blocks from discrete symmetry
===================================================

Discrete symmetry can separate modes that the longitudinal-field and
gradient tests leave in the same subspace. It also helps interpret the
result. A mirror parity, for example, tells the reader how the complete
field transforms under reflection. The saved closure error measures how
closely the candidate span reproduces the reflected fields.

The order of separation matters. Projection onto a gradient eigenspace
and projection onto a symmetry subspace need not commute, so the two
tests can select different bases within the same degenerate span. For
example, a symmetry that exchanges the transverse axes also exchanges
:math:`K_u` and :math:`K_v`. It reverses the sign of the directional
operator :math:`K_u-K_v` and can exchange the two gradient directions.
gprMax therefore applies :ref:`gradient separation
<tracking-gradient-separation-theory>` within each longitudinal family
first. It then tests symmetry within compatible candidate spans.

A symmetry of the sampled port acts on a candidate span through a small
matrix. Reducing these matrices together identifies blocks preserved by
every group operation. An **irreducible subspace** has no smaller nonzero
subspace with that property. A degenerate group can contain several such
blocks, including repeated copies of the same singlet or doublet.

.. _tracking-yee-group-bound:

Symmetries of the sampled port cross-section
--------------------------------------------

Consider a uniform square transverse lattice with spacing :math:`h`, with
the propagation axis held fixed. A native rotation must map grid samples
back to grid samples. In particular, its action on a shortest translation is

.. math::

   R_\theta(h,0)=h(\cos\theta,\sin\theta)\in h\mathbb Z^2.

The integer components must still have squared length one. They can only be
:math:`(\pm1,0)` or :math:`(0,\pm1)`, giving rotations by multiples of
:math:`90^\circ`. Together with the two axis mirrors and two diagonal mirrors,
these operations form **C4v**. C4v has eight operations: four rotations and
four reflections. It is different from C8v, whose fundamental rotation is
:math:`45^\circ` and which has sixteen operations.

.. figure:: ../../images_shared/mode_tracking_lattice_rotations.png
   :width: 100%
   :alt: A shortest square-lattice vector rotates onto a sample at 90 degrees but falls between samples at 60 and 45 degrees.

   A quarter turn maps the square lattice onto itself. Rotations by 60 or
   45 degrees require interpolation. The illustrated vertices are one Yee
   sublattice; the field-component transformation also maps the staggered
   sublattices and applies the vector signs.

A quarter turn exchanges the transverse E components and their staggered
locations, and likewise the H components. To preserve the complete discrete
problem it must also preserve the material tensors, wall masks, spacing,
and aperture. Unequal transverse spacings usually reduce the available
group to axis C2v or one of its subgroups. Detection tests these sampled
quantities at every solved anchor and enumerates the subgroups whose positioned
operations are common to the bank. The trial priority is described in
:ref:`tracking-symmetry-certification-after-separation`.

Symmetry uses the midpoint of the active port extent. The extent is derived
from unconstrained electric Yee samples, with physical tangential PEC walls
required at any moved face. All exterior electric samples must be clamped;
the wall constraints then also make their exterior Faraday curls zero. For
SIBC, the extent includes both retained field families and every boundary-row
address; an address outside the proposed extent retains the full window.
Unretained exterior samples can be excluded, but active air padding
and its artificial boundary remain part of the problem. The original solve
and field-array shapes are unchanged. Field actions are exact signed
permutations on the retained extent, extended by zero into inactive padding;
full-field closure and Maxwell checks still apply. This extent check does not
classify the structure as open or closed and does not threshold field amplitudes.
If the padding cannot be proved inactive, the full window is used. A closed
guide that fills its window also retains that full extent.

The detector tests individual operations and enumerates their supported
subgroups: C4v, axis or diagonal C2v, C4, C2, the four Cs mirror embeddings,
and C1. Axis-exchanging operations require equal spacing and compatible
staggered shapes. Only operations with the same affine translation in physical
coordinates are common across anchors. A single mirror fixes a line, not a
unique point along that line. C1 provides no additional basis information and
leaves independent separation and continuation in place. C4 has complex
one-dimensional characters :math:`1,-1,i,-i`; conjugate characters are not
automatically combined into a mirror-oriented doublet. Explicit automatic
polarisation still requires a certified C4v E pair with usable electric
moments, as described in :ref:`tracking-symmetry-options`.

The :ref:`group illustration <tracking-native-group-figure>` shows every
supported embedding, and the :ref:`centre illustration <tracking-port-centres-figure>`
distinguishes inactive exterior from active air padding. Both figures can be
regenerated from the repository root with
``python -m testing.eigenmode.symmetry.illustrate_native_groups``.
The generator verifies each sampled pattern with the runtime detector before
writing the SVG and PNG assets.

This bound concerns rotations and mirrors of a square **two-dimensional port
cross section**, with its normal fixed. A three-dimensional cubic lattice has
additional operations that exchange the normal with other axes. Other lattice
types have different planar symmetries: a hexagonal lattice admits 60-degree
rotations, whereas a square lattice does not [tracking-IUCr]_.

.. figure:: ../../images_shared/mode_tracking_sampled_geometries.png
   :width: 100%
   :alt: Square, hexagonal, and octagonal ideal boundaries overlaid on sampled transverse material masks.

   Ideal boundaries and material samples on square grids. The aligned square
   retains C4v, the hexagon retains C2v, and the octagon retains C4v. This
   illustration shows the longitudinal-electric sample mask; detection checks
   all relevant staggered material and wall arrays.

An ideal circular cross section has continuous rotational symmetry. A centred
staircase on a square grid can retain C4v, so some continuum doublets survive
and others split. Similarly, the two-dimensional representations of C6v
restrict to one-dimensional representations of C2v. For an octagon, the C8v
:math:`E_1` and :math:`E_3` doublets restrict to the C4v :math:`E` doublet,
whereas :math:`E_2` splits into :math:`B_1` and :math:`B_2`. The selected
C6v/C8v numerical examples in :ref:`tracking-symmetry-examples` exhibit both
retained degeneracy and splitting. Their resolved branches remain separate
under the nominal mixing tolerance.

.. _tracking-symmetry-certification-after-separation:

Choose candidate spans and symmetry groups
------------------------------------------

Within a separated family, blocks with equal absolute directionality scores
and matching total-gradient scores are candidates for symmetry certification.
gprMax tests C4v first, followed by axis C2v, diagonal C2v, C4, C2, and Cs
with each of the u, v, diagonal and antidiagonal mirrors. C1 adds no
orientation information. Each trial must preserve the discrete operators and
the candidate field span, satisfy the group relations and yield a complete
irreducible decomposition.

If the independent field separation failed its checks, a symmetry trial can
still seek longitudinal families within the retained parent span. If all
symmetry trials fail, the last validated basis carries forward. The HDF5
group ``mode_separation`` records the independent transforms, blocks, scores,
candidates and rejected trials. The subsequent symmetry results appear in
``symmetry_subspaces``.

Represent each symmetry on the candidate fields
-----------------------------------------------

For an orthogonal spatial transformation :math:`R` acting about the port
centre :math:`\mathbf c`, let :math:`\mathcal S_R` denote its action on a
sampled field. It moves the sample positions and transforms the vector
components. For E and H its actions are

.. math::

   (\mathcal S_R\mathbf E)(\mathbf x)
       =R\mathbf E(\mathbf c+R^{-1}(\mathbf x-\mathbf c)),\qquad
   (\mathcal S_R\mathbf H)(\mathbf x)
       =\det(R)R\mathbf H(\mathbf c+R^{-1}(\mathbf x-\mathbf c)).

The determinant accounts for H being an axial vector. For the u-mirror,
:math:`u\mapsto-u`, E has component signs :math:`(-,+,+)` and H has
:math:`(+,-,-)`. Thus the parity of a complete vector mode need not equal
the scalar parity of its longitudinal H plot.

For SIBC ports, each installed Ampere row must map to another installed row
under these signed field actions. The check compares retained E/H samples,
complex relative permittivity, and every magnetic circulation coefficient
divided by retained dual area (relative tolerance :math:`10^{-10}`, absolute
:math:`10^{-12}`). This includes the frequency-dependent ADE response and
clipped corner rows, so equal material names alone do not certify symmetry.

Let :math:`F` contain one column of flattened E and impedance-scaled H samples
per mode after power whitening. Applying the signed sample permutation to
each column gives :math:`\mathcal S_R F`. A least-squares solve expresses the
transformed fields in the original frame. With :math:`F^\dagger` denoting the
Moore--Penrose pseudoinverse, the representation is

.. math::

   D_R=F^\dagger\mathcal S_RF,\qquad
   \mathcal S_RF\simeq FD_R.

For each generator :math:`R`, the relative closure error is
:math:`\|\mathcal S_R F-FD_R\|_{\rm F}/\|\mathcal S_R F\|_{\rm F}`.
Closure tests whether the transformed fields can be expressed in the
candidate span. A missing symmetry partner can therefore cause a trial to
fail even in a perfectly symmetric guide. The generator matrices must
also be unitary within the dimensionless tolerance :math:`\mathrm{tol}_{\rm sym}=10^{-8}` and satisfy the group
relations. For C4v, these include :math:`D_{90}^4=I`,
:math:`D_u^2=I` and :math:`D_uD_{90}D_u=D_{90}^{-1}`.

Construct the commutant and split invariant blocks
--------------------------------------------------

The **commutant** consists of all matrices that satisfy

.. math::

   XD_R-D_RX=0\quad\text{for every supplied generator }R.

If such a matrix is Hermitian, each of its eigenspaces is invariant under every
generator. This gives a way to find the irreducible blocks using only the
small representation matrices.

Start with an orthonormal coordinate basis :math:`B` for the candidate
block. For each generator form :math:`G_R=B^{\mathrm H}D_R B`. If the
block has dimension :math:`r`, the unknown :math:`X` is an
:math:`r\times r` matrix. Stack its columns into :math:`x=\mathrm{vec}(X)`.
The equation :math:`G_RX-XG_R=0` then becomes a linear system,

.. math::

   K_R x=0,\qquad K_R=I_r\otimes G_R-G_R^{\mathsf T}\otimes I_r,\qquad
   K=\begin{bmatrix}K_{R_1}\\ \vdots\\ K_{R_m}\end{bmatrix}.

Here :math:`I_r` is the identity on the block, :math:`\otimes` denotes
the Kronecker product, and :math:`m` counts the generators. The transpose
in that product follows from column stacking, including
for complex :math:`G_R`. Compute :math:`K=U\Sigma V^{\mathrm H}` and
collect in :math:`Z` the right singular vectors with
:math:`s_j\leq \mathrm{tol}_{\rm sym}\max(1,s_{\max})`. Reshaping each column of
:math:`Z` in the same column order gives a basis for the commutant.

The identity always belongs to the commutant. If its dimension is one,
all commuting matrices are scalar multiples of the identity and the
unitary complex representation on this block is irreducible. Otherwise,
choose a Hermitian probe matrix :math:`W_{\rm probe}` in the candidate's
original modal coordinates and
project it into the commutant of the current block,

.. math::

   s=\mathrm{vec}(B^{\mathrm H}W_{\rm probe} B),\qquad
   Y=\mathrm{vec}^{-1}(ZZ^{\mathrm H}s),\qquad
   X=\tfrac12(Y+Y^{\mathrm H}).

With no neighbouring frame the probe has diagonal entries :math:`1,2,\ldots`.
When a neighbouring frame is available, express its blocks in the current
frame and orthonormalise each block to obtain :math:`Q_j`. The probe
:math:`W_{\rm probe}=\sum_j j\,Q_jQ_j^{\mathrm H}` favours a split consistent
with those blocks. If the projected probe gives no resolved split, try the
Hermitian and skew-Hermitian parts of each reshaped kernel vector
:math:`A`, using :math:`(A+A^{\mathrm H})/2` and
:math:`(A-A^{\mathrm H})/(2i)`.

Diagonalise :math:`X` and split its ordered eigenvalues at gaps larger than
:math:`\mathrm{tol}_{\rm sym}\max(1,\max_j|\lambda_j(X)|)`. For each resulting group of
eigenvectors :math:`W_j`, repeat the construction with :math:`BW_j`.
Once each block has a one-dimensional commutant, collect the resulting
bases :math:`B_j` as columns of :math:`T`. The final tests require

.. math::

   \max_{R,j}\|D_R B_j-B_j(B_j^{\mathrm H}D_R B_j)\|_2\leq10\,\mathrm{tol}_{\rm sym},
   \qquad \|T^{\mathrm H}T-I\|_2\leq \mathrm{tol}_{\rm sym}.

The first bound checks leakage out of each block. The second checks that
the blocks together still span the candidate with orthonormal columns.
A reducible span with no resolved split fails the symmetry trial.

For example, a mirror represented by :math:`\operatorname{diag}(1,-1)`
commutes with every diagonal matrix. A diagonal probe with distinct
entries therefore separates the even and odd singlets. If the guide also
has a quarter-turn that exchanges the two axes, a diagonal matrix must
have equal entries to commute with that rotation. The joint commutant
then consists of scalar matrices, so the two fields form one irreducible
C4v doublet. Its two channel directions are chosen together in the next
stage.

Read the symmetry labels
------------------------

C4v has four one-dimensional irreducible representations and one
two-dimensional representation [tracking-C4v]_. All other supported groups
have only one-dimensional irreducible representations over the complex
numbers. The table uses the labels stored by the implementation:

.. list-table:: Native irreducible subspaces
   :class: api-parameters
   :header-rows: 1
   :widths: 20 30 50

   * - Symmetry
     - Blocks
     - Consequence for a larger degenerate span
   * - C4v
     - A1, A2, B1, B2 (dimension 1); E (dimension 2)
     - Can contain several E doublets, singlets, or both. For example, six dimensions may decompose as three doublets.
   * - C2v (axis mirrors)
     - A1, A2, B1, B2 (dimension 1)
     - Simultaneous axis-mirror parity separates singlets.
   * - C2v (diagonal mirrors)
     - A1, A2, B1, B2 (dimension 1)
     - Simultaneous diagonal- and antidiagonal-mirror parity separates singlets.
   * - C4
     - A, B, E+, E- (dimension 1 over the complex numbers)
     - Quarter-turn eigenvalues are :math:`+1,-1,+i,-i`, respectively. E+ and E- are separate complex singlets, not a C4v E doublet.
   * - C2
     - A, B (dimension 1)
     - Half-turn eigenvalues :math:`+1` and :math:`-1` distinguish even and odd singlets.
   * - Cs (u, v, diagonal, or antidiagonal mirror)
     - A', A'' (dimension 1)
     - Eigenvalues :math:`+1` and :math:`-1` of the selected vector mirror distinguish even and odd singlets.
   * - C1
     - A (dimension 1)
     - Identity has eigenvalue :math:`+1` for every mode. Symmetry cannot distinguish copies, so automatic tracking retains independent separation and unresolved-block continuation.

For either C2v embedding, the mirror-parity pairs for A1, A2, B1, and B2
are :math:`(+,+),(-,-),(-,+),(+,-)`, respectively. The generator order is
u-mirror then v-mirror for axis C2v, and diagonal mirror then antidiagonal
mirror for diagonal C2v. For Cs, A' and A'' refer only to its selected mirror.
All parities describe the complete vector fields, including the axial-vector
transformation of H.

Repeated equivalent representations admit multiple choices of their copies.
Mirror parity selects partners within each C4v E doublet. Under C4v or axis
C2v, compatible equal-axis-parity singlets can subsequently be combined into
an axis-oriented source basis. Diagonal C2v, C4, C2, and Cs retain their
singlet characters and use phase continuation without that axis-selection step.
The original irreducible basis and the final source transform are both saved.

.. [tracking-IUCr] International Union of Crystallography, *Matrices, mappings,
   and crystallographic symmetry*, educational pamphlet.
   https://www.iucr.org/what-we-do/education/pamphlets/matrices-mappings-and-crystallographic-symmetry

.. [tracking-C4v] D. Senechal, *Group-Theoretical Classification of
   Superconducting States*, 2020, Tables 1 and 2 (C4v operations and characters).
   https://www.cond-mat.de/events/correl20/manuscripts/senechal.pdf

5. Orient the channels and continue them across anchors
=======================================================

For a certified doublet, transverse electric moments or mirror parity
select a pair of channel fields. Singlets retain their symmetry labels
during phase continuation. The remaining freedom in an unresolved block
is a rotation within its span.

.. _tracking-moment-orientation-theory:

Electric moments first, mirror parity second
--------------------------------------------

Within a certified C4v E doublet, form the two transverse moment columns :math:`M`
from the power-whitened fields. For :math:`M=U\Sigma V^{\mathrm H}`, try
:math:`T=VU^{\mathrm H}`. This unitary transformation preserves the identity
power matrix. Accept it when the moments are strong and independent, align
with the transverse axes, and have the expected vector parities. The smallest
moment singular value must exceed :math:`10^{-12}` times the field scale,
the moment condition number must be below :math:`10^8`, and the off-axis
and parity errors must satisfy the :math:`10^{-8}` check.

Higher-order fields often have cancelling integrated electric moments. In
that case, diagonalise the Hermitian part of the u-mirror representation
within the doublet. Its eigenvalues :math:`-1,+1` select the odd/even vector
partners. Check them with the v-mirror: their :math:`(u,v)` parities are
:math:`(-,+)` and :math:`(+,-)`. Choose deterministic reference phases;
a quarter turn relates the two zero-moment partners. Continue each channel
with a scalar phase at subsequent anchors, preserving these parities even
when the electric moments vanish or reappear.

.. _tracking-axis-selection:

Axis-sensitive selection of equal-parity partners
-------------------------------------------------

This post-symmetry step applies to C4v and axis C2v. Some degenerate singlets
have the same two axis-mirror parities. For example,
the square-guide combinations :math:`\mathrm{TE}_{20}\pm\mathrm{TE}_{02}`
belong to different rotation irreps but have identical axis-mirror parities.
An axis-oriented source basis can recover the individual fields by measuring
directional variation. This operation uses the fields, with no prescribed
mode indices or analytical templates.

Use the native gradient matrices defined in
:ref:`tracking-gradient-separation-theory`. This post-symmetry orientation
step complements the independent gradient separation: symmetry may have
expressed a directional pair as combinations of rotation irreps.
Restrict these matrices and M to singlets with matching mirror parities and
longitudinal scores agreeing within :math:`10^{-8}`. The restricted electric
matrix must also satisfy :math:`\|L_E-w_E M\|_2\le10^{-8}\lambda_{\max}(M)`;
this prevents combining distinct longitudinal families. For SIBC groups,
finite conductivity can slightly change this content between partners.
For these groups the dimensionless tolerance for both comparisons is
:math:`\mathrm{tol}_{\rm fam}=\max(10^{-8},\min(10^{-3},\max_j|\operatorname{Im}\lambda_j|/|\lambda_j|))`.
This bounded loss scale selects candidate partners; the mixed-field and
Maxwell residual limits still use ``residual_tolerance`` (default
:math:`10^{-7}`). Solve

.. math::

   (K_u-K_v)c=g_{\rm dir} Mc.

Accept the directional basis when M has condition number below
:math:`10^8` and every gap between adjacent directional scores exceeds
:math:`10^{-8}\|K_u+K_v\|_2/\lambda_{\min}(M)`. Otherwise retain the
established basis. Normalise each accepted column to unit power and verify
both vector mirror parities. Frequency continuation matches these oriented
fields by overlap and transports their phases. The existing propagation,
residual, and full-power checks remain active.

The generalised eigenvectors are orthogonal in M. Their power and measurement
matrices can still be poorly conditioned after individual column normalisation.
Before publishing a symmetry trial, form the complete electric Gram matrix
:math:`G_E` and magnetic Gram matrix :math:`G_H=G_E^{\mathrm H}` from the
power-wave fields, normalised to unit real power as in the receiving monitor.
Include all propagating channels, including those outside the selected group.
For each Gram matrix and their Hermitian average, require

.. math::

   s_{\min} > \max\left(p_{\rm mach}/10^{-3},
       s_{\max}/\kappa_{\rm lim}\right),\qquad
   \kappa_{\rm lim}=\min\left(10^{10},10^{-3}/p_{\rm mach}\right),

Here :math:`p_{\rm mach}` is the gap between 1 and the next larger representable number in the stored field precision.
The condition limit is approximately :math:`8.4\times10^3` in single precision
and :math:`10^{10}` in double precision. This uses the same singular-value
cutoff as the coefficient solver. A failed check rejects the complete trial
before any of its anchor fields or transforms are published.

Axis orientation can combine distinct irreps of a degenerate span. In HDF5,
``irreducible_basis/transform`` reconstructs the original symmetry basis;
``transform`` reconstructs the source fields. Source-block labels such as
``A2+B2`` state their symmetry content. ``axis_sensitive`` records decisions
and directional scores; it does not introduce a new user parameter.

.. _tracking-native-singlet-orientation:

Phase continuation for other native singlets
--------------------------------------------

Diagonal C2v, C4, C2, and Cs use the one-dimensional complex irreducible
blocks in the table above. At the reference anchor, choose each singlet's
phase so that its largest-magnitude component in the flattened E/H frame is
real and positive. At neighboring anchors, match blocks by field overlap
only when their symmetry labels agree, then align each singlet's scalar
phase. This preserves the certified mirror or rotation character without
requiring two axis mirrors or nonzero integrated electric moments.

Repeated copies with the same irrep label still require the independent
field comparisons and neighboring-subspace probe to distinguish them.
The label alone does not establish a unique physical identity. C4 E+ and E-
remain separate complex singlets; C1 retains independent separation and
unresolved-block continuation without a symmetry alignment trial.

If no symmetry decomposition is accepted, retain the validated longitudinal/
gradient separation. Each remaining unresolved block may undergo the
:ref:`final Procrustes continuation <tracking-unresolved-transport-theory>`,
preserving its span without asserting unique physical identities for its
individual columns. A failed independent-separation trial retains the
previously validated parent basis.

Explicit user polarisation in automatic tracking requires a certified C4v E
pair and sufficiently strong, well-conditioned rank-two electric moments at
every active anchor. Independent moments alone do not certify a pair. An E
pair with cancelling or rank-deficient moments can retain its automatic
mirror-parity orientation but cannot accept an electric-direction request.
Legacy declared pairs use the separate alignment rules in
:ref:`eigenmode-degenerate-theory`. Increasing a candidate search gap does
not relax any mixing-residual or polarisation-eligibility requirement.

All accepted transformations act identically on E and H and pass the mixed
eigen-residual, available reconstructed-field residual, power checks, and
the coefficient solver's precision budget for the complete power-wave
measurement bank.
Automatic selection tries the remaining certified subgroups after a failed
trial, then retains the fallback basis if none passes. Symmetry selection is
enabled by automatic tracking and is skipped by legacy tracking.
The HDF5 diagnostics record which basis was used at each group and anchor.

Prescribing the electric direction of a certified pair
------------------------------------------------------

Polarisation means the direction of the integrated transverse electric field,
not the direction of every local field vector:

.. math::

   \mathbf m_j(f)=\int_{\mathrm{port}}\mathbf E_{t,j}(f)\,dA.

At every anchor, the two moment columns form :math:`M`. Requested real unit
directions in the transverse plane form :math:`D`. The initial transformation
is obtained by solving a small linear system:

.. math::

   MT_0=D,\qquad
   \mathbf E'_j=\sum_i\mathbf E_i(T_0)_{ij},\qquad
   \mathbf H'_j=\sum_i\mathbf H_i(T_0)_{ij}.

Applying the same transformation to every E/H component preserves their
relative phase. For real forward powers :math:`p_j>0`, the final transform is

.. math::

   T=T_0\operatorname{diag}(p_j^{-1/2}),\qquad
   MT=D\operatorname{diag}(p_j^{-1/2}).

Thus each column has unit real power and a positive real electric moment
parallel to its requested direction; its integrated moment need not have unit
magnitude. This fixes orientation and phase consistently across ports before
interpolation.

The inferred electric-moment directions are orthogonal. The full Hermitian power matrix
is retained: for simultaneous coefficients :math:`c`, total power is
:math:`c^\dagger P c`, which can include interference terms. Continue using
multiple ``EigenmodeExcitation`` objects with ``amplitude`` and ``phase_deg``
for coherent combinations; a 90-degree relative phase drives quadrature.

Automatic tracking accepts a prescribed direction for a certified C4v E
pair. The two transverse moments must be independent and strong enough to
define a direction. Their condition number must be at most :math:`10^8`.
Each moment must exceed :math:`10^{-12}` times the sum of absolute
transverse-field samples multiplied by the transverse cell area. This
absolute test detects higher-order fields whose local contributions cancel
across the aperture. Such a pair can keep its mirror-parity orientation.

Supply one transverse axis or real transverse vector. Its partner is the
positive port normal crossed with that direction, independent of the
propagation sign. Legacy tracking applies the same direction convention
to declared pairs.

Both trackers preserve explicit direction pairs, including their signs and
valid nonorthogonal directions, with a deprecation warning. Legacy tracking
also accepts mode/group mappings. These forms will be removed in gprMax 5.0. See
:doc:`eigenmode_tracking` for migration examples. Requested
diagonal directions need not diagonalise the mirror actions; native parity is
certified before this final rotation. Maxwell residuals and complete-bank
measurement conditioning are checked again afterward. The default ``None``
retains the automatic orientation.

.. _tracking-unresolved-transport-theory:

Final transport within unresolved blocks
----------------------------------------

After both selection stages, each remaining unresolved block is transported
independently. If F contains its current full E/H columns and R its neighboring
reference columns, the SVD :math:`F^{\rm H}R=U\Sigma V^{\rm H}` gives the
unitary Procrustes transform :math:`T=UV^{\rm H}`. The transform is applied to
all E/H components of this block. A resolved singleton can change only its
phase, and this final stage cannot reassign established blocks or combine
different families. At the reference anchor, the previously selected basis
is retained. Certified symmetry-oriented channels do not undergo this fallback.

The complete final trial must again pass overlap, mixed eigen-residual,
reconstructed Maxwell, positive-power, and measurement-conditioning checks
at every active anchor. Rejection retains the earlier validated bank and
records its reason. Procrustes makes a continuous basis within an unresolved
subspace; it does not assert unique physical identities for its individual
columns. The HDF5 ``unresolved_transport`` group records block methods, final
transforms, residuals, power matrices, and rejected trials.

Unitary SVD transport between anchors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a fallback group without physical-direction or native parity constraints, let :math:`A_k=F_kT_k`
be its current power-normalised frame and :math:`A_p` the already aligned
frame at the preceding anchor along the tracking path. Solve the complex
orthogonal Procrustes problem

.. math::

   R_*=\underset{R^{\mathrm H}R=I}{\operatorname{argmin}}
          \|A_kR-A_p\|_{\mathrm F}.

Expanding the squared Frobenius norm shows that this is equivalent to
maximising :math:`\operatorname{Re}\operatorname{tr}(R^{\mathrm H}A_k^{\mathrm H}A_p)`.
For the SVD

.. math::

   A_k^{\mathrm H}A_p=U_s\Sigma_sV_s^{\mathrm H},
   \qquad R_*=U_sV_s^{\mathrm H},

update :math:`T_k\leftarrow T_kR_*` and :math:`A_k\leftarrow A_kR_*`.
The rotation is applied to all electric and magnetic field components.
It preserves unit power because :math:`R_*^{\mathrm H}IR_*=I`, and it stays
inside the same degenerate subspace. Transport starts at the retained anchor
nearest the band centre (lower frequency on a tie) and proceeds separately
toward increasing and decreasing frequencies.

This transport uses the power-normalised frames themselves; the principal
angle test above uses Euclidean-orthonormalised spans. The two SVDs answer
different questions: whether the spans match, and which allowed orientation
best continues the preceding frame. A physically specified or automatically
selected electric direction is not subsequently rotated by Procrustes
transport. C4v E doublets retain their mirror parities and continue each
channel by a scalar phase. Native singlets are matched only to compatible
symmetry labels before phase continuation.

After the final rotation, the code recomputes the mixed eigenpair residual
for each column against its own stored eigenvalue.

.. math::

   r_j = r_{\mathrm{eig}}\big((XT)_j,\lambda_j\big)
       \le r_{\mathrm{tol}},\qquad r_{\mathrm{tol}}=10^{-7}\text{ by default}.

Here the columns of :math:`X` are the raw reduced eigenvectors and :math:`T`
is the accepted basis transformation. The cutoff-safe expression for
:math:`r_{\mathrm{eig}}` is given in :ref:`tracking-anchor-residuals`.

The default ``residual_tolerance=1e-7`` applies to input eigenpairs, mixed
columns and available reconstructed-field checks. Each column retains its
own eigenvalue and propagation constant.

.. _tracking-midpoint-theory:

6. Reconstruct the modes between anchors
========================================

A unit-power field can vary rapidly even in an empty rectangular guide.
For a TE mode the wave impedance is :math:`\omega\mu/\beta`. As the
frequency approaches cutoff from above, the transverse electric field
of a one-watt wave grows as :math:`\beta^{-1/2}` and the magnetic field
decreases as :math:`\beta^{1/2}`. Averaging these fields gives a poor
estimate of their ratio. The squared propagation constant passes
smoothly through zero at an ordinary cutoff.

.. _tracking-ritz-projection:

Local Rayleigh--Ritz projection
-------------------------------

The projection takes its name from the variational work of Lord Rayleigh
[tracking-Rayleigh]_ and Walther Ritz [tracking-Ritz]_. The choice of a
trial space spanned by eigenvectors at nearby parameter values is also
known as eigenvector continuation [tracking-Frame]_. Here the parameter
is frequency. gprMax constructs a separate space for each tracked group
and each interval between two anchors.

Let :math:`X_a` and :math:`X_b` contain the native eigenvectors of a
group of :math:`m` modes at adjacent frequencies. The solver scales each
column to unit Euclidean norm and takes the left singular vectors of
:math:`[X_a\;X_b]` associated with numerically independent directions.
The resulting orthonormal matrix :math:`V` has at most :math:`2m`
columns. For a rectangular TE10 mode with a fixed transverse shape,
one column suffices. A degenerate TE11 pair in a circular guide contributes
both polarisations even when the source drives only one.

At the target frequency :math:`f`, gprMax evaluates the material and
boundary response and solves the small eigenproblem

.. math::

   (V^{\mathrm H} A(f) V)y =
       \lambda (V^{\mathrm H} B(f) V)y,\qquad x=Vy.

For the Yee solver, :math:`B=I` and :math:`\lambda=-n_{\rm op}^2`.
The vector DGTD aperture uses the :ref:`mixed FEM pencil
<dgtd-aperture-theory>` and :math:`\lambda=(\beta L)^2`. The line
aperture uses :math:`\beta^2`. The solver selects finite roots by their
proximity to the predicted spectrum and their overlap with both endpoint
spaces. It then recovers the physical propagation branch and fields.
Repeated roots admit a rotation within the eigenspace. Split roots keep
their individual propagation constants. Power normalisation follows
reconstruction. At exact lossless cutoff the field has a finite reference
scale, but the forward and backward waves coincide and neither a separate
wave coefficient nor a unit-power wave is defined.

Residual and refinement
-----------------------

Each interval is tested at its arithmetic midpoint. To check a possible
cutoff, let :math:`q_a,q_b` be the endpoint values of the squared axial
wavenumber, using the discrete axial symbol on the Yee grid. The point on
the chord closest to zero occurs at

.. math::

   s=-\frac{\operatorname{Re}\{q_a^*(q_b-q_a)\}}{|q_b-q_a|^2}.

When :math:`q_a\ne q_b` and :math:`0<s<1`, the solver also tests the
frequency corresponding to :math:`(1-s)k_a^2+s k_b^2`. Here :math:`k`
is the vacuum wavenumber, with the time difference symbol on the Yee
grid. This estimate locates a test point. The projected operator decides
whether the mode carries power there.

The residual uses the original equations on the full cross-section.
For a vector Yee port the test takes the larger of the reduced eigenpair
residual and the :ref:`four Maxwell defects <tracking-reconstructed-maxwell>`
evaluated on the reconstructed staggered fields. A small projected
residual alone would say nothing about the field outside the trial space.

For a scalar 1D port, the midpoint test combines the reduced residual
:math:`r_{\rm eig}` at :math:`\lambda=-n_{\rm op}^2` with two
reconstruction defects. Here :math:`t` runs across the line mesh,
:math:`a` is the invariant axis of the 2D model, and :math:`w` is the
propagation axis. Let
:math:`p` be the primary scalar field. The trial transverse and longitudinal
components :math:`(t_f,w_f)` and their predicted values are

.. math::

   \mathrm{TM}:\quad &p=E_a,\quad (t_f,w_f)=\eta_0(H_t,H_w),\quad
      (\widehat t_f,\widehat w_f)=
      (-n_{\rm op}\mu_t^{-1}p,\ i\mu_w^{-1}D_{\rm node\to cell}p),\\
   \mathrm{TE}:\quad &p=\eta_0 H_a,\quad (t_f,w_f)=(E_t,E_w),\quad
      (\widehat t_f,\widehat w_f)=
      (n_{\rm op}\varepsilon_t^{-1}p,\ -i\varepsilon_w^{-1}D_{\rm Ampere}p).

The scalar residual is evaluated on free scalar rows. With
:math:`s=\max(\|p\|_2+\|t_f\|_2,10^{-300})`, take the maximum of
:math:`r_{\rm eig}`, :math:`d(t_f,\widehat t_f;s)` and
:math:`d(w_f,\widehat w_f;s)`.

The port saves the largest residual over the test frequencies and tracked channels in
``mode_tracking/midpoint_residuals``, one value per final interval. NaN means
that no channel had usable references at both ends.
The ``MidpointResidualTolerance`` attribute records the in-band limit
(``3e-4`` by default). The array ``mode_tracking/midpoint_tolerances``
records the limit for each interval. An interval that overlaps any part of
the measurement band uses the in-band limit. An interval entirely below
or above the band serves the pulse tails and uses ten times that limit.
This concentrates solves where errors in the modal reference affect the
reported scattering parameters. The residual measures consistency with
the discrete equations. It does not bound the error in S11.

By default gprMax solves at flagged midpoints, rebuilds the bank and
repeats the test within the same depth, spacing and solve limits used for
ambiguous associations. With automatic anchors, it also subdivides each
initial in-band interval geometrically before testing, targeting
:math:`2(b-a)/(a+b) \leq 0.10` for consecutive frequencies :math:`a,b`,
with at most eight pieces per original interval. These primary solves
are separate from the adaptive budget. Setting ``midpoint_refinement=False``
skips that subdivision and retains the tracked anchors with a warning on
exceedance. The ``MidpointRefinementEnabled`` attribute records this choice.

The two endpoint fields can lie on opposite sides of cutoff. A change in
the propagation flag alone does not trigger another full solve. The port
evaluates the reduced problem at the actual excitation FFT and monitor DFT
frequencies within the tracked interval. A broadband drive retains a tracked
evanescent field at unit complex-power magnitude. This provides a
generalised reference for the monitor. Only a mode with positive forward
power can supply a one-watt source.

If a finite residual remains above tolerance at a refinement limit,
automatic anchors retain the tracked profiles and issue a warning.
A single centre profile could lose the propagating part of that mode.
Check the flagged intervals before interpreting scattering data. With
multiple explicit anchors, an unresolved interpolation still raises an
error. Nonfinite residuals and ambiguous mode assignments still follow
the tracking failure policy.

.. [tracking-Rayleigh] Lord Rayleigh. `On the calculation of Chladni's
   figures for a square plate <https://doi.org/10.1080/14786440808637121>`_.
   *Philosophical Magazine* **22**, 225--229 (1911).

.. [tracking-Ritz] W. Ritz. `Über eine neue Methode zur Lösung gewisser
   Variationsprobleme der mathematischen Physik
   <https://doi.org/10.1515/crll.1909.135.1>`_. *Journal für die reine
   und angewandte Mathematik* **135**, 1--61 (1909).

.. [tracking-Frame] Dillon Frame, Rongzheng He, Ilse Ipsen, Daniel Lee,
   Dean Lee and Ermal Rrapaj. `Eigenvector continuation with subspace learning
   <https://doi.org/10.1103/PhysRevLett.121.032501>`_.
   *Physical Review Letters* **121**, 032501 (2018).

7. Assess confinement and source eligibility
============================================

A finite artificial transverse window can support eigenvectors that mainly
describe the truncation box rather than the intended guide. Such a box mode
can satisfy the discrete eigenproblem accurately. Residual convergence alone
therefore cannot distinguish it from a physical guided mode. The detector
uses sensitivity to the transverse mesh/window and participation of fields
near the outer boundary as separate evidence.

The implementation reports ``artificial_boundary_or_box_suspect`` rather than
claiming a definitive spurious mode. A physical weakly confined mode can show
the same sensitivity when its evanescent tail is truncated. In particular,
large low-frequency CPW profiles can be questionable at a small aperture and
still supply usable forward-power fields. Conversely, decay along the guide
below cutoff does not imply poor transverse confinement. Complex beta alone
is never the box-mode test.

Let :math:`\beta_{\rm base}` be the propagation constant on the original
port and :math:`\beta_{\rm test}` its value after mesh refinement or window
enlargement at the same frequency. With :math:`k_0=2\pi f/c` the free-space
wavenumber, the normalised change is

.. math::

   \delta_\beta = \frac{|\beta_{\mathrm{test}}-\beta_{\mathrm{base}}|}
                            {\max(|\beta_{\mathrm{base}}|,k_0)}.

For a degenerate group it uses the mean beta and compares complete spans.
Verification fields are compared on the original window after cropping a
larger solve or averaging refined cell fields back to the original cells.
The edge fraction is the sum of :math:`|\mathbf E|^2+\eta_0^2|\mathbf H|^2`
in the outer 10% strips (at least one cell per edge), divided by that sum over
the full cross-section. This is a field-norm diagnostic, not a leakage-power
measurement. A recognised physical PEC/PMC enclosure is not penalised for
field near its wall. ``verification="fast"`` evaluates residual and edge
evidence without the refinement/window comparisons.

Physical walls and artificial edges
-----------------------------------

The enclosure test inspects the solver's PEC/PMC masks, not an eigenvalue
threshold. In a 2D cross-section, each outer edge must have the required
tangential component constraints for PEC or PMC to recognise a complete
physical enclosure. The reduced 1D solver uses the corresponding scalar
endpoint masks. A recognised enclosure requires the refined-mesh comparison
but skips larger-window comparisons and the outer-edge penalty.

A full-vector port edge coincident with a domain PMC symmetry plane counts
as a physical wall in this test. The magnetic symmetry condition permits a
nonzero tangential electric field there.

A window with a partially open perimeter requires the open-guide checks. The current edge-strip norm covers all outer strips; it does
not individually remove physical-wall strips in a partially open perimeter.
Thus an edge warning is evidence to inspect, not a resolved separation of
physical leakage and artificial truncation effects.

Refinement and larger-window comparisons
----------------------------------------

The default ``verification="fast"`` uses the original solve to assess the
equation residuals, physical enclosure and field near the window edges.
Request ``verification="full"`` to test mesh convergence or the sensitivity
of an open-guide mode to the window boundary.

With ``verification="full"``, the refined solve halves each physical transverse
spacing, expands the stored Yee constitutive arrays and PEC/PMC masks, and
rebuilds the solver operators. It retains the solve frequency, FDTD time step,
and propagation-axis spacing. This tests the represented voxel cross-section;
it does not revoxelise an original smooth circle or recover missing subvoxel
thin-sheet geometry. Surface-impedance refinement is currently unsupported
and produces unresolved verification rather than a substituted boundary model.

For open cross-sections, each transverse side is padded by
:math:`\lceil0.25N\rceil` and then :math:`\lceil0.50N\rceil` cells, where
:math:`N` is the original extent along that axis. These are per-side additions,
so the total window widths are approximately 1.5 and 2 times the originals.
Spacing is unchanged. The surrounding material and boundary data are extracted
from the actual model; no homogeneous exterior is invented. A requested
window that reaches beyond available non-PML geometry is unavailable. These
larger-window solves are also currently unavailable in domain-decomposed MPI.

Verification does not compare raw numerical mode numbers. It selects the
highest-overlap candidate after cropping a larger window to the original
cross-section or averaging refined cell fields back to the original cells.
For a degenerate group it compares equal-rank candidate spans, using
orthonormal bases and the smallest squared principal overlap. A missing
matching span leaves the comparison unresolved. The chosen candidate or group
must meet all of the following defaults:

* eigenpair and reconstructed-field residual at most ``residual_tolerance`` (default ``1e-7``);
* normalised beta drift at most ``1e-3``;
* squared field/subspace overlap at least ``0.999``;
* for a padded window, its own outer-edge field-norm fraction at most ``1e-3``.

In addition, a non-enclosed primary profile must have outer-edge fraction at
most ``1e-3`` to receive the complete ``bound`` classification. Mesh sensitivity
alone records insufficient convergence evidence; it does not identify a box
mode. Failed padding comparisons or appreciable outer-edge fields supply
the boundary-sensitivity evidence used for artifact suspicion.

Classification decisions
------------------------

Full verification expects one successful comparison for a recognised physical
enclosure and three for an open cross-section. Here "complete" means all
required comparisons could be evaluated, even if some failed their thresholds.
The diagnostic decision is independent of the primary numerical-validity and
power masks:

In the table, **Flagged** corresponds to the saved value
``artificial_boundary_or_box_suspect``. It indicates that an artificial
boundary may have influenced the mode.

.. list-table:: Confinement and artifact states
   :class: api-parameters
   :header-rows: 1
   :widths: 50 20 30

   * - Evidence
     - Confinement
     - Artifact suspicion
   * - Full checks complete and pass; primary edge test passes or enclosure is physical.
     - ``bound``
     - ``none``
   * - Full checks complete but a padding comparison fails or an artificial-edge profile exceeds the norm threshold.
     - ``unbound_suspect``
     - Flagged
   * - Full checks complete but only the mesh comparison fails, without boundary evidence.
     - ``unresolved``
     - ``none``
   * - Full checks incomplete: unavailable geometry/refinement, failed verification solve or comparison, or exhausted budget.
     - ``unresolved``
     - ``unresolved``
   * - Fast checks: physical enclosure recognised or primary edge fraction passes.
     - ``bound``
     - ``none``
   * - Fast checks: no recognised enclosure and primary edge fraction fails.
     - ``unbound_suspect``
     - Flagged

The fast path uses residual and enclosure/edge evidence only. Its ``bound``
label does not imply that mesh or window stability was verified. Even a full
``bound`` result is evidence at the tested resolutions and windows, not a
proof of continuum convergence or absence of radiation.

Verification is limited by the additional-solve budget shared with adaptive
tracking. Exhausting it leaves required primary anchors intact. Reasons such
as ``insufficient_non_pml_exterior_geometry``,
``mpi_padding_verification_unavailable``, or
``verification_solve_budget_exhausted`` identify incomplete evidence. A failed
verification eigensolve leaves the primary profile unresolved; it does not
retroactively make a numerically valid primary eigensolve fail.

Decide which profiles can drive the port
----------------------------------------

Numerical validity determines whether usable fields exist. Tracking confidence
determines whether anchors may be connected. Propagation and forward power
determine injection eligibility; generalised below-cutoff receiver references
retain their existing restrictions. Confinement and artifact suspicion are
advisory: a numerically valid, confidently tracked forward-power profile stays
eligible even when unbound or box-like behaviour is suspected. Such warnings
alone do not trim anchors, break interpolation, renumber modes, or trigger
fallback. Failed primary residuals, nonfinite fields, singular reconstruction,
and rank loss remain disqualifying.

The coordinator aggregates confinement warnings for each port and public mode,
listing the states, reasons, and minimum-to-maximum affected frequency range.
This summary can span intervening frequencies with no warning; inspect the
per-anchor records for individual statuses. The message states that usable
profiles remain in use and that injection or S-parameter accuracy may be
reduced. No recommendation warning is emitted merely for selecting legacy
tracking.

.. _tracking-hdf5-theory:

Saved tracking diagnostics and indexing
=======================================

Sources, receivers, cached studies, matched guides and plots use the
same resolved fields. Geometry-only runs can export them without time
stepping. See :ref:`tracking-hdf5-results` for the port paths in each
file type and :ref:`eigenmode-results` for the measurement masks.
Diagnostic markers distinguish questionable retained profiles from
missing or invalid ones. They leave the anchor masks unchanged.

The following conventions apply to automatic tracking. The
``SchemaVersion`` attribute on the ``mode_tracking`` group is 1.
The ``schema_version`` attribute at the root of a native modal field
export is 2 and describes the file as a whole.

* Attributes identify the tracking and verification policies, reference
  anchor, verification solve count and detected groups. ``SourceRevision``
  identifies the reference revision of ``fdfd_mode_tracking`` used by
  gprMax. Record the gprMax version and source commit separately to
  reproduce a run.
* ``candidate_indices`` records zero-based solver slots after subspace
  recovery and assignment to tracked labels; public mode labels remain one-based.
  Hidden partners can appear in the internal mapping without becoming public
  measurement channels. When recovery occurred, ``subspace_recovery`` stores
  its original candidate/reference indices, transforms, residuals, overlap,
  and field-residual bound. Its record numbers start at zero.
* ``tracking_overlaps`` contains one row per anchor. At the zero-based
  ``ReferenceAnchorIndex`` the tracker sets every overlap to one.
  Each other row measures the match to the adjacent anchor closer to
  the reference. Check ``eigenpair_residuals``, ``field_residuals``,
  ``combined_residuals`` and ``numerical_valid`` for the solve itself.
* ``requested_frequencies`` lists the initial solver frequencies, including
  any initial passband subdivision. ``adaptive_frequencies`` lists later
  additions. Index the rows of the final tracking arrays using
  ``CandidateAnchorFrequencies`` in the simulation port attributes or
  ``frequencies`` in the native port export. The ``unresolved_interval_*``
  datasets record remaining gaps in branch identification.
* ``anchor_quality`` records public mode/frequency rows with residuals,
  edge fraction, numerical validity, confinement, artifact suspicion, and
  reason strings. Detailed per-comparison candidate, overlap, beta-drift, and
  pass/fail records are held in the runtime diagnostics; schema 1 does not
  serialise those individual verification records.
* The separate ``degenerate_groups`` hierarchy stores orientation, reference
  anchor, transforms, power matrices, residuals, overlaps, retained flags, and
  physical directions/moments when available. Its transformation convention
  is ``aligned fields = raw fields @ transform``.

The stage diagnostics are siblings of ``mode_tracking`` under the port
group; the :ref:`user guide <tracking-hdf5-results>` identifies
the simulation and native-field-export root paths. ``mode_separation``,
``symmetry_subspaces``, ``unresolved_transport``, ``polarization_subspaces``,
and ``degenerate_groups`` number their records from one. Their ``anchorN``
suffix is a zero-based index into the candidate/solve anchor array, not
the measurement-frequency array. Use the per-record mode-label attributes
to map columns; a diagnostic record number is not a mode label.

The ``Method`` attribute of ``mode_separation`` stores the identifier
``longitudinal_directional_total_gradient_v1``. Read ``RejectedTrials``
and each anchor's ``Selection`` as JSON. The selection records
longitudinal ``scores``, ``applied``, and ``reason``; gradient records with
``difference_scores``, ``sum_scores``, and split flags; and zero-based
``candidates`` column lists in the separated parent basis. The group
``Blocks`` attribute instead uses one-based public/internal mode labels.
Each successful anchor also stores ``transform``, ``residual``, ``power``,
and ``field_residual`` datasets.

``symmetry_detection`` stores ``Detected`` and JSON ``Details`` attributes.
``Details`` includes per-anchor geometry tests and each parent's applied
choice and failed attempts. Method ``native_yee_positioned_subgroups_v2``
also records the group ``embedding``, per-anchor cell-edge ``bounds``,
``centre_cells`` and ``window_centre_cells``, the physical ``centre`` in metres,
and each generator's affine translation in ``positioned_operations``. Direct
solvers default to a zero window origin; simulation ports record their global
transverse origin. ``Detected`` uses the group name (for example ``cs``), while
candidate and applied keys retain the embedding (for example ``cs_u``).
``bank_reasons`` explains rejections caused by different physical rotation
centres or mirror lines across otherwise individually symmetric anchors.
Successful ``symmetry_subspaces`` records name
their ``Symmetry`` and source-block ``Irreps`` and retain the original
``irreducible_basis`` separately. Per-anchor ``orientation`` records describe
moment/parity orientation for C4v and axis C2v. Diagonal C2v, C4, C2, and Cs
instead store their singlet characters and phase-aligned transforms without
an ``orientation`` subgroup. ``axis_sensitive`` is present only when the
C4v/axis-C2v post-symmetry step has records to report. ``unresolved_transport`` stores
``BlockMethods`` (``procrustes`` or ``phase``), parent labels, blocks,
per-anchor transforms and validation data, and JSON ``RejectedTrials``.
``mode_separation`` and ``unresolved_transport`` can contain only rejection
records when no trial succeeded.

``polarization_subspaces`` contains ``requested_directions`` and local
pair transforms with convention
``final pair fields = symmetry-aligned pair fields @ transform``. The
final cumulative transform is stored in ``degenerate_groups``. Separation
and symmetry records describe earlier stages; do not multiply their saved
transforms together as if they were a chain of incremental rotations.
Native exported ``fields`` already use the final tracked basis.

Older output files without these groups remain readable. Existing
``anchor_mode_valid``, ``anchor_mode_reference_valid``, and measurement power
masks continue to control how results may be used; a quality label does not
replace them.

.. _tracking-dataset-reference:

Tracking datasets by stage
--------------------------

Paths in the table are relative to the port group. For port 1 this is
``/eigenmode_ports/port1`` in a main-grid run and ``/ports/1`` in a native
field export.

.. list-table:: Saved tracking results and how to use them
   :class: api-parameters
   :header-rows: 1
   :widths: 28 35 37

   * - Group or dataset
     - What it records
     - What to look for
   * - ``mode_tracking``
     - Anchor matching, overlaps, numerical residuals, and requested/adaptive frequencies.
     - Use ``numerical_valid`` and residuals to assess solved fields. Check ``unresolved_interval_*`` for intervals whose mode assignment remains uncertain.
   * - ``mode_tracking/midpoint_residuals``
     - Maximum staggered Maxwell residual across eligible channels in each interval between final anchors.
     - Compare with ``mode_tracking/midpoint_tolerances`` element by element. NaN marks an untested interval. See :ref:`tracking-midpoint-theory`.
   * - ``mode_tracking/anchor_quality``
     - Mode/frequency rows with confinement, artifact, edge-fraction, validity, and reason fields.
     - Inspect ``confinement``, ``artifact``, and ``reasons`` for aperture or box-mode warnings, even when the numerical solve is valid.
   * - ``mode_tracking/subspace_recovery``
     - Candidate indices and transforms used to recover persistent groups at crossings, when needed.
     - Explains how a group was recovered from a larger solver cluster. Each record's ``candidate_indices`` identifies the original zero-based solver slots used in that recovery.
   * - ``mode_separation``
     - The pre-symmetry TE/TM, Ku-Kv, and Ku+Kv decisions. Each numbered group has ``ParentModes`` and ``Blocks`` attributes; each ``anchorN`` has a ``Selection`` attribute.
     - Decode ``Selection`` as JSON to inspect longitudinal scores, gradient scores, and symmetry candidates. Root attribute ``RejectedTrials`` records unsuccessful trials.
   * - ``symmetry_detection``
     - Geometry/boundary detection and the applied choice or rejected trials for each parent group, in attributes including ``Detected`` and JSON ``Details``.
     - Inspect ``Details`` for the group embedding, active bounds and centres, and ``bank_reasons`` for incompatible operation positions across anchors. Check the per-group applied result and ``symmetry_subspaces`` for successful field certification; ``c1`` supplies no additional symmetry separation.
   * - ``symmetry_subspaces``
     - Certified blocks, group/irrep labels, transforms, residuals, and applicable orientation records before explicit user polarisation.
     - ``Symmetry``, ``Irreps``, and ``Generators`` identify singlets and C4v E doublets. ``orientation`` describes C4v/axis-C2v moment/parity selection and is absent for the other native groups. ``irreducible_basis`` stores the symmetry basis; ``axis_sensitive`` records any subsequent axis-selection decisions.
   * - ``unresolved_transport``
     - Final alignment of unresolved blocks, with ``Blocks``, ``BlockMethods``, per-anchor transforms, and rejected trials.
     - ``procrustes`` means a block was continued smoothly; it does not certify a unique identity for every member. ``phase`` means only a singleton phase was aligned.
   * - ``polarization_subspaces``
     - Requested directions and accepted pairwise transforms, moment conditioning, and channel overlaps.
     - Present for accepted explicit automatic polarisation. These transforms act on the certified pair basis.
   * - ``degenerate_groups``
     - Parent groups, final orientation, per-anchor transforms, power matrices, residuals, active/retained flags, and available directions/moments.
     - These are the final parent transforms, including later orientation choices: ``aligned fields = raw fields @ transform``.

Check the eligibility mask for the intended measurement.
``anchor_mode_valid`` marks the one-watt bank, ``anchor_mode_reference_valid``
identifies usable references and ``anchor_mode_propagating`` identifies
propagating waves. Check ``anchor_balanced_power`` for power normalisation.
An evanescent reference can be valid even though it carries no real power
in a lossless guide. Confinement warnings are recorded separately.

Legacy phase tracking
=====================

With ``tracking="legacy"`` an isolated mode keeps its position in
the eigenvalue ordering. Its phase can still jump between two solves.
The overlap below aligns consecutive fields. For declared groups see
:ref:`eigenmode-degenerate-theory`. For migration settings see
:ref:`eigenmode-tracking-settings`.

For solve frequencies :math:`f_k`, gprMax obtains fields
:math:`(\mathbf{E}_k,\mathbf{H}_k)` and effective indices :math:`n_k`.
Adjacent eigenvectors can carry unrelated arbitrary phases, so their complex
overlap is evaluated as

.. math::

   O_{k-1,k}=
   \frac{
     \langle\mathbf{E}_{k-1},\mathbf{E}_k\rangle
     +\langle\eta_0\mathbf{H}_{k-1},
              \eta_0\mathbf{H}_k\rangle
   }{
     \| (\mathbf{E}_{k-1},\eta_0\mathbf{H}_{k-1}) \|
     \| (\mathbf{E}_k,\eta_0\mathbf{H}_k) \|
   }.

Anchor ``k`` is multiplied by
``exp(-j*arg(O[k-1,k]))``. This makes interpolation follow a continuous phase
choice instead of blending arbitrary eigenvector phases. If
``abs(O) < 0.9``, gprMax warns that the mode may have crossed cut-off, become
degenerate, changed ordering, or been sampled too sparsely. If
``abs(O) < 0.6``, the ambiguity is too large for ordinary interpolation.
Multiple explicit anchors stop with an error. With automatic anchors, an
outer-guard failure trims the affected port/mode spectral tail; an in-band
failure selects the band-centre single-frequency basis only for that port and
mode. The candidate frequency list itself remains common.

Phase tracking is evaluated before the forward-power filter so that a solved
non-propagating candidate can still diagnose and represent branch continuity.
The forward-power filter produces the one-watt source/power mask, while every
successfully tracked retained candidate produces the monitor-reference mask.
A centre-only tracking fallback collapses both masks so that a rejected mode
cannot re-enter monitor interpolation. With legacy tracking, non-propagating references
remain confined to the monitor.

Residual tolerance in earlier releases
--------------------------------------

Release 4.0.1 used a general tolerance of ``1e-8`` and a fixed ``1e-9``
limit for mixed eigenvectors. The current ``1e-7`` default also applies to
legacy degenerate groups. Setting
``EigenmodeTrackingConfig(residual_tolerance=1e-9)`` restores the earlier
mixed-vector limit and applies it to the other anchor residuals as well.

Validation and reproducibility
==============================

The checks address three different questions. Regression tests
exercise the implementation. Controlled crossings test how the tracker
associates modes when their order changes. The :ref:`analytical
comparisons <eigenmode_tracking_validation_catalog>` test fields and
propagation constants against independent solutions.

Use a source checkout for the following commands. From its root, run
the configuration, tracking, plotting and integration checks.

.. code-block:: console

   python -m pytest tests/eigenmode/tracking/test_eigenmode_degenerate.py tests/eigenmode/tracking/test_eigenmode_degenerate_integration.py tests/eigenmode/ports/test_eigenmode_config.py

For the tracking and two-port tutorial checks, run the following.

.. code-block:: console

   python -m pytest tests/eigenmode/tracking/test_eigenmode_auto_tracking.py tests/eigenmode/tracking/test_eigenmode_tracking_examples.py

Use ``testing/eigenmode/ports/degenerate_eigenmode_ports.py`` for its executable
circular-guide validation model. For source and propagation checks, see
``tests/fdfd_eigenmode_solver`` and ``testing/eigenmode/ports``.
The recorded CPU run excluded accelerator tests and skipped cases
requiring MPI or parallel HDF5.

For SIBC-backed guides, the boundary, PMC, PML-profile, and long-run evidence
belongs to :doc:`impedance_surfaces_theory`. Output layouts and modal
diagnostics are described in :doc:`output`.

Tests of association and crossing recovery
------------------------------------------

The controlled algebraic checks in
``python -m testing.eigenmode.subspaces.persistent_mode_groups --output results.json``
cover a pair crossed by one mode, two crossing pairs, a resolved crossing
inside the broad candidate gap, a four-dimensional degeneracy, and safe
recovery at a fully mixed exact crossing. These tests isolate branch association. Use the analytical
comparisons to assess the fields and the driven models to assess scattering.

The regression suite also checks subgroup projectors at inter-group rotations
of 10, 15, and 20 degrees, where assignment can succeed despite mixed fields.
For evolving subspaces, halving the anchor spacing halves the historical
projection error in the controlled crossing cases.

For broader checks and tracked-branch plots, run
``python -m testing.eigenmode.subspaces.expanded_mode_tracking --output results/tracking``.
This adds multiple simultaneous and repeated crossings, higher-dimensional
groups, resolved splitting, complex eigenvalues with nonorthogonal fields,
and avoided crossings under randomised bases and different reference anchors.
It also solves full-vector Yee-grid FDFD square-guide material sweeps, with and
without dielectric loss, in which a degenerate TE pair crosses a TM mode,
a square-guide crossing between the TE20/TE02 and TM12/TM21 degenerate pairs,
and an anisotropic rectangular-guide frequency sweep. Independent discrete
dispersion formulas check the square-guide modes and the rectangular-guide
fundamentals. The material sweeps are independent constitutive models at
20 GHz, not time-domain simulations of a causal dispersive material. Exact
coincidences include deliberately rotated eigensolver bases to exercise
whole-cluster recovery.

``python -m testing.eigenmode.subspaces.general_subspace_tracking --output results/subspaces``
adds a square metallic-guide pair crossing, an inhomogeneous anisotropic
dielectric-loaded square PEC guide with crossing hybrid doublets, a square
dielectric core in air inside a finite port window, and a persistent metallic
fourfold control. It checks final E/H Maxwell residuals, group continuity,
per-group power whitening, and the full power matrix, and plots tracked spans
and individual fields. These checks validate FDFD tracking and source-basis
construction; they do not run a time-domain scattering experiment.

.. _eigenmode_tracking_validation_catalog:

Analytical validation
---------------------

The galleries in ``testing/validation/eigenmode_tracking/`` cover
``degenerate_subspace`` and ``branch_crossing``.
Each compares tracked FDFD modal profiles and propagation constants with an
independent continuum solution. Additional dated audits test higher orders,
repeated irreps, and raw-basis invariance. These are undriven eigenproblems.

Profiles show phase-aligned, separately normalised longitudinal fields.
The quantitative comparison uses all six components, with magnetic fields
scaled by the free-space impedance. For a degenerate analytical space,
the score is the squared projection onto its orthonormal span. Analytical
orientation is fitted within that space for display; numerical fields and
propagation constants are unchanged. A high subspace score does not claim a
unique individual orientation. Staircase-split cylindrical modes are also
compared with their complete smooth analytical pair. A square Cartesian
mesh retains C4v rather than continuous rotational symmetry, so not every
cylindrical pair remains numerically degenerate.

.. _tracking-circular-avoided-crossing:

Higher-order modes and repeated symmetry representations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The 24 October 2026 audit covered twelve 60-channel banks at 79–81 GHz.
It tested square and circular PEC, copper and dielectric guides on two meshes.
Random complex changes of basis within exact eigenspaces recovered the same
numerical channels. Controlled crossings between repeated C4v E copies also
preserved the resolved families, including an exact TE14/TE41--TM23/TM32
coincidence. This is evidence for the tested banks and crossings, rather than
a guarantee that these operators uniquely resolve every eigenspace.

Smooth-circle identities can differ from these valid discrete eigenmodes.
For the circular dielectric guide, EH11/HE31 individual squared full-vector
overlaps improve from about 0.746 to 0.968 and 0.986 on 40-, 64-, and 96-cell
meshes. These channels occur at ranks 7--10 in the audited 40 GHz bank.
At the TE03/HE42 same-A2 interaction near 36.742 GHz, the C4v staircase
eigenbranches undergo an avoided crossing and exchange analytical character.
Forcing pure analytical identities there violates the Maxwell residual
tolerance. Tracking therefore retains the valid numerical branches;
electric-moment polarisation within a certified E pair does not undo this
interaction between distinct eigenvalues.

:download:`Detailed higher-order and analytical-identity assessment
<../../testing/validation/higher_identity_20261024/assessment.rst>` and
:download:`archived CPU, CUDA and OpenCL verification
<../../testing/validation/tracking_release_20261024/verification.json>`
record the scope of that validation. The targeted regression selection
passed 684 tests, excluding separate gallery regeneration runs.
Those device tests covered CUDA and OpenCL. See :ref:`eigenmode-port-cuda`
for the current aperture solver options.

Degenerate subspace
^^^^^^^^^^^^^^^^^^^

The cases are a C2v 2:1 rectangular PEC guide, a C4v square PEC guide,
a cylindrical PEC guide, and an open dielectric cylinder. The PEC runs
retain their original dates and source hashes. Compact figures were
regenerated from their original field archives; this is not a new PEC
simulation. The open dielectric cylinder is a new full-vector comparison.

For a vacuum-filled rectangular or square guide, let :math:`a,b` be the
bore widths along :math:`x,y` and :math:`m,n` the respective transverse
mode indices. The cutoff wavenumber :math:`k_c` determines the longitudinal
propagation constant :math:`\beta` through

.. math::

   k_c^2=(m\pi/a)^2+(n\pi/b)^2, \qquad \beta=\sqrt{k_0^2-k_c^2}.

TE fields have :math:`H_z\propto\cos(m\pi x/a)\cos(n\pi y/b)`; TM fields have
:math:`E_z\propto\sin(m\pi x/a)\sin(n\pi y/b)`. The cylindrical PEC reference
uses the Bessel function :math:`J_m(k_c r)`, where :math:`m` is the
azimuthal order, :math:`r` is distance from the axis, and :math:`a` now
denotes the bore radius. A prime denotes differentiation with respect to
the function's argument. The boundary selects TE roots of :math:`J'_m(k_c a)=0` and TM roots of
:math:`J_m(k_c a)=0`. The comparison plots include every reported channel;
the compact field pages show the first sixteen channels.

.. list-table:: Cases and fine meshes
   :class: api-parameters
   :header-rows: 1
   :widths: 30 35 35

   * - Case
     - Geometry
     - Meshes
   * - C2v rectangular PEC
     - 20 × 10 mm; 35 reported channels
     - 64 × 32 and 96 × 48
   * - C4v square PEC
     - 20 × 20 mm; 18 reported channels
     - 64 × 64 and 96 × 96
   * - Cylindrical PEC
     - Radius 10 mm; 21 reported channels
     - 96 × 96 and 192 × 192; 24 mm window
   * - Open dielectric cylinder
     - Radius 10 mm; core εr = 4, air cladding; 16 channels
     - 192 × 192 and 256 × 256; 60 mm window

For the open dielectric cylinder, the exact reference matches all four
tangential components at core radius :math:`a`. Here :math:`\epsilon_c`
and :math:`\epsilon_s` are the core and cladding relative permittivities.
The dimensionless numbers :math:`u` and :math:`w` describe transverse
oscillation in the core and decay in the cladding, respectively.
:math:`K_m` is the decaying modified Bessel function. Longitudinal fields use
:math:`J_m(ur/a)` inside and :math:`K_m(wr/a)` outside, with
:math:`u^2=a^2(\epsilon_c k_0^2-\beta^2)` and
:math:`w^2=a^2(\beta^2-\epsilon_s k_0^2)`. For hybrid modes,

.. math::

   \left[\frac{J'_m(u)}{uJ_m(u)}+\frac{K'_m(w)}{wK_m(w)}\right]
   \left[\frac{\epsilon_c J'_m(u)}{uJ_m(u)}+
   \frac{\epsilon_s K'_m(w)}{wK_m(w)}\right]
   =m^2\frac{\beta^2}{k_0^2}\left(\frac{1}{u^2}+\frac{1}{w^2}\right)^2.

The m = 0 TE and TM roots come from the first and second factors. This is a
full-vector solution; see the independent
`step-index vector-mode derivation <https://jayggg.github.io/fibermode/1_4_stepindex_vector.html>`_.
Hybrid labels give azimuthal order and characteristic-root order without
claiming an unverified HE/EH family assignment. Numerical cladding is
truncated by a distant PEC square; a larger-window check uses unchanged
spacing. Only guided modes above the air light line enter the comparison.

On the 256 × 256 mesh, minimum analytical-subspace overlap is 0.999398 and
maximum relative β error is 0.0181% over 39, 40, and 41 GHz. The 192 × 192
values are 0.993611 and 0.0276%. The retained smooth-cylinder PEC comparison
has a 0.90% maximum β error on its finer mesh; it is a different boundary
problem and includes higher modes with staircase sensitivity.

.. include:: ../../testing/validation/eigenmode_tracking/degenerate_subspace/gallery.rst

Branch crossing
^^^^^^^^^^^^^^^

A 20-mm square PEC bore is uniformly filled with
:math:`\operatorname{diag}(2,2,\epsilon_z)`. At 20 GHz the sweep varies
:math:`\epsilon_z` from 2.3 to 2.7. This is a material-parameter sweep, not a
causal dispersive frequency sweep. Independent continuum dispersion is

.. math::

   \beta_{\mathrm{TE},mn}^2=\epsilon_t k_0^2-k_{c,mn}^2, \qquad
   \beta_{\mathrm{TM},mn}^2=\epsilon_t k_0^2-
   \frac{\epsilon_t}{\epsilon_z}k_{c,mn}^2.

The persistent TE20/TE02 and TM12/TM21 doublets cross at
:math:`\epsilon_z=2.5`. Tracking keeps two doublets through the coincidence
and preserves their identities after raw eigenvalue ranks exchange. The
exact continuum crossing and displaced finite-difference crossing are
recorded separately. At each mesh's exact numerical coincidence, all four
input modes are deliberately mixed by a seeded complex unitary matrix;
the tracker must recover the two persistent pairs. Fine-mesh maximum relative β error is 0.00697%, and
minimum full-vector pair overlap is 0.999999992.

.. include:: ../../testing/validation/eigenmode_tracking/branch_crossing/gallery.rst

Reproduce the analytical checks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run from the repository root, using fresh output directories::

   python -m testing.validation.eigenmode_tracking.degenerate_subspace.validate_dielectric_cylinder --output results/cylindrical_dielectric --scratch results/cylindrical_dielectric_raw
   python -m testing.validation.eigenmode_tracking.branch_crossing.square_anisotropic_bore --output results/square_anisotropic_bore

Reproduce the three PEC analytical comparisons with::

   python -m testing.validation.eigenmode_tracking.degenerate_subspace.validate_pec_guides --output results/pec_guides --scratch results/pec_guides_raw

``plot_pec_comparison.py`` renders compact comparisons from a JSON report
and its original field archive. Numerical regression fixtures remain under
``testing/eigenmode``; they are not additional validation galleries.
Check the independent analytical fields and related tracking code with::

   python -m pytest tests/eigenmode/tracking/test_tracking_analytical_references.py tests/eigenmode/tracking/test_eigenmode_expanded_validation.py tests/eigenmode/ports/test_waveguide_modal_profiles.py tests/eigenmode/ports/test_cylindrical_modal_profiles.py
