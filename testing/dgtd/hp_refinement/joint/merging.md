# How much area should a higher order element replace?

For a smooth wave with P4 edges of 0.30 wavelengths, a useful **P5 target
was 2.1–2.3 times the P4 area** on a TITAN RTX. The measured crossover was
about 1.67 in both air and soil. The tighter of two plane-wave error checks
allowed about 2.42. These numbers depend on the starting resolution, cell
shape, local time step and implementation.

![Uniform timing ratios and a four-triangle P5 patch placed inside an existing P4 boundary](results/merging.png)

## A rule for a given patch

Let a fixed patch of dimension $d$ use cells of degree $p$ and representative
length $h$. A new mesh of degree $P>p$ and length $H$ replaces $N$ old cells
per new cell on average. For similar simplices, $N=(H/h)^d$. On a real
remesh use the cell counts over the **same physical patch**. The median areas
of different degree classes in a graded mesh are only a diagnostic.

**Accuracy sets an upper bound.** Assume a smooth wave with wavenumber $k$
and local error model $E_p(z)\simeq a_p z^{p+1}$ for $z=kh$. Requiring
$E_P(kH)\le E_p(kh)$ gives

$$
N_{\rm err}\simeq\left[\frac{a_p}{a_P (kh)^{P-p}}\right]^{d/(P+1)}.
$$

This compares approximations to the error, so a small field residual alone
cannot establish an accuracy guarantee. With a measured monotone error
curve use $N_{\rm err}=[E_P^{-1}(E_p(z))/z]^d$ on its resolved branch.
For a general smooth field the analogous comparison of interpolation bounds
$C_p h^{p+1}|u|_{H^{p+1}(\Omega)}$ over the fixed patch replaces
$a_p/(a_P(kh)^{P-p})$ by
$C_p|u|_{H^{p+1}}/(C_P h^{P-p}|u|_{H^{P+1}})$ when the denominator is positive.
In practice also cap $H$ by pilot support, geometry, grading, the local
wavelength check and the configured size factor. In the smooth interior
of this example the wavelength check is $H\le P\lambda/10$.

**The clock restricts feasible shapes.** Keep the accepted mesh-only
integration tick $\delta$ and synchronization interval $L\delta$.
For a cell with stability limit $D$, the maximum dyadic stride is
$2^{\lfloor\log_2\min(L,D/\delta)\rfloor}$ if $D\ge\delta$.
Reject the candidate if any cell fails the fine-tick check after legal
degree changes. Source binding may require a smaller stride.

For affine triangles the [operator](../../../../gprMax/dgtd/operator2d.py)
uses $D=C/(v n_p/\rho+\text{loss rates})$, with inradius $\rho$,
wave speed $v$ and $n_p=(p+1)(p+2)/2$. For similar cells of the same
material, preserving the *unrounded* stability limit from P4 to P5
requires an area ratio of $(21/15)^2=1.96$. Rounding to LTS tiers can
leave the stride unchanged at a smaller ratio. In 3D use the actual
[tetrahedral limit](../../../../gprMax/dgtd/operator.py) with wave term
$v(p+1)^2/(2\rho)$ and include the integrator and material restrictions.

**Cost sets a lower bound.** For equal numbers of unknowns on simplices
the ratio would be $\binom{P+d}{d}/\binom{p+d}{d}$. This gives just 1.40
for P4 to P5 on triangles. It omits operator work, mixed-order faces and
the local schedule. If $u_p$ is per-tick work and $v_p$ the extra work on
an active tick, the cost per cell per sync interval is
$C_p=L(u_p+v_p/s_p)$ at stride $s_p$. In a patch with $m$ new cells and
$K$ sync intervals, charge incremental interface work $B$ per interval
and extra setup time $\Delta S$ once. Requiring
$KmNC_p>K(mC_P+B)+\Delta S$ gives

$$
\boxed{N>\frac{C_P}{C_p}+\frac{B+\Delta S/K}{m C_p}.}
$$

All costs must use the same units. Omit $B$ if full-operator timings
already include the boundary work. If only active updates matter and
overheads are negligible the threshold simplifies to
$(v_P/v_p)(s_p/s_P)$. Compare feasible size and stride pairs and choose
the lowest total cost. Within one tier, if cost per cell is constant,
the largest feasible replacement saves the most. Large contiguous
regions reduce the number of boundary edges per cell. A single high
degree can still be necessary for an unusually long edge.

## Uniform regions

[The continuous-in-time calculation](smooth.py) forms the numerical
plane-wave operator from the central two triangles of a 3 × 3 equilateral
lattice of rhombi. It applies Bloch phases to neighbouring blocks and
compares the closest eigenvalue with the exact positive-frequency branch.
A second test computes the relative L² error of projecting the plane wave
onto the triangle polynomial basis using weighted QR. Each takes the worst
of 13 directions from 0° to 30°. The [computed limits](results/wave_limits.csv)
use unit wave speed and no losses. At P4 with $h=0.30\lambda$, P5 matches
the projection error at $0.46644\lambda$ and the complex rate error at
$0.47963\lambda$. The area ratios are 2.42 and 2.56 respectively.

The [stepper measurements](results/uniform.csv) use a fixed 0.276855 ps
tick, eight ticks per synchronization interval and real LTS-AB3 updates
on uniform triangular meshes. For the P4 to P5 sweep, each rhombus side
is 12 material wavelengths at 0.9 GHz. The P4 reference has 3,200 triangles.
At P5 with 1,458 triangles (area ratio 2.195), the median paired saving
was 24.0% in soil and 23.3% in air. At 1,352 triangles (2.367) it was
27.8% and 27.2%. These runs all used stride four.

The table gives median **milliseconds per sync interval** in soil.
Each row spans a fixed physical patch. The side length is 9 wavelengths
for the strict target and 12 for the moderate one. Each order uses the
coarsest integer subdivision satisfying both lossless accuracy proxies
and the wavelength cap, with the wavelength rescaled for soil. Compare
orders within a row. There are nine shuffled timing blocks after ten
warmups, with 48 intervals per block here and 90 for the P4 to P5 sweep.
The strict P2 run uses stride two. All other runs use stride four.

| Accuracy proxy | P2 | P3 | P4 | P5 | P6 |
|---|---:|---:|---:|---:|---:|
| Strict, P4 at 0.30 λ | 15.789 | 1.941 | 0.428 | 0.322 | **0.275** |
| Moderate, P3 at 0.24 λ | 4.262 | 1.372 | **0.425** | 0.449 | 0.460 |

These source-free kernel measurements use random initial data. They
isolate time stepping. An application still needs a receiver comparison,
including the effects of geometry, losses, material interfaces and time
discretization.

## Placing higher orders together

[Schnepp and Weiland](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2010RS004639)
use local smoothness to guide transient hp decisions in Maxwell problems.
Here we also tested patch geometry and backend cost. The following
placement experiments were offline alternatives on the 180 × 90 cm,
18 ns GPR model. They do not change the production planner.

* Of 29 P5 cells on the repaired mesh, 5 were isolated and 7 had to stay
  at P5 to meet the wavelength budget. Removing just the optional
  singletons made stepping 1.0% slower. Retaining optional P5 only in
  groups with a cycle or an interior triangle saved 1.0%. Keeping only
  the 7 required cells in 3 groups saved 3.4%. Their relative receiver
  difference against mesh-only was 0.02606%.
* We also selected compact regions before remeshing by maximizing
  $A/H^2-\gamma\,\mathrm{perimeter}/H$ within eligible material.
  This binary objective has a nonnegative penalty on disagreeing adjacent
  labels and admits a [graph cut](https://www.robots.ox.ac.uk/~cvrg/trinity2005/kolmogorov_zabih_pami04.pdf).
  With size caps of 5.0 and 5.6, the two tested compact layouts saved
  1.6% and 0.2% versus the original repaired mesh. See the
  [group counts and differences](results/grouping.csv) and
  [16 interleaved timing blocks](results/grouping_times.csv).
* To place P5 first, we seeded a 75 mm equilateral core with three P5
  neighbours and 65 mm outer edges, then retriangulated the P4 region to
  its unchanged boundary. This lets the inner edges exceed the 66.58 mm
  P4 limit while staying below the 83.22 mm P5 limit. The example in the
  figure replaced 30 P4 cells by 20 P4 and 4 P5. One transition cell
  needed stride two. Weighted sparse work in the patch fell from 28,710
  to 26,689, but whole-mesh work fell by only 0.09% after accounting for
  neighbouring rows. The [timings and trace differences](results/seeded_patch.json)
  concern a single layout.

## Full GPR candidates

The [larger example](../../../../examples/dgtd/hp_refinement/#comparing-p3-through-p6)
times the complete search and solve for each cap. A separate
[stepping experiment](order_trials.py) retains the four assembled
candidates with the earlier spatial-only promotion threshold, before the
local stride correction was introduced. All four use the same 17,096 samples and
both mesh-only step sizes. It advances all traces through the 27 ns
window and interleaves 16 blocks in shuffled order on one TITAN RTX
after 31 warmup intervals. The [raw times](results/order_trials.csv)
exclude pilot, assembly, calibration and I/O.

| Candidate | Triangles | Median ms per interval | Relative L² vs mesh-only Ez |
|---|---:|---:|---:|
| P3 | 12,219 | 3.252 | 0.01157% |
| P4 | 6,797 | 1.574 | 0.01039% |
| P5 | 6,245 | 1.661 | 0.01045% |
| P6 | 6,175 | 1.558 | 0.01045% |

For P6 versus P4, the median of paired time ratios was 0.996 with an
interquartile range of 0.990 to 1.008. P6 won 10 of 16 blocks. This is a
small difference compared with the extra cost of trying two more meshes.
In the P6 trial, median areas in soil were 692, 1,931 and 2,287 mm²
for P4, P5 and P6. Of 32 P6 cells, 30 were in soil and 2 in air.
The largest edge-connected P6 group had 6 cells, and 7 were isolated.
A larger box permits P6, but the realised footprint still limits its value.

Run the following from the repository root. The first command only needs
a CPU. The final command uses the first visible CUDA device and the
mesh-only file from the preceding command.

```console
python -m testing.dgtd.hp_refinement.joint.smooth
python -m examples.dgtd.hp_refinement.run --case orders --retry-wavelength --calibration refresh --gpu 0 --output runs/orders
python -m testing.dgtd.hp_refinement.joint.order_trials runs/orders runs/trial_times
```
