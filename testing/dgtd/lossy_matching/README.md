# Spatial matching for homogeneous conductive Yee–DGTD interfaces

This experiment extends the two-polarization impedance ladder from the
manuscript *Broadband Impedance Matching for Three-Dimensional Yee–DGTD
Subgridding*. It uses electric conductivity on both sides of the join,
a P2 DG cell with six Kuhn tetrahedra per Yee cell, and the full cubic
host step $\Delta t=\Delta/(c_0\sqrt{3})$. The manuscript's vacuum
calibration uses P3 and four fine cubes per host edge. The coefficients
below apply to the present P2 experiment.

## What improved

[The paired experiment](results/ladder.csv) fits the same electric rows
with and without the three reciprocal transverse coefficients in Eq. 38.
Both fits see the same 93 frequency and direction pairs, the same objective
and the same geometric Whitney control. The evaluation uses 77 other
pairs, with TM and TE at every direction including normal incidence.
The table averages the 154-input median gain of each material point where
both optimizations converged. Positive gain means lower reflected amplitude.

| Rows | Converged pairs out of 32 | Electric rows alone | With transverse map | Higher median with map |
| --- | ---: | ---: | ---: | ---: |
| 3 | 27 | 0.34 dB | 5.16 dB | 27 of 27 |
| 4 | 28 | 0.47 dB | 6.37 dB | 28 of 28 |

This measures the effect of the added spatial degrees of freedom. The
analytic Jacobian changes how the optimizer computes a step. The paired
comparison uses it on both sides.

The final fits also constrain the worst case. For example, at
$\epsilon_r=4$, $\sigma=0.01$ S/m and $\Delta=3$ mm the selected four-row
fit has 5.64 dB median gain on 256 additional polarization inputs. The
smallest gain across all 830 planar inputs is 0.97 dB. For a four-cell
Gmsh cube, upstream and transmitted waveform errors fall by 2.22 and
8.30 dB respectively. The [full-precision fits](results/robust.csv)
include rejected candidates.

## Conductivity and the ladder

[planar.py](planar.py) uses length $\Delta$, impedance $Z_0/\sqrt{\epsilon_r}$
and time $\Delta\sqrt{\epsilon_r}/c_0$ as units, with $\mu_r=1$ and
$\sigma_m=0$. The dimensionless parameters are

$$
t=\frac{1}{\sqrt{3\epsilon_r}},\qquad
\gamma=\frac{Z_0\sigma\Delta}{\sqrt{\epsilon_r}}.
$$

Thus $\epsilon_r$ fixes the local Courant number. The second coordinate
is $\sigma\Delta$ at fixed $\epsilon_r$. A change of resolution at fixed
conductivity moves the material through this table.

With the $e^{-i\omega t}$ convention, midpoint electric damping gives
$h=2\sin(\omega t/2)/t$ and $e=h+i\gamma\cos(\omega t/2)$.
Let $q=(2\sin(k_y/2),2\sin(k_z/2))^T$ and $Q=q^Tq$. We prescribe real
tangential wavenumbers from the lossless Yee ray. The normal wavenumber
obeys $2\sin(k_x/2)=\sqrt{eh-Q}$ on the attenuating branch. Angles and
cells per wavelength therefore label the lossless reference ray.

[The periodic DG solver](bloch.py) supplies the outgoing response.
For each fine temporal harmonic of Eqs. 40–47 the electric and magnetic
symbols are $e_\ell,h_\ell$ at the fine step. Evaluate the normalized
lossless response at $\kappa_\ell=\sqrt{e_\ell h_\ell}$ and scale its
admittance by $\kappa_\ell/h_\ell$. Cache that response for each material
and ray. Retain all temporal harmonics, including the subcycled row-zero
load and its dependence on the shared electric mass.

In the notation of Eqs. 31–33 the stored row is $(C,M,R,B)$, with
$R,B$ the normal magnetic and electric **inverse** weights. The slow
shunt and series terms are

$$
Y_p=-i e C I + i R Q\,\Pi_{\rm TE}/h,\qquad
Z_s=-i h M I + i B Q\,\Pi_{\rm TM}/e.
$$

We leave both magnetic weights geometric, keep $\sum_j B_j=n$ and
allow a free total $C$ for $n$ rows. Every mass must stay positive.
The electric loss and mass change together so the material decay rate
is unchanged. At the interface the trace transformation acts as
$T^T G_\ell T$ on the projected load. Its three terms are proportional
to $qq^T$, $QI-qq^T$ and $(q_y^2-q_z^2)\operatorname{diag}(1,-1)$.
They vanish at normal incidence. On finite boxes the existing face
aperture tapers this map at creases. Collinear differences use the
smaller neighboring weight. There is no vacuum corner or edge template.
On a four-cell face the maximum tile multiplier is only $1/16$.

[ladder.py](ladder.py) differentiates both factors of $T$, the row-zero
resolvent, every shunt, the series recursion and the final two-polarization
reflection solve. For $A=Y_{\rm in}+Y_p$ and $Y=A(I+Z_s A)^{-1}$,

$$
dY=(I-YZ_s)\,dA\,(I-Z_sY)-Y\,dZ_s\,Y.
$$

This works even if $A$ is singular. There are eight independent variables
for three rows and ten for four. The planar Jacobian is analytic. The
optional [finite-box term](sensitivity.py) uses one-sided perturbations
of $10^{-4}$ around Whitney on a four-cell cube at 0.01 S/m and 3 mm.
Seven spectral weightings of one 1.5 GHz Ricker pulse supply a local
quadratic approximation for both probes. A direct time-domain comparison
checks every shortlisted fit.

The derivative assumes a fixed fine clock and a zero exchange-filter
coefficient. We check this branch using the Fourier coefficients of the
planar exchange operator and check the slow-block Schur margins. The
full solver always evaluates its usual filter and substep bounds.
Some Gmsh cases at $\epsilon_r=2$ activate that filter. All checks use
the production host step and the solver's standard DG Courant setting.
No temporal coefficient was fitted.

## Selection and scope

The [initial sweep](results/weights.csv) uses relative permittivities
2, 3, 4, 6, 9, 12, 16 and 20 and conductivities 0, 0.001, 0.005, 0.01,
0.025, 0.05, 0.1 and 0.2 S/m at 3 mm. These are design points. For
context on typical GPR media see the [PolyU GPR material table](https://www.polyu.edu.hk/lsgi/uusspec/images/Publications/NDTSID-UU-1.2_GPR_Version_2_PolyU_LSGI_2025.pdf#page=12).
The angular study uses 0.001, 0.01, 0.05 and 0.1 S/m. The code performs
the following checks offline.

1. Fit both polarizations over 6–50 nominal cells per wavelength.
   [robust.py](robust.py) combines the original 93 and 77 pairs.
   It minimizes relative squared amplitude with the angular weights
   and 0.004 floor of Eq. 49, using Whitney as the common reference.
   A shared lower bound rewards the worst fractional improvement.
   Reject nonconvergence and any regression on the 340 design inputs
   or 234 further inputs. Prefer joint fits where available, then use
   planar fits for material points with no surviving joint fit.
2. Recheck the 24 shortlisted profiles on all 574 inputs and 256
   Sobol inputs. The optimizer scales each modal amplitude with
   $\sqrt{\operatorname{Re}Y_w}$. [verify.py](verify.py) uses the
   centered $\sqrt{\operatorname{Re}(Y_w\cos(k_x/2))}$ from Eqs. 36–37
   for the final check. Both use a common reference plane at the join
   and sum the squared amplitudes of both reflected polarizations.
   In a conductor incident and reflected waves can interfere in the
   net power flux. These scores compare separated traveling modes.
   The [per-input data](results/centered.csv.gz) include all selection
   sets, so the accepted subset is subject to selection bias.
3. [Compare waveforms](results/angular_pulse.csv) against an all-Yee
   run using the same 1.5 GHz axial z dipole. Record the relative
   full-trace L² error of Ez without time alignment, seven cells on
   either side of the center. The incident-side residual includes edges,
   corners and near fields. The planar calculation isolates reflection.
   Compare both errors with geometric Whitney on the identical mesh.
   Use four- and six-cell cubes at 2, 3, 4 and 6 mm for the Kuhn mesh
   and 3 mm for a native Gmsh mesh with `match_yee=True`. Hold
   $\sigma\Delta$ fixed by changing $\sigma$. The four-cell case at
   3 mm and 0.01 S/m also enters the finite-box linearization.
4. [Run a closed PEC cavity](results/angular_stability.csv) for
   50,000 host steps per profile and Whitney control, 37 runs in all.
   The four-cell subgrid contains 48 P2 tetrahedra, with two host cells
   per Kuhn cube. This coarser mesh tests decay separately. Sample the
   positive field energy every 50 steps and compare the final and first
   tenths of the source-free interval. The largest total peak ratio
   was 0.00767. This diagnostic gives evidence of decay on the test
   interval. The lossless invariant does not prove stability here.
5. [qualify.py](qualify.py) requires strictly positive gains for every
   planar input and both waveform metrics on each mesh and spacing
   for a given size, plus decay in every cavity component. Of 48
   profile and size combinations, 42 passed. The [decision table](results/eligibility.csv)
   contains every rejection. The [runtime table](../../../gprMax/dgtd/material_matching.py)
   holds 22 profiles at 13 material points.

The default `auto` tries four rows first when clearance permits.
Entries below give the eligible row counts at the reference 3 mm spacing.

| Relative permittivity | Conductivity in S/m | Four-cell cube | Six-cell cube |
| --- | --- | --- | --- |
| 2 | 0.001, 0.01, 0.05 | 4, 3 | 4, 3 |
| 2 | 0.1 | 4 | none |
| 3 | 0.001, 0.01, 0.05 | 4, 3 | 4, 3 |
| 3 | 0.1 | 4 | 4 |
| 4 | 0.001, 0.01 | 4, 3 | 4, 3 |
| 4 | 0.05 | 4 | 4 |
| 4 | 0.1 | 4, 3 | 3 |
| 6 | 0.001 | 4 | 4 |

All other conductive inputs fall back to `none`, including magnetic
loss, other box shapes, untested material keys and a physical jump at
the interface. Vacuum selection is unchanged. There is no interpolation.
With full clearance the preferred profiles improved both waveforms
in 125 comparisons. Median gains were 2.87 dB upstream and 4.03 dB
in transmission. The smallest were 0.32 and 0.11 dB respectively.
This is a measured lookup. Other source directions, scatterers, meshes,
or electrical sizes may give different errors.

## Reproduce from the repository root

Use the DGTD environment. The following commands regenerate the main
fit and validation tables. Use a fresh working directory for caches
and raw files. Omit `--gpu 0` for OpenMP. The reference measurements
mix double-precision CUDA and OpenMP with a common backend in each pair.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
pkg=testing.dgtd.lossy_matching
python -m "$pkg.study" --cache "$work" --workers 8
python -m "$pkg.robust" --cache "$work" --workers 8
python -m "$pkg.verify" --cache "$work" --workers 8
for fit in joint planar
do
    opts=()
    if [ "$fit" = planar ]
    then
        opts+=(--alternate)
    fi
    python -m "$pkg.validate" "${opts[@]}" --gpu 0 --cavity --output "$work/$fit/cavity"
    for cells in 4 6
    do
        python -m "$pkg.validate" "${opts[@]}" --gpu 0 --cells "$cells" --output "$work/$fit/kuhn$cells"
        python -m "$pkg.validate" "${opts[@]}" --native --mm 3 --cells "$cells" --output "$work/$fit/native$cells"
    done
done
python -m "$pkg.qualify" --root "$work"
```

To check the archived measurements alone run
`python -m testing.dgtd.lossy_matching.qualify`. Unit and integration
tests in [test_lossy_planar.py](../../../tests/dgtd/test_lossy_planar.py)
and [test_material_matching.py](../../../tests/dgtd/test_material_matching.py)
cover the staggered strip, Jacobian, reciprocal map, database equality
and automatic selection.

The earlier electric-only studies use `fit`, `fit --joint`, `score`,
`pulse`, `cavity` and `aggregate`. Their results are `weights.csv`,
`joint.csv`, `planar.csv`, `reflection.csv.gz`, `pulse.csv` and
`stability.csv`. They include unconverged trials, exploratory interpolation
and eight-cell boxes whose probes touch the fourth modified row. They
are retained as diagnostics and excluded from automatic selection.
