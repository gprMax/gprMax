# Choosing DGTD orders by error reduction per unit of work

This historical study uses the [private study controls](../controls.py). For production see [joint mesh and field order refinement](../../../../docs/source/DGTD_refinement.rst#joint-mesh-and-field-order-refinement).

Use `selector="cost"` to try the new automatic policy. The existing selector remains the default. Start with the work budget of the existing hp policy and check the field or receiver quantity you care about. Uniform P6 gave the lowest field error in all the smooth cavity tests. Uniform P5 is a useful control when runtime matters.

```python
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import OrderSolver

solver = OrderSolver(
    field_order=6,
    hp_refinement=_DegreePolicy(
        selector="cost", min_order=2, refine_fraction=1 / 3,
    ),
)
```

For a remeshable CAD model add `mesh_refinement=True` to the solver. Upper limits on active DOFs, mandatory degrees, protected cells and promotion fraction still apply. See the [user guide](https://github.com/SolverNotConverging/gprMin/blob/25d53bdfc41f1244337447f0028ad3b5edd1816c/docs/source/DGTD_refinement.rst#local-field-order-and-hp-refinement) for the work cap and HDF5 diagnostics.

![Measured field errors and stepping time for two PEC cavity modes](results/selection.png)

## What is being optimized

For each polynomial degree p the selector estimates a smooth squared truncation error proportional to the cell measure times the square of θ^(p+1)/(p+1)!. The phase θ uses the longest edge and local wavelength, or the normalized optical transit time without a requested frequency. The P2 pilot reweights this by the unresolved energy per unit volume and discounts rough fields. The pilot density has mean one. A 0.01 background weight retains coverage beyond illuminated cells. The background was chosen during experiments that included the pulse below. These results are exploratory.

At a trial fine time step, the score for raising p is the decrease in this estimate divided by the increase in work. The volume and face terms use N(dN + (d+1)F + 1) per field component per stage for N cell nodes and F face nodes in d dimensions. The time integrator, stability limit and local time tiers determine how frequently this work occurs. The selector checks several global clocks, including the one set by the previous policy, and recomputes the cost of each proposed map. It keeps the lowest estimated error among feasible candidates. This greedy search does not establish a global optimum.

Rough cells can be marked for h refinement when remeshing is enabled. The mark score estimates the gain from halving h, accounting for extra elements, shorter steps and the competing gain from raising p. The solver separately checks the actual proposed mesh against both budgets. The hp work ratio compares with uniform maximum degree on that mesh. The mesh work ratio limits growth relative to the starting mesh.

## 3D graded PEC cavities

The [104 CUDA runs](results/selection-cuda.csv) use uniform P5, uniform P6, both hp policies with P2 and P3 floors, each with and without a field pilot, and three explicit fractions of uniform P6 work. The two analytic modes are TM110 and TM310. Each uses 48, 162, 384 or 1,296 affine tetrahedra. The same P2 solve supplies 33 samples to both policies on each mesh. The pilot and production solves start with mass projections of the same initial field. Each production run chooses its own stable step and reaches exactly one quarter period. The reported relative L² error integrates all six field components against the analytic solution by volume quadrature.

The following ratios are medians of matched pairs. Each row compares with the previous policy at the same floor, promotion limit of one third and pilot setting. Lower values indicate less error, time or work. Four ties refer to equal degree maps.

| Order range and input | Lower error / equal / higher | Error ratio | Predicted work ratio | CUDA loop time ratio |
|---|---:|---:|---:|---:|
| P2–P6 with pilot | 8 / 0 / 0 | 0.126 | 0.953 | 0.944 |
| P3–P6 with pilot | 8 / 0 / 0 | 0.333 | 0.935 | 0.944 |
| P2–P6 geometry | 8 / 0 / 0 | 0.393 | 0.982 | 1.041 |
| P3–P6 geometry | 4 / 4 / 0 | 0.970 | 0.999 | 1.046 |
| All | 28 / 4 / 0 | 0.333 | 0.990 | 1.000 |

Across the same 32 comparisons the new maps beat P5 on error in 30 cases. Their median error was 0.470 times P5 and 4.07 times P6. The corresponding CUDA time ratios were 1.38 and 0.506. The repeated uniform controls in these ratios are shared within a mesh and mode.

In the [separate equal-budget run](results/selection-p5.csv) the P2–P6 selector with a pilot had exactly the predicted work of P5 available. It spent a median 95.7% of that amount. Error fell in seven of eight comparisons and rose by 0.008% on the coarsest TM310 case. Median error was **41.4% lower** and median CUDA stepping time **14.7% higher** than P5. A budget on arithmetic cannot guarantee equal wall time. On this hardware small mixed-order kernels and extra trace transfers can cost more than a single uniform kernel.

### Example on 1,296 tetrahedra

The TM110 mode illustrates the trade between accuracy and stepping time. The first two hp rows use the same P2–P6 pilot and the same work ceiling. The explicit work caps in the final rows use fractions of uniform P6 work.

| Map | Active field DOFs | Steps | Relative L² error | Predicted work / P6 | CUDA loop (ms) |
|---|---:|---:|---:|---:|---:|
| Uniform P5 | 435,456 | 377 | 5.72e-7 | 0.340 | 1,210 |
| Uniform P6 | 653,184 | 513 | 2.02e-8 | 1.000 | 3,311 |
| Legacy hp | 381,888 | 328 | 7.49e-6 | 0.282 | 1,101 |
| Cost hp | 411,894 | 300 | 3.61e-7 | 0.258 | 1,056 |
| Cost hp at 20% | 364,896 | 287 | 1.44e-6 | 0.196 | 952 |
| Cost hp at 30% | 424,326 | 307 | 2.73e-7 | 0.281 | 1,213 |
| Cost hp at 40% | 494,424 | 328 | 1.21e-7 | 0.395 | 1,572 |

The cost selector spent more DOFs on intermediate degrees and avoided some of the most restrictive high-order steps. It selected 371 P4, 787 P5 and 138 P6 elements. Legacy hp used 192 P3, 672 P4 and 432 P6 elements.

The GPU times are medians of three FP64 RK4 CUDA event timings on a TITAN RTX, or five in the equal-budget run. The measurements include updates and fluxes. They exclude setup, JIT compilation, pilot solves and output. The HDF5 solver can use a different storage layout for other physics. The benchmark stores separate host pilot and degree setup times. The one-thread CPU pilot alone took 2.16 s in the example above. For short runs, include this overhead before choosing a method. The machine was shared.

The [48 OpenMP runs](results/selection-cpu.csv) check both modes on 48 and 162 tetrahedra, with both uniform controls and four P2–P6 maps, at the nominal and half steps. Relative L² errors at nominal steps agreed with CUDA to within 1.4e-12 in relative terms. Halving the time step changed those errors by less than 6.7e-8 in relative terms.

## Triangles and a travelling pulse

The [176 CPU runs](results/selection-planar.csv) use P3–P6 with a shared P2 pilot, the same top fraction and uniform P5 and P6. Each case runs RK4 and LTS-AB3 at two step sizes. The smooth modes comprise TM11 and TE11 on three meshes each, and TM32 and TE23 on two meshes each. A piecewise-linear TE pulse travels across a mesh of 64 triangles. The analytic pulse corners coincide with edges at both endpoints. Sparse matrix visits count the entries traversed, including startup. The ratios below use the 22 nominal cases.

| Cost hp relative to | Median L² error | Median sparse visits | Median loop time | Median pilot + build + loop |
|---|---:|---:|---:|---:|
| Legacy hp | 0.778 | 1.003 | 1.005 | 1.022 |
| Uniform P5 | 0.753 | 0.799 | 0.806 | 1.251 |
| Uniform P6 | 4.889 | 0.372 | 0.376 | 0.591 |

On smooth modes the new selector improved 16 cases and tied four against legacy hp. On the pulse, relative error increased from 0.02065 to 0.02083 with RK4 and from 0.02065 to 0.02195 with LTS-AB3. The smooth-wave estimate can be optimistic near corners. Halving the step changed cost-based errors by at most 0.028%. Measured sparse visits exceeded legacy by up to 2.77% despite the predicted budget being met.

## Buried-pipe receiver

The [ground comparison](results/selection-ground.json) uses the same model and saved P4 reference as the [pipe study](../ground/README.md). Eight OpenMP LTS-AB3 simulations give four target-minus-background echoes. Both P2–P3 policies used a 35% promotion fraction. The error is relative L² of the receiver signal in the 1.60–2.50 ns gate.

| Mesh | Legacy hp | Cost hp | Field DOFs with pipe |
|---|---:|---:|---:|
| Fixed | 0.3450% | 0.3339% | 12,000 |
| Remeshed | 0.7583% | 0.6893% | 12,336 |

The two selectors produced identical mesh hashes and target DOF counts in each comparison. The gains came from degree placement. Fixed-mesh results were better here. The saved uniform P3 control was more accurate at 0.1901%. Check the actual echo before using remeshing in a survey.

## Reproduction

Use the repository root with compiled DGTD extensions. The receiver check also needs Gmsh. Use a fresh output directory.

```console
python -m testing.dgtd.hp_refinement.selection.run --gpu 0 --output runs/hp/selection-cuda.csv
python -m testing.dgtd.hp_refinement.selection.run --gpu 0 --floors --budgets --match-p5 --repeats 5 --output runs/hp/selection-p5.csv
python -m testing.dgtd.hp_refinement.selection.run --sizes 2 3 --floors 2 --budgets --substeps 1 2 --output runs/hp/selection-cpu.csv
python -m testing.dgtd.hp_refinement.selection.selection_planar --output runs/hp/selection-planar.csv
python -m testing.dgtd.hp_refinement.selection.selection_ground --output runs/hp/selection-ground.json
python -m testing.dgtd.hp_refinement.selection.plot_selection runs/hp/selection-cuda.csv runs/hp/selection.png
```
