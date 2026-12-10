# DGTD validation

The cases in this directory exercise the standalone tetrahedral solver and its coupling to a Yee grid. Run the commands below from the repository root. The focused regression suite runs with `python -m pytest tests/dgtd`.

## Scattering by a perfectly conducting sphere

A plane wave illuminates a 16 mm radius PEC sphere in vacuum. The analytic PEC Mie series gives absolute bistatic radar cross section in square metres. The archived CUDA runs sample seven frequencies from 2 to 5 GHz and 61 angles in each of the two principal planes. The Yee controls have the same physical box, PML depth, integration surface and time record as the standalone P2 runs.

| P2 bulk mesh cap | Tetrahedra | Angular RCS error¹ | Backscatter RMS error | Solve time² |
| --- | ---: | ---: | ---: | ---: |
| 8 mm | 9,055 | 2.74% | 0.142 dB | 16.2 s |
| 6 mm | 19,519 | 1.44% | 0.083 dB | 67.9 s |
| 4 mm | 60,594 | 0.67% | 0.039 dB | 275.1 s |

¹ Relative L2 error in linear RCS over both cuts, combined by equal-frequency RMS. The matched 0.75 mm Yee mesh gave 10.37% on this metric. ² Single double-precision time-loop measurements on an RTX 4070 Laptop GPU.

![PEC Mie backscatter, angular error and CUDA solve time](pec_sphere_p2_results/accuracy_and_time.png)

[Angular RCS vs Mie](../../images_shared/dgtd_pec_mie_rcs.png) · [Complexity and mesh sections](pec_sphere_p2_results/volume_meshes.png) · [Absolute RCS samples](pec_sphere_p2_results/absolute_rcs.csv) · [Sweep commands](pec_sphere_p2_results/README.md)

## Coax-fed monopole against COMSOL FEM

The two DG configurations and the independent COMSOL frequency-domain model use the same PEC radiator, vacuum, finite ground disk and feed reference plane. Seven frequencies from 3 to 6 GHz give the reflection comparison. The three far-field panels show the normalized total electric-field magnitude in the φ = 0° plane. The gprMax antenna runs used CUDA. COMSOL used quadratic Nédélec elements.

| Quantity compared with COMSOL | Standalone P2 | Yee + DGTD P2 |
| --- | ---: | ---: |
| Largest difference in S11 magnitude | 0.237 dB | 0.189 dB |
| Largest complex S11 difference | 0.0246 | 0.0258 |
| Relative cut-amplitude error at 3 GHz | 0.23% | 1.12% |
| At 4.5 GHz | 1.05% | 3.43% |
| At 6 GHz | 2.08% | 3.54% |

![Coax and monopole mesh sections](../../images_shared/dgtd_coax_monopole_mesh.png)

![Monopole reflection and radiation patterns against COMSOL](../../images_shared/dgtd_monopole_comsol.png)

[Reproduce the models](coax_tem_results/README.md) · [Complex S11 samples](coax_tem_results/monopole_s11.csv) · [Pattern samples](coax_tem_results/monopole_patterns.csv) · [COMSOL source](comsol_coax_monopole/CoaxMonopole.java)

## Coax through-line against TEM theory

The shielded two-port line isolates port reflection and propagation phase. Its numerical modal impedance is 49.851 Ω. The analytic value is 49.94 Ω. Across the seven requested bins, the largest input reflection was −70.20 dB for standalone DG and −70.21 dB for the hybrid. The maximum transmission phase errors were 0.0232° and 0.0198°, respectively. Cython and CUDA used the same mesh within each configuration and agreed to within 6.1 × 10⁻¹⁶ in complex S11 and S21.

![Coax S11, S21 magnitude and transmission phase error](../../images_shared/dgtd_coax_through.png)

[Complex samples and analytic S21](coax_tem_results/through.csv) · [Mesh hashes, settings and errors](coax_tem_results/summary.json)

## Further cases

- [Pyramidal horn with an independent COMSOL radiation solution](comsol_dgtd_horn/README.md)
- [Direct interface, Cython/CUDA parity and long-time cavity study](dgtd_interface_results/summary.json)
- [DGTD CUDA and two-rate timing study](dgtd_cuda_results/summary.json)
