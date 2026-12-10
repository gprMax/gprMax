# PEC sphere mesh refinement

A 16 mm radius PEC sphere in vacuum is illuminated along +x with the electric field along z. The benchmark compares staircase Yee FDTD and standalone P2 DGTD against analytical PEC Mie scattering. The matched runs use a 90 mm cube, 15 mm PML, a 42 mm near-to-far box and a 2.4 ns record. The six matched cases use double-precision CUDA on an RTX 4070 Laptop GPU. Three additional Yee runs use a 162 mm cube to check sensitivity to the domain and monitor placement.

[Comparison](comparison.csv) gives single-run solve and wall times, angular RCS errors, and backscatter errors. The angular metric is the relative L2 error in linear RCS over 61 angles in each of two principal planes, computed separately at seven frequencies and combined by an equal-frequency RMS. [Absolute RCS](absolute_rcs.csv) contains the Mie and simulated samples in square metres. [Box-size controls](fdtd_box_control.csv) compare the two Yee domains.

![RCS and solve time](accuracy_and_time.png)

[Principal-plane patterns](angular_rcs.png) · [Surface meshes](meshes.png) · [Volume mesh sections](volume_meshes.png)

## Reproducing the sweep

Run from the repository root with the gprMax CUDA and Gmsh dependencies available. Use a fresh output directory. Each log records the solver timer used in the comparison. The commands below use PowerShell.

```powershell
$out = 'testing/validation/pec_sphere_p2_rerun'
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
foreach ($solver in 'fdtd90','fdtd','dg') {
    $sizes = if ($solver -eq 'dg') { 8,6,4 } else { 1.5,1,0.75 }
    foreach ($size in $sizes) {
        $tag = "${solver}_${size}mm".Replace('.', 'p')
        python -u -m testing.validation.pec_p2_sweep $out $solver $size 2>&1 | Out-File "$out/$tag.log" -Encoding utf8
        if ($LASTEXITCODE) { throw "$tag failed" }
    }
}
python -m testing.validation.plot_pec_p2_sweep $out
```
