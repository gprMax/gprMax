// Sparse corrections to the regular modal source and virtual guide kernels.
// The calling grid supplies its common indexing and complex arithmetic.
kernel void modal_delta(constant int &stride, constant int &bases,
                        constant int &weight_offset, device const float *weights,
                        device const int2 *rows, device const float *scale,
                        device const float *profiles, device float *delta_e,
                        uint i [[thread_position_in_grid]])
{
    int2 row = rows[i];
    float delta = delta_e[row.x];
    for (int j = 0; j < bases; ++j) {
        float envelope = weights[weight_offset + j];
        if (envelope != 0) delta += scale[i] * envelope * profiles[j * stride + row.y];
    }
    delta_e[row.x] = delta;
}

// The host packs both tables with the width needed by the main volume.
struct Copy {
    ApertureIndex component, src, dst;
};

kernel void aperture_copy(device const Copy *rows,
                          device const float *sx, device const float *sy, device const float *sz,
                          device float *dx, device float *dy, device float *dz,
                          uint i [[thread_position_in_grid]])
{
    Copy row = rows[i];
    if (row.component == 0) dx[row.dst] = sx[row.src];
    else if (row.component == 1) dy[row.dst] = sy[row.src];
    else dz[row.dst] = sz[row.src];
}

#if POLES
struct DispersiveRow {
    ApertureIndex component, aux, main, material;
};

kernel void save_aperture(device const DispersiveRow *rows,
                          device const float *ex, device const float *ey, device const float *ez,
                          device float *old, uint i [[thread_position_in_grid]])
{
    DispersiveRow row = rows[i];
    old[i] = (row.component == 0 ? ex : (row.component == 1 ? ey : ez))[row.aux];
}

kernel void update_aperture(constant ulong &stride, device const DispersiveRow *rows,
                            device const float *old, device const float *coeffs,
                            device const Pole *disp, device Pole *tx, device Pole *ty, device Pole *tz,
                            device float *ex, device float *ey, device float *ez,
                            device float *mx, device float *my, device float *mz,
                            uint i [[thread_position_in_grid]])
{
    DispersiveRow row = rows[i];
    ApertureIndex c = row.component;
    ulong material = row.material;
    device float *aux = c == 0 ? ex : (c == 1 ? ey : ez);
    device float *main_e = c == 0 ? mx : (c == 1 ? my : mz);
    device Pole *history = c == 0 ? tx : (c == 1 ? ty : tz);
    float phi = 0;
    for (int p = 0; p < POLES; ++p) {
        ulong k = IDX2D_MATDISP(material, 3*p);
        phi += GPRMAX_CREAL(disp[k] * history[p * stride + row.aux]);
    }
    float e = aux[row.aux] - coeffs[IDX2D_MAT(material, 4)] * phi;
    aux[row.aux] = main_e[row.main] = e;
    // Apply both halves of the volume recurrence without an intermediate
    // history store. The aperture update already supplied the curl term.
    for (int p = 0; p < POLES; ++p) {
        ulong t = p * stride + row.aux;
        ulong k = IDX2D_MATDISP(material, 3*p);
        Pole a = disp[k+1] * history[t] + disp[k+2] * old[i];
        history[t] = a - disp[k+2] * e;
    }
}
#endif
