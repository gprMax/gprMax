# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

from string import Template

update_electric = {
    "args_cuda": Template(
        """
                __global__ void update_electric(int NX,
                                                int NY,
                                                int NZ,
                                                const unsigned int* __restrict__ ID,
                                                $REAL* __restrict__ Ex,
                                                $REAL* __restrict__ Ey,
                                                $REAL* __restrict__ Ez,
                                                const $REAL* __restrict__ Hx,
                                                const $REAL* __restrict__ Hy,
                                                const $REAL* __restrict__ Hz)
                    """
    ),
    "args_opencl": Template(
        """
                        int NX,
                        int NY,
                        int NZ,
                        __global const unsigned int* restrict ID,
                        __global $REAL* restrict Ex,
                        __global $REAL* restrict Ey,
                        __global $REAL* restrict Ez,
                        __global const $REAL* restrict Hx,
                        __global const $REAL* restrict Hy,
                        __global const $REAL* restrict Hz
                    """
    ),
    "args_metal": Template(
        """
                kernel void update_electric(device const int& NX,
                                            device const int& NY,
                                            device const int& NZ,
                                            device const uint* ID,
                                            device $REAL* Ex,
                                            device $REAL* Ey,
                                            device $REAL* Ez,
                                            device const $REAL* Hx,
                                            device const $REAL* Hy,
                                            device const $REAL* Hz,
                                            uint i [[thread_position_in_grid]])
                    """
    ),
    "func": Template(
        """
    // Electric field updates - normal materials.
    //
    //  Args:
    //      NX, NY, NZ: Number of cells of the model domain.
    //      ID, E, H: Access to ID and field component arrays.

    $CUDA_IDX

    // Convert the linear index to subscripts for 3D field arrays
    size_t field_plane = (size_t)$NY_FIELDS * (size_t)$NZ_FIELDS;
    size_t yz_fields = (size_t)i % field_plane;
    int x = (int)((size_t)i / field_plane);
    int y = (int)(yz_fields / (size_t)$NZ_FIELDS);
    int z = (int)(yz_fields % (size_t)$NZ_FIELDS);

    // Convert the linear index to subscripts for 4D material ID array
    size_t ID_plane = (size_t)$NY_ID * (size_t)$NZ_ID;
    size_t ID_offset = (size_t)i % ((size_t)$NX_ID * ID_plane);
    int x_ID = (int)(ID_offset / ID_plane);
    int y_ID = (int)((ID_offset % ID_plane) / (size_t)$NZ_ID);
    int z_ID = (int)((ID_offset % ID_plane) % (size_t)$NZ_ID);

#if MODE2D == -1 || MODE2D == 0 || MODE2D == 4 || MODE2D == 5
    // Ex component (live in 3D, TMx, TEy, TEz)
    if ((NY != 1 || NZ != 1) && x >= 0 && x < NX && y > 0 && y < NY && z > 0 && z < NZ) {
        int materialEx = ID[IDX4D_ID(0,x_ID,y_ID,z_ID)];
        Ex[IDX3D_FIELDS(x,y,z)] = updatecoeffsE[IDX2D_MAT(materialEx,0)] * Ex[IDX3D_FIELDS(x,y,z)] +
                                    updatecoeffsE[IDX2D_MAT(materialEx,2)] * (Hz[IDX3D_FIELDS(x,y,z)] - Hz[IDX3D_FIELDS(x,y-1,z)]) -
                                updatecoeffsE[IDX2D_MAT(materialEx,3)] * (Hy[IDX3D_FIELDS(x,y,z)] - Hy[IDX3D_FIELDS(x,y,z-1)]);
    }
#endif

#if MODE2D == -1 || MODE2D == 1 || MODE2D == 3 || MODE2D == 5
    // Ey component (live in 3D, TMy, TEx, TEz)
    if ((NX != 1 || NZ != 1) && x > 0 && x < NX && y >= 0 && y < NY && z > 0 && z < NZ) {
        int materialEy = ID[IDX4D_ID(1,x_ID,y_ID,z_ID)];
        Ey[IDX3D_FIELDS(x,y,z)] = updatecoeffsE[IDX2D_MAT(materialEy,0)] * Ey[IDX3D_FIELDS(x,y,z)] +
                                    updatecoeffsE[IDX2D_MAT(materialEy,3)] * (Hx[IDX3D_FIELDS(x,y,z)] - Hx[IDX3D_FIELDS(x,y,z-1)]) -
                                    updatecoeffsE[IDX2D_MAT(materialEy,1)] * (Hz[IDX3D_FIELDS(x,y,z)] - Hz[IDX3D_FIELDS(x-1,y,z)]);
    }
#endif

#if MODE2D == -1 || MODE2D == 2 || MODE2D == 3 || MODE2D == 4
    // Ez component (live in 3D, TMz, TEx, TEy)
    if ((NX != 1 || NY != 1) && x > 0 && x < NX && y > 0 && y < NY && z >= 0 && z < NZ) {
        int materialEz = ID[IDX4D_ID(2,x_ID,y_ID,z_ID)];
        Ez[IDX3D_FIELDS(x,y,z)] = updatecoeffsE[IDX2D_MAT(materialEz,0)] * Ez[IDX3D_FIELDS(x,y,z)] +
                                    updatecoeffsE[IDX2D_MAT(materialEz,1)] * (Hy[IDX3D_FIELDS(x,y,z)] - Hy[IDX3D_FIELDS(x-1,y,z)]) -
                                    updatecoeffsE[IDX2D_MAT(materialEz,2)] * (Hx[IDX3D_FIELDS(x,y,z)] - Hx[IDX3D_FIELDS(x,y-1,z)]);
    }
#endif
    """
    ),
}

update_magnetic = {
    "args_cuda": Template(
        """
                __global__ void update_magnetic(int NX,
                                                int NY,
                                                int NZ,
                                                const unsigned int* __restrict__ ID,
                                                $REAL* __restrict__ Hx,
                                                $REAL* __restrict__ Hy,
                                                $REAL* __restrict__ Hz,
                                                const $REAL* __restrict__ Ex,
                                                const $REAL* __restrict__ Ey,
                                                const $REAL* __restrict__ Ez)
                    """
    ),
    "args_opencl": Template(
        """
                        int NX,
                        int NY,
                        int NZ,
                        __global const unsigned int* restrict ID,
                        __global $REAL* restrict Hx,
                        __global $REAL* restrict Hy,
                        __global $REAL* restrict Hz,
                        __global const $REAL* restrict Ex,
                        __global const $REAL* restrict Ey,
                        __global const $REAL* restrict Ez
                    """
    ),
    "args_metal": Template(
        """
                kernel void update_magnetic(device const int& NX,
                                            device const int& NY,
                                            device const int& NZ,
                                            device const uint* ID,
                                            device $REAL* Hx,
                                            device $REAL* Hy,
                                            device $REAL* Hz,
                                            device const $REAL* Ex,
                                            device const $REAL* Ey,
                                            device const $REAL* Ez,
                                            uint i [[thread_position_in_grid]])
                    """
    ),
    "func": Template(
        """
    // Magnetic field updates - normal materials.
    //
    //  Args:
    //      NX, NY, NZ: Number of cells of the model domain.
    //      ID, E, H: Access to ID and field component arrays.

    $CUDA_IDX

    // Convert the linear index to subscripts for 3D field arrays
    size_t field_plane = (size_t)$NY_FIELDS * (size_t)$NZ_FIELDS;
    size_t yz_fields = (size_t)i % field_plane;
    int x = (int)((size_t)i / field_plane);
    int y = (int)(yz_fields / (size_t)$NZ_FIELDS);
    int z = (int)(yz_fields % (size_t)$NZ_FIELDS);

    // Convert the linear index to subscripts for 4D material ID array
    size_t ID_plane = (size_t)$NY_ID * (size_t)$NZ_ID;
    size_t ID_offset = (size_t)i % ((size_t)$NX_ID * ID_plane);
    int x_ID = (int)(ID_offset / ID_plane);
    int y_ID = (int)((ID_offset % ID_plane) / (size_t)$NZ_ID);
    int z_ID = (int)((ID_offset % ID_plane) % (size_t)$NZ_ID);

#if MODE2D == -1 || MODE2D == 1 || MODE2D == 2 || MODE2D == 3
    // Hx component. Include both own-axis domain walls; PMC symmetry uses
    // the lower-wall value, while the ordinary outer-wall result remains
    // mathematically inert because its tangential E values are zero.
    // Live in 3D, TMy, TMz, TEx. In TEx update only the interior cells
    // (x > 0 && x < NX), matching the CPU's prange(1, nx). At the enforced
    // 2-cell invariant thickness this is exactly x == 1.
#if MODE2D == 3
    if (x > 0 && x < NX && y >= 0 && y < NY && z >= 0 && z < NZ) {
#else
    if (NX != 1 && x >= 0 && x <= NX && y >= 0 && y < NY && z >= 0 && z < NZ) {
#endif
        int materialHx = ID[IDX4D_ID(3,x_ID,y_ID,z_ID)];
        Hx[IDX3D_FIELDS(x,y,z)] = updatecoeffsH[IDX2D_MAT(materialHx,0)] * Hx[IDX3D_FIELDS(x,y,z)] -
                                    updatecoeffsH[IDX2D_MAT(materialHx,2)] * (Ez[IDX3D_FIELDS(x,y+1,z)] - Ez[IDX3D_FIELDS(x,y,z)]) +
                                    updatecoeffsH[IDX2D_MAT(materialHx,3)] * (Ey[IDX3D_FIELDS(x,y,z+1)] - Ey[IDX3D_FIELDS(x,y,z)]);
    }
#endif

#if MODE2D == -1 || MODE2D == 0 || MODE2D == 2 || MODE2D == 4
    // Hy component - include both own-axis domain walls.
    // Live in 3D, TMx, TMz, TEy. In TEy update only the interior cells
    // (y > 0 && y < NY), matching the CPU's prange(1, ny).
#if MODE2D == 4
    if (x >= 0 && x < NX && y > 0 && y < NY && z >= 0 && z < NZ) {
#else
    if (NY != 1 && x >= 0 && x < NX && y >= 0 && y <= NY && z >= 0 && z < NZ) {
#endif
        int materialHy = ID[IDX4D_ID(4,x_ID,y_ID,z_ID)];
        Hy[IDX3D_FIELDS(x,y,z)] = updatecoeffsH[IDX2D_MAT(materialHy,0)] * Hy[IDX3D_FIELDS(x,y,z)] -
                                    updatecoeffsH[IDX2D_MAT(materialHy,3)] * (Ex[IDX3D_FIELDS(x,y,z+1)] - Ex[IDX3D_FIELDS(x,y,z)]) +
                                    updatecoeffsH[IDX2D_MAT(materialHy,1)] * (Ez[IDX3D_FIELDS(x+1,y,z)] - Ez[IDX3D_FIELDS(x,y,z)]);
    }
#endif

#if MODE2D == -1 || MODE2D == 0 || MODE2D == 1 || MODE2D == 5
    // Hz component - include both own-axis domain walls.
    // Live in 3D, TMx, TMy, TEz. In TEz update only the interior cells
    // (z > 0 && z < NZ), matching the CPU's prange(1, nz).
#if MODE2D == 5
    if (x >= 0 && x < NX && y >= 0 && y < NY && z > 0 && z < NZ) {
#else
    if (NZ != 1 && x >= 0 && x < NX && y >= 0 && y < NY && z >= 0 && z <= NZ) {
#endif
        int materialHz = ID[IDX4D_ID(5,x_ID,y_ID,z_ID)];
        Hz[IDX3D_FIELDS(x,y,z)] = updatecoeffsH[IDX2D_MAT(materialHz,0)] * Hz[IDX3D_FIELDS(x,y,z)] -
                                    updatecoeffsH[IDX2D_MAT(materialHz,1)] * (Ey[IDX3D_FIELDS(x+1,y,z)] - Ey[IDX3D_FIELDS(x,y,z)]) +
                                    updatecoeffsH[IDX2D_MAT(materialHz,2)] * (Ex[IDX3D_FIELDS(x,y+1,z)] - Ex[IDX3D_FIELDS(x,y,z)]);
    }
#endif
    """
    ),
}

update_electric_dispersive_A = {
    "args_cuda": Template(
        """
                __global__ void update_electric_dispersive_A(int NX,
                                    int NY,
                                    int NZ,
                                    int MAXPOLES,
                                    const $COMPLEX* __restrict__ updatecoeffsdispersive,
                                    $COMPLEX* __restrict__ Tx,
                                    $COMPLEX* __restrict__ Ty,
                                    $COMPLEX* __restrict__ Tz,
                                    const unsigned int* __restrict__ ID,
                                    $REAL* __restrict__ Ex,
                                    $REAL* __restrict__ Ey,
                                    $REAL* __restrict__ Ez,
                                    const $REAL* __restrict__ Hx,
                                    const $REAL* __restrict__ Hy,
                                    const $REAL* __restrict__ Hz)
                    """
    ),
    "args_opencl": Template(
        """
                        int NX,
                        int NY,
                        int NZ,
                        int MAXPOLES,
                        __global const unsigned int* restrict ID,
                        __global $REAL* restrict Ex,
                        __global $REAL* restrict Ey,
                        __global $REAL* restrict Ez,
                        __global const $REAL* restrict Hx,
                        __global const $REAL* restrict Hy,
                        __global const $REAL* restrict Hz,
                        __global const $COMPLEX* restrict updatecoeffsdispersive,
                        __global $COMPLEX* restrict Tx,
                        __global $COMPLEX* restrict Ty,
                        __global $COMPLEX* restrict Tz
                    """
    ),
    "args_metal": Template(
        """
                kernel void update_electric_dispersive_A(device const int& NX,
                                            device const int& NY,
                                            device const int& NZ,
                                            device const int& MAXPOLES,
                                            device const $COMPLEX* updatecoeffsdispersive,
                                            device $COMPLEX* Tx,
                                            device $COMPLEX* Ty,
                                            device $COMPLEX* Tz,
                                            device const uint* ID,
                                            device $REAL* Ex,
                                            device $REAL* Ey,
                                            device $REAL* Ez,
                                            device const $REAL* Hx,
                                            device const $REAL* Hy,
                                            device const $REAL* Hz,
                                            uint i [[thread_position_in_grid]])
                    """
    ),
    "func": Template(
        """
    // Electric field updates - dispersive materials - part A of updates to electric
    //                              field values when dispersive materials
    //                              (with multiple poles) are present.
    //
    //  Args:
    //      NX, NY, NZ: Number of cells of the model domain.
    //      MAXPOLES: Maximum number of dispersive material poles present in model.
    //      updatedispersivecoeffs, T, ID, E, H: Access to update coefficients,
    //                                              dispersive, ID and field
    //                                              component arrays.

    $CUDA_IDX

    // Convert the linear index to subscripts for 3D field arrays
    size_t field_plane = (size_t)$NY_FIELDS * (size_t)$NZ_FIELDS;
    size_t yz_fields = (size_t)i % field_plane;
    int x = (int)((size_t)i / field_plane);
    int y = (int)(yz_fields / (size_t)$NZ_FIELDS);
    int z = (int)(yz_fields % (size_t)$NZ_FIELDS);

    // Convert the linear index to subscripts for 4D material ID array
    size_t ID_plane = (size_t)$NY_ID * (size_t)$NZ_ID;
    size_t ID_offset = (size_t)i % ((size_t)$NX_ID * ID_plane);
    int x_ID = (int)(ID_offset / ID_plane);
    int y_ID = (int)((ID_offset % ID_plane) / (size_t)$NZ_ID);
    int z_ID = (int)((ID_offset % ID_plane) % (size_t)$NZ_ID);

    // Convert the linear index to subscripts for 4D dispersive array
    size_t T_plane = (size_t)$NY_T * (size_t)$NZ_T;
    size_t T_offset = (size_t)i % ((size_t)$NX_T * T_plane);
    int x_T = (int)(T_offset / T_plane);
    int y_T = (int)((T_offset % T_plane) / (size_t)$NZ_T);
    int z_T = (int)((T_offset % T_plane) % (size_t)$NZ_T);

#if MODE2D == -1 || MODE2D == 0 || MODE2D == 4 || MODE2D == 5
    // Ex component (live in 3D, TMx, TEy, TEz)
    if ((NY != 1 || NZ != 1) && x >= 0 && x < NX && y > 0 && y < NY && z > 0 && z < NZ) {
        int materialEx = ID[IDX4D_ID(0,x_ID,y_ID,z_ID)];
        $REAL phi = 0;
        for (int pole = 0; pole < MAXPOLES; pole++) {
            phi = phi + GPRMAX_CREAL(GPRMAX_CMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEx,pole*3)], Tx[IDX4D_T(pole,x_T,y_T,z_T)]));
            Tx[IDX4D_T(pole,x_T,y_T,z_T)] = GPRMAX_CADD(
                GPRMAX_CMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEx,1+(pole*3))], Tx[IDX4D_T(pole,x_T,y_T,z_T)]),
                GPRMAX_CRMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEx,2+(pole*3))], Ex[IDX3D_FIELDS(x,y,z)]));
        }
        Ex[IDX3D_FIELDS(x,y,z)] = updatecoeffsE[IDX2D_MAT(materialEx,0)] * Ex[IDX3D_FIELDS(x,y,z)] +
                                    updatecoeffsE[IDX2D_MAT(materialEx,2)] * (Hz[IDX3D_FIELDS(x,y,z)] - Hz[IDX3D_FIELDS(x,y-1,z)]) -
                                    updatecoeffsE[IDX2D_MAT(materialEx,3)] * (Hy[IDX3D_FIELDS(x,y,z)] - Hy[IDX3D_FIELDS(x,y,z-1)]) -
                                    updatecoeffsE[IDX2D_MAT(materialEx,4)] * phi;
    }
#endif

#if MODE2D == -1 || MODE2D == 1 || MODE2D == 3 || MODE2D == 5
    // Ey component (live in 3D, TMy, TEx, TEz)
    if ((NX != 1 || NZ != 1) && x > 0 && x < NX && y >= 0 && y < NY && z > 0 && z < NZ) {
        int materialEy = ID[IDX4D_ID(1,x_ID,y_ID,z_ID)];
        $REAL phi = 0;
        for (int pole = 0; pole < MAXPOLES; pole++) {
            phi = phi + GPRMAX_CREAL(GPRMAX_CMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEy,pole*3)], Ty[IDX4D_T(pole,x_T,y_T,z_T)]));
            Ty[IDX4D_T(pole,x_T,y_T,z_T)] = GPRMAX_CADD(
                GPRMAX_CMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEy,1+(pole*3))], Ty[IDX4D_T(pole,x_T,y_T,z_T)]),
                GPRMAX_CRMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEy,2+(pole*3))], Ey[IDX3D_FIELDS(x,y,z)]));
        }
        Ey[IDX3D_FIELDS(x,y,z)] = updatecoeffsE[IDX2D_MAT(materialEy,0)] * Ey[IDX3D_FIELDS(x,y,z)] +
                                    updatecoeffsE[IDX2D_MAT(materialEy,3)] * (Hx[IDX3D_FIELDS(x,y,z)] - Hx[IDX3D_FIELDS(x,y,z-1)]) -
                                    updatecoeffsE[IDX2D_MAT(materialEy,1)] * (Hz[IDX3D_FIELDS(x,y,z)] - Hz[IDX3D_FIELDS(x-1,y,z)]) -
                                    updatecoeffsE[IDX2D_MAT(materialEy,4)] * phi;
    }
#endif

#if MODE2D == -1 || MODE2D == 2 || MODE2D == 3 || MODE2D == 4
    // Ez component (live in 3D, TMz, TEx, TEy)
    if ((NX != 1 || NY != 1) && x > 0 && x < NX && y > 0 && y < NY && z >= 0 && z < NZ) {
        int materialEz = ID[IDX4D_ID(2,x_ID,y_ID,z_ID)];
        $REAL phi = 0;
        for (int pole = 0; pole < MAXPOLES; pole++) {
            phi = phi + GPRMAX_CREAL(GPRMAX_CMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEz,pole*3)], Tz[IDX4D_T(pole,x_T,y_T,z_T)]));
            Tz[IDX4D_T(pole,x_T,y_T,z_T)] = GPRMAX_CADD(
                GPRMAX_CMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEz,1+(pole*3))], Tz[IDX4D_T(pole,x_T,y_T,z_T)]),
                GPRMAX_CRMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEz,2+(pole*3))], Ez[IDX3D_FIELDS(x,y,z)]));
        }
        Ez[IDX3D_FIELDS(x,y,z)] = updatecoeffsE[IDX2D_MAT(materialEz,0)] * Ez[IDX3D_FIELDS(x,y,z)] +
                                    updatecoeffsE[IDX2D_MAT(materialEz,1)] * (Hy[IDX3D_FIELDS(x,y,z)] - Hy[IDX3D_FIELDS(x-1,y,z)]) -
                                    updatecoeffsE[IDX2D_MAT(materialEz,2)] * (Hx[IDX3D_FIELDS(x,y,z)] - Hx[IDX3D_FIELDS(x,y-1,z)]) -
                                    updatecoeffsE[IDX2D_MAT(materialEz,4)] * phi;
    }
#endif
    """
    ),
}

update_electric_dispersive_B = {
    "args_cuda": Template(
        """
                __global__ void update_electric_dispersive_B(int NX,
                                    int NY,
                                    int NZ,
                                    int MAXPOLES,
                                    const $COMPLEX* __restrict__ updatecoeffsdispersive,
                                    $COMPLEX* __restrict__ Tx,
                                    $COMPLEX* __restrict__ Ty,
                                    $COMPLEX* __restrict__ Tz,
                                    const unsigned int* __restrict__ ID,
                                    const $REAL* __restrict__ Ex,
                                    const $REAL* __restrict__ Ey,
                                    const $REAL* __restrict__ Ez)
                    """
    ),
    "args_opencl": Template(
        """
                        int NX,
                        int NY,
                        int NZ,
                        int MAXPOLES,
                        __global const unsigned int* restrict ID,
                        __global const $REAL* restrict Ex,
                        __global const $REAL* restrict Ey,
                        __global const $REAL* restrict Ez,
                        __global const $COMPLEX* restrict updatecoeffsdispersive,
                        __global $COMPLEX* restrict Tx,
                        __global $COMPLEX* restrict Ty,
                        __global $COMPLEX* restrict Tz
                    """
    ),
    "args_metal": Template(
        """
                kernel void update_electric_dispersive_B(device const int& NX,
                                            device const int& NY,
                                            device const int& NZ,
                                            device const int& MAXPOLES,
                                            device const $COMPLEX* updatecoeffsdispersive,
                                            device $COMPLEX* Tx,
                                            device $COMPLEX* Ty,
                                            device $COMPLEX* Tz,
                                            device const uint* ID,
                                            device const $REAL* Ex,
                                            device const $REAL* Ey,
                                            device const $REAL* Ez,
                                            uint i [[thread_position_in_grid]])
                    """
    ),
    "func": Template(
        """
    // Electric field updates - dispersive materials - part B of updates to electric
    //                              field values when dispersive materials
    //                              (with multiple poles) are present.
    //
    //  Args:
    //      NX, NY, NZ: Number of cells of the model domain.
    //      MAXPOLES: Maximum number of dispersive material poles present in model.
    //      updatedispersivecoeffs, T, ID, E, H: Access to update coefficients,
    //                                              dispersive, ID and field
    //                                              component arrays.

    $CUDA_IDX

    // Convert the linear index to subscripts for 3D field arrays
    size_t field_plane = (size_t)$NY_FIELDS * (size_t)$NZ_FIELDS;
    size_t yz_fields = (size_t)i % field_plane;
    int x = (int)((size_t)i / field_plane);
    int y = (int)(yz_fields / (size_t)$NZ_FIELDS);
    int z = (int)(yz_fields % (size_t)$NZ_FIELDS);

    // Convert the linear index to subscripts for 4D material ID array
    size_t ID_plane = (size_t)$NY_ID * (size_t)$NZ_ID;
    size_t ID_offset = (size_t)i % ((size_t)$NX_ID * ID_plane);
    int x_ID = (int)(ID_offset / ID_plane);
    int y_ID = (int)((ID_offset % ID_plane) / (size_t)$NZ_ID);
    int z_ID = (int)((ID_offset % ID_plane) % (size_t)$NZ_ID);

    // Convert the linear index to subscripts for 4D dispersive array
    size_t T_plane = (size_t)$NY_T * (size_t)$NZ_T;
    size_t T_offset = (size_t)i % ((size_t)$NX_T * T_plane);
    int x_T = (int)(T_offset / T_plane);
    int y_T = (int)((T_offset % T_plane) / (size_t)$NZ_T);
    int z_T = (int)((T_offset % T_plane) % (size_t)$NZ_T);

#if MODE2D == -1 || MODE2D == 0 || MODE2D == 4 || MODE2D == 5
    // Ex component (live in 3D, TMx, TEy, TEz)
    if ((NY != 1 || NZ != 1) && x >= 0 && x < NX && y > 0 && y < NY && z > 0 && z < NZ) {
        int materialEx = ID[IDX4D_ID(0,x_ID,y_ID,z_ID)];
        for (int pole = 0; pole < MAXPOLES; pole++) {
            Tx[IDX4D_T(pole,x_T,y_T,z_T)] = GPRMAX_CSUB(
                Tx[IDX4D_T(pole,x_T,y_T,z_T)],
                GPRMAX_CRMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEx,2+(pole*3))], Ex[IDX3D_FIELDS(x,y,z)]));
        }
    }
#endif

#if MODE2D == -1 || MODE2D == 1 || MODE2D == 3 || MODE2D == 5
    // Ey component (live in 3D, TMy, TEx, TEz)
    if ((NX != 1 || NZ != 1) && x > 0 && x < NX && y >= 0 && y < NY && z > 0 && z < NZ) {
        int materialEy = ID[IDX4D_ID(1,x_ID,y_ID,z_ID)];
        for (int pole = 0; pole < MAXPOLES; pole++) {
            Ty[IDX4D_T(pole,x_T,y_T,z_T)] = GPRMAX_CSUB(
                Ty[IDX4D_T(pole,x_T,y_T,z_T)],
                GPRMAX_CRMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEy,2+(pole*3))], Ey[IDX3D_FIELDS(x,y,z)]));
        }
    }
#endif

#if MODE2D == -1 || MODE2D == 2 || MODE2D == 3 || MODE2D == 4
    // Ez component (live in 3D, TMz, TEx, TEy)
    if ((NX != 1 || NY != 1) && x > 0 && x < NX && y > 0 && y < NY && z >= 0 && z < NZ) {
        int materialEz = ID[IDX4D_ID(2,x_ID,y_ID,z_ID)];
        for (int pole = 0; pole < MAXPOLES; pole++) {
            Tz[IDX4D_T(pole,x_T,y_T,z_T)] = GPRMAX_CSUB(
                Tz[IDX4D_T(pole,x_T,y_T,z_T)],
                GPRMAX_CRMUL(updatecoeffsdispersive[IDX2D_MATDISP(materialEz,2+(pole*3))], Ez[IDX3D_FIELDS(x,y,z)]));
        }
    }
#endif
    """
    ),
}
