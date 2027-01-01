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
 
store_outputs = {
    "args_cuda": Template(
        """
                                __global__ void store_outputs(int NRX,
                                                    int iteration,
                                                    const int* __restrict__ rxcoords,
                                                    $REAL* __restrict__ rxs,
                                                    const $REAL* __restrict__ Ex,
                                                    const $REAL* __restrict__ Ey,
                                                    const $REAL* __restrict__ Ez,
                                                    const $REAL* __restrict__ Hx,
                                                    const $REAL* __restrict__ Hy,
                                                    const $REAL* __restrict__ Hz)
                                """
    ),
    "args_opencl": Template(
        """
                                    int NRX,
                                    int iteration,
                                    __global const int* restrict rxcoords,
                                    __global $REAL* restrict rxs,
                                    __global const $REAL* restrict Ex,
                                    __global const $REAL* restrict Ey,
                                    __global const $REAL* restrict Ez,
                                    __global const $REAL* restrict Hx,
                                    __global const $REAL* restrict Hy,
                                    __global const $REAL* restrict Hz
                                    """
    ),
    "args_metal": Template(
        """
                               kernel void store_outputs(device const int& NRX,
                                                    device const int& iteration,
                                                    device const int* rxcoords,
                                                    device $REAL* rxs,
                                                    device const $REAL* Ex,
                                                    device const $REAL* Ey,
                                                    device const $REAL* Ez,
                                                    device const $REAL* Hx,
                                                    device const $REAL* Hy,
                                                    device const $REAL* Hz,
                                                    uint i [[thread_position_in_grid]])
                                """
    ),
    "func": Template(
        """
    // Stores field component values for every receiver in the model.
    //
    // Args:
    //    NRX: total number of receivers in the model.
    //    rxs: array to store field components for receivers - rows
    //          are field components; columns are iterations; pages are receiver.
 
    $CUDA_IDX
 
    if (i < NRX) {
        int x, y, z;
        x = rxcoords[IDX2D_RXCOORDS(i,0)];
        y = rxcoords[IDX2D_RXCOORDS(i,1)];
        z = rxcoords[IDX2D_RXCOORDS(i,2)];
        rxs[IDX3D_RXS(0,iteration,i)] = Ex[IDX3D_FIELDS(x,y,z)];
        rxs[IDX3D_RXS(1,iteration,i)] = Ey[IDX3D_FIELDS(x,y,z)];
        rxs[IDX3D_RXS(2,iteration,i)] = Ez[IDX3D_FIELDS(x,y,z)];
        rxs[IDX3D_RXS(3,iteration,i)] = Hx[IDX3D_FIELDS(x,y,z)];
        rxs[IDX3D_RXS(4,iteration,i)] = Hy[IDX3D_FIELDS(x,y,z)];
        rxs[IDX3D_RXS(5,iteration,i)] = Hz[IDX3D_FIELDS(x,y,z)];
    }
"""
    ),
}

store_current_outputs = {
    "args_cuda": Template(
        """
                                __global__ void store_current_outputs(int NCURRENT,
                                                    int iteration,
                                                    const int* __restrict__ rxcurrentinfo,
                                                    $REAL *rxcurrents,
                                                    $REAL dx,
                                                    $REAL dy,
                                                    $REAL dz,
                                                    const $REAL* __restrict__ Hx,
                                                    const $REAL* __restrict__ Hy,
                                                    const $REAL* __restrict__ Hz)
                                """
    ),
    "args_opencl": Template(
        """
                                    int NCURRENT,
                                    int iteration,
                                    __global const int* restrict rxcurrentinfo,
                                    __global $REAL *rxcurrents,
                                    $REAL dx,
                                    $REAL dy,
                                    $REAL dz,
                                    __global const $REAL* restrict Hx,
                                    __global const $REAL* restrict Hy,
                                    __global const $REAL* restrict Hz
                                    """
    ),
    "args_metal": Template(
        """
                               kernel void store_current_outputs(device const int& NCURRENT,
                                                    device const int& iteration,
                                                    device const int* rxcurrentinfo,
                                                    device $REAL* rxcurrents,
                                                    device const $REAL& dx,
                                                    device const $REAL& dy,
                                                    device const $REAL& dz,
                                                    device const $REAL* Hx,
                                                    device const $REAL* Hy,
                                                    device const $REAL* Hz,
                                                    uint i [[thread_position_in_grid]])
                                """
    ),
    "func": Template(
        """
    // Stores only explicitly requested Ampere-loop current components. Each
    // row of rxcurrentinfo is x, y, z, component (0=Ix, 1=Iy, 2=Iz), then
    // the four FDTDGrid.current_loop_weights().

    $CUDA_IDX

    if (i < NCURRENT) {
        int x = rxcurrentinfo[8 * i];
        int y = rxcurrentinfo[8 * i + 1];
        int z = rxcurrentinfo[8 * i + 2];
        int component = rxcurrentinfo[8 * i + 3];
        int a0 = rxcurrentinfo[8 * i + 4];
        int a1 = rxcurrentinfo[8 * i + 5];
        int b0 = rxcurrentinfo[8 * i + 6];
        int b1 = rxcurrentinfo[8 * i + 7];
        // The lower weight is zero on a domain minimum, so clamp its index.
        int xl = x > 0 ? x - 1 : 0;
        int yl = y > 0 ? y - 1 : 0;
        int zl = z > 0 ? z - 1 : 0;
        $REAL current;

        if (component == 0) {
            current = dy * (b0 * Hy[IDX3D_FIELDS(x,y,zl)] - b1 * Hy[IDX3D_FIELDS(x,y,z)])
                    + dz * (a1 * Hz[IDX3D_FIELDS(x,y,z)] - a0 * Hz[IDX3D_FIELDS(x,yl,z)]);
        }
        else if (component == 1) {
            current = dx * (a1 * Hx[IDX3D_FIELDS(x,y,z)] - a0 * Hx[IDX3D_FIELDS(x,y,zl)])
                    + dz * (b0 * Hz[IDX3D_FIELDS(xl,y,z)] - b1 * Hz[IDX3D_FIELDS(x,y,z)]);
        }
        else {
            current = dx * (b0 * Hx[IDX3D_FIELDS(x,yl,z)] - b1 * Hx[IDX3D_FIELDS(x,y,z)])
                    + dy * (a1 * Hy[IDX3D_FIELDS(x,y,z)] - a0 * Hy[IDX3D_FIELDS(xl,y,z)]);
        }
        rxcurrents[iteration * NCURRENT + i] = current;
    }
"""
    ),
}

