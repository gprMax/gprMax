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

"""Shared CUDA/OpenCL/Metal kernels for transmission-line feeds.

One work-item owns one complete one-dimensional line. The coupled line has
only a small number of active cells, so a serial loop within a work-item is
both cheaper and easier to keep numerically consistent with the CPU source
than coordinating a workgroup for each line.
"""

from string import Template

from gprMax.cuda_opencl.terminal import (
    CORRECT_FIELD,
    DECODE_AXIS,
    MEAN_FIELD,
    volume_correct,
    volume_sum,
)

update_transmission_line_magnetic = {
    "args_cuda": Template(
        """
        __global__ void update_transmission_line_magnetic(
            int NTL,
            int iteration,
            $REAL dx,
            $REAL dy,
            $REAL dz,
            $REAL line_coefficient,
            const int* __restrict__ tl_info,
            const $REAL* __restrict__ resistance,
            const $REAL* __restrict__ waveform_half,
            const $REAL* __restrict__ voltage,
            $REAL* current,
            $REAL* Vtotal,
            $REAL* Itotal,
            const $REAL* __restrict__ Hx,
            const $REAL* __restrict__ Hy,
            const $REAL* __restrict__ Hz)
        """
    ),
    "args_opencl": Template(
        """
            int NTL,
            int iteration,
            $REAL dx,
            $REAL dy,
            $REAL dz,
            $REAL line_coefficient,
            __global const int* restrict tl_info,
            __global const $REAL* restrict resistance,
            __global const $REAL* restrict waveform_half,
            __global const $REAL* restrict voltage,
            __global $REAL* current,
            __global $REAL* Vtotal,
            __global $REAL* Itotal,
            __global const $REAL* restrict Hx,
            __global const $REAL* restrict Hy,
            __global const $REAL* restrict Hz
        """
    ),
    "args_metal": Template(
        """
        kernel void update_transmission_line_magnetic(
            device const int& NTL,
            device const int& iteration,
            device const $REAL& dx,
            device const $REAL& dy,
            device const $REAL& dz,
            device const $REAL& line_coefficient,
            device const int* tl_info,
            device const $REAL* resistance,
            device const $REAL* waveform_half,
            device const $REAL* voltage,
            device $REAL* current,
            device $REAL* Vtotal,
            device $REAL* Itotal,
            device const $REAL* Hx,
            device const $REAL* Hy,
            device const $REAL* Hz,
            uint i [[thread_position_in_grid]])
        """
    ),
    "func": Template(
        """
    // tl_info columns: x, y, z, encoded axis, state offset, line length,
    // source position and antenna position. The excitation window gates only
    // the precomputed drive. The passive line stays coupled on every step.

    $CUDA_IDX

    if (i < NTL) {
        int x = tl_info[i * $NY_TLINFO + 0];
        int y = tl_info[i * $NY_TLINFO + 1];
        int z = tl_info[i * $NY_TLINFO + 2];
        int polarisation = tl_info[i * $NY_TLINFO + 3];
        """
        + DECODE_AXIS
        + """
        int offset = tl_info[i * $NY_TLINFO + 4];
        int nl = tl_info[i * $NY_TLINFO + 5];
        int srcpos = tl_info[i * $NY_TLINFO + 6];
        int antpos = tl_info[i * $NY_TLINFO + 7];
        int antenna = offset + antpos;

        // Store before refreshing the current, even outside the drive window.
        // The bulk H update leaves the line unchanged, so this matches the
        // CPU's start-of-step sample without an extra device-kernel launch.
        Vtotal[i * $NY_TLOUTPUTS + iteration] = voltage[antenna];
        Itotal[i * $NY_TLOUTPUTS + iteration] = current[antenna];

        // A matched volume terminal advances its entire state in the E stage.
        if (x >= 0) {
            // Average the oriented Ampere loops along the same series path.
            $REAL loop_sum = 0;
            for (int edge = 0; edge < edge_count; ++edge) {
                if (polarisation == 0) {
                    if (y != 0 && z != 0)
                        loop_sum += dy * (Hy[IDX3D_FIELDS(x,y,z-1)] - Hy[IDX3D_FIELDS(x,y,z)]) +
                                    dz * (Hz[IDX3D_FIELDS(x,y,z)] - Hz[IDX3D_FIELDS(x,y-1,z)]);
                    ++x;
                }
                else if (polarisation == 1) {
                    if (x != 0 && z != 0)
                        loop_sum += dx * (Hx[IDX3D_FIELDS(x,y,z)] - Hx[IDX3D_FIELDS(x,y,z-1)]) +
                                    dz * (Hz[IDX3D_FIELDS(x-1,y,z)] - Hz[IDX3D_FIELDS(x,y,z)]);
                    ++y;
                }
                else {
                    if (x != 0 && y != 0)
                        loop_sum += dx * (Hx[IDX3D_FIELDS(x,y-1,z)] - Hx[IDX3D_FIELDS(x,y,z)]) +
                                    dy * (Hy[IDX3D_FIELDS(x,y,z)] - Hy[IDX3D_FIELDS(x-1,y,z)]);
                    ++z;
                }
            }
            current[antenna] = direction * loop_sum / edge_count;

            // Advance all non-terminal transmission-line current samples.
            for (int linepos = 0; linepos < nl - 1; linepos++) {
                int pos = offset + linepos;
                current[pos] -= (line_coefficient / resistance[i]) *
                    (voltage[pos + 1] - voltage[pos]);
            }
            current[offset + srcpos - 1] +=
                (line_coefficient / resistance[i]) *
                waveform_half[i * $NY_TLWAVES + iteration];
        }
    }
"""
    ),
}


update_transmission_line_electric = {
    "args_cuda": Template(
        """
        __global__ void update_transmission_line_electric(
            int NTL,
            int iteration,
            $REAL dx,
            $REAL dy,
            $REAL dz,
            $REAL line_coefficient,
            $REAL abc_coefficient,
            const int* __restrict__ tl_info,
            const $REAL* __restrict__ resistance,
            const $REAL* __restrict__ waveform_whole,
            $REAL* voltage,
            $REAL* current,
            $REAL* abcv0,
            $REAL* abcv1,
            $REAL* Ex,
            $REAL* Ey,
            $REAL* Ez)
        """
    ),
    "args_opencl": Template(
        """
            int NTL,
            int iteration,
            $REAL dx,
            $REAL dy,
            $REAL dz,
            $REAL line_coefficient,
            $REAL abc_coefficient,
            __global const int* restrict tl_info,
            __global const $REAL* restrict resistance,
            __global const $REAL* restrict waveform_whole,
            __global $REAL* voltage,
            __global $REAL* current,
            __global $REAL* abcv0,
            __global $REAL* abcv1,
            __global $REAL* Ex,
            __global $REAL* Ey,
            __global $REAL* Ez
        """
    ),
    "args_metal": Template(
        """
        kernel void update_transmission_line_electric(
            device const int& NTL,
            device const int& iteration,
            device const $REAL& dx,
            device const $REAL& dy,
            device const $REAL& dz,
            device const $REAL& line_coefficient,
            device const $REAL& abc_coefficient,
            device const int* tl_info,
            device const $REAL* resistance,
            device const $REAL* waveform_whole,
            device $REAL* voltage,
            device $REAL* current,
            device $REAL* abcv0,
            device $REAL* abcv1,
            device $REAL* Ex,
            device $REAL* Ey,
            device $REAL* Ez,
            uint i [[thread_position_in_grid]])
        """
    ),
    "func": Template(
        """
    $CUDA_IDX

    // Advance every line on every step in CPU source order. The last of
    // several coincident terminals writes the final field value, while all
    // their private line states keep evolving when the drive is zero.
    if (i == 0) {
        for (int source = 0; source < NTL; source++) {
            int x = tl_info[source * $NY_TLINFO + 0];
            int y = tl_info[source * $NY_TLINFO + 1];
            int z = tl_info[source * $NY_TLINFO + 2];
            int polarisation = tl_info[source * $NY_TLINFO + 3];
        """
        + DECODE_AXIS
        + """
            int offset = tl_info[source * $NY_TLINFO + 4];
            int nl = tl_info[source * $NY_TLINFO + 5];
            int srcpos = tl_info[source * $NY_TLINFO + 6];
            int antpos = tl_info[source * $NY_TLINFO + 7];

            if (x < 0) {
                // One matched Thevenin port across the complete weighted gap.
                // waveform_whole supplies 2 Vinc at n+1/2 for a volume feed.
                int antenna = offset + antpos;
                $REAL weighted_field;
        """
        + volume_sum("tl_info", "resistance")
        + """
                $REAL step = polarisation == 0 ? dx : (polarisation == 1 ? dy : dz);
                $REAL free_voltage = -step * weighted_field;
                $REAL coefficient = abcv0[source];
                $REAL beta = step * resistance[z] * coefficient;
                $REAL generator = waveform_whole[source * $NY_TLWAVES + iteration];
                $REAL amps = (generator - (free_voltage + voltage[antenna]) / 2) /
                             (resistance[source] + beta / 2);
                $REAL correction = -coefficient * amps;
                current[antenna] = amps;
                voltage[antenna] = free_voltage + beta * amps;
        """
        + volume_correct("tl_info", "resistance")
        + """
                continue;
            }

            for (int linepos = 1; linepos < nl; linepos++) {
                int pos = offset + linepos;
                voltage[pos] -= resistance[source] * line_coefficient *
                    (current[pos] - current[pos - 1]);
            }
            voltage[offset + srcpos] +=
                line_coefficient * waveform_whole[source * $NY_TLWAVES + iteration];

            // First-order absorbing boundary at the remote end of the line.
            $REAL boundary_voltage = abc_coefficient *
                (voltage[offset + 1] - abcv0[source]) + abcv1[source];
            voltage[offset] = boundary_voltage;
            abcv0[source] = boundary_voltage;
            abcv1[source] = voltage[offset + 1];

            $REAL terminal_voltage = direction * voltage[offset + antpos];
            if (edge_count > 1) {
        """
        + MEAN_FIELD
        + """
                $REAL step = polarisation == 0 ? dx : (polarisation == 1 ? dy : dz);
                $REAL correction = -terminal_voltage / (step * edge_count) - mean_field;
        """
        + CORRECT_FIELD
        + """
            }
            else if (polarisation == 0) {
                Ex[IDX3D_FIELDS(x,y,z)] = -terminal_voltage / dx;
            }
            else if (polarisation == 1) {
                Ey[IDX3D_FIELDS(x,y,z)] = -terminal_voltage / dy;
            }
            else {
                Ez[IDX3D_FIELDS(x,y,z)] = -terminal_voltage / dz;
            }
        }
    }
"""
    ),
}
