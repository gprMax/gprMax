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

"""Shared CUDA/OpenCL/Metal kernel for sparse rational-network terminals."""

from string import Template

from gprMax.cuda_opencl.terminal import (
    CORRECT_FIELD,
    DECODE_AXIS,
    MEAN_FIELD,
    volume_correct,
    volume_sum,
)

update_rational_network = {
    "args_cuda": Template(
        """
        __global__ void update_rational_network(
            int NTERMINALS,
            int iteration,
            $REAL dt,
            const int* __restrict__ info,
            const $REAL* __restrict__ params,
            const $REAL* __restrict__ waveform_whole,
            const $REAL* __restrict__ waveform_half,
            $REAL* voltage,
            $REAL* current,
            const $REAL* __restrict__ exp_half_real,
            const $REAL* __restrict__ exp_half_imag,
            const $REAL* __restrict__ coeff_half_new_real,
            const $REAL* __restrict__ coeff_half_new_imag,
            const $REAL* __restrict__ coeff_half_old_real,
            const $REAL* __restrict__ coeff_half_old_imag,
            const $REAL* __restrict__ exp_full_real,
            const $REAL* __restrict__ exp_full_imag,
            const $REAL* __restrict__ coeff_full_new_real,
            const $REAL* __restrict__ coeff_full_new_imag,
            const $REAL* __restrict__ coeff_full_old_real,
            const $REAL* __restrict__ coeff_full_old_imag,
            $REAL* state_real,
            $REAL* state_imag,
            $REAL* Ex,
            $REAL* Ey,
            $REAL* Ez)
        """
    ),
    "args_opencl": Template(
        """
            int NTERMINALS,
            int iteration,
            $REAL dt,
            __global const int* restrict info,
            __global const $REAL* restrict params,
            __global const $REAL* restrict waveform_whole,
            __global const $REAL* restrict waveform_half,
            __global $REAL* voltage,
            __global $REAL* current,
            __global const $REAL* restrict exp_half_real,
            __global const $REAL* restrict exp_half_imag,
            __global const $REAL* restrict coeff_half_new_real,
            __global const $REAL* restrict coeff_half_new_imag,
            __global const $REAL* restrict coeff_half_old_real,
            __global const $REAL* restrict coeff_half_old_imag,
            __global const $REAL* restrict exp_full_real,
            __global const $REAL* restrict exp_full_imag,
            __global const $REAL* restrict coeff_full_new_real,
            __global const $REAL* restrict coeff_full_new_imag,
            __global const $REAL* restrict coeff_full_old_real,
            __global const $REAL* restrict coeff_full_old_imag,
            __global $REAL* state_real,
            __global $REAL* state_imag,
            __global $REAL* Ex,
            __global $REAL* Ey,
            __global $REAL* Ez
        """
    ),
    "args_metal": Template(
        """
        kernel void update_rational_network(
            device const int& NTERMINALS,
            device const int& iteration,
            device const $REAL& dt,
            device const int* info,
            device const $REAL* params,
            device const $REAL* waveform_whole,
            device const $REAL* waveform_half,
            device $REAL* voltage,
            device $REAL* current,
            device const $REAL* exp_half_real,
            device const $REAL* exp_half_imag,
            device const $REAL* coeff_half_new_real,
            device const $REAL* coeff_half_new_imag,
            device const $REAL* coeff_half_old_real,
            device const $REAL* coeff_half_old_imag,
            device const $REAL* exp_full_real,
            device const $REAL* exp_full_imag,
            device const $REAL* coeff_full_new_real,
            device const $REAL* coeff_full_new_imag,
            device const $REAL* coeff_full_old_real,
            device const $REAL* coeff_full_old_imag,
            device $REAL* state_real,
            device $REAL* state_imag,
            device $REAL* Ex,
            device $REAL* Ey,
            device $REAL* Ez,
            uint i [[thread_position_in_grid]])
        """
    ),
    "func": Template(
        """
    $CUDA_IDX

    if (i < NTERMINALS) {
        size_t terminal = (size_t)i;
        size_t info_offset = terminal * (size_t)$NY_RNINFO;
        size_t params_offset = terminal * (size_t)$NY_RNPARAMS;
        int x = info[info_offset + 0];
        int y = info[info_offset + 1];
        int z = info[info_offset + 2];
        int polarisation = info[info_offset + 3];
        """
        + DECODE_AXIS
        + """
        int pole_offset = info[info_offset + 4];
        int pole_count = info[info_offset + 5];

        $REAL dl = params[params_offset + 0];
        $REAL area = params[params_offset + 1];
        $REAL source_coefficient = params[params_offset + 2];
        $REAL denominator = params[params_offset + 3];
        $REAL alpha = params[params_offset + 4];
        $REAL conductance = params[params_offset + 5];
        $REAL capacitance = params[params_offset + 6];

        size_t whole_offset = terminal * (size_t)$NY_RNWAVEWHOLE;
        size_t half_offset = terminal * (size_t)$NY_RNWAVEHALF;
        size_t voltage_offset = terminal * (size_t)$NY_RNVOLTAGE;
        size_t current_offset = terminal * (size_t)$NY_RNCURRENT;
        $REAL voltage_old = voltage[voltage_offset + iteration];
        $REAL generator_old = waveform_whole[whole_offset + iteration];
        $REAL generator_new = waveform_whole[whole_offset + iteration + 1];
        $REAL generator_half = waveform_half[half_offset + iteration];
        $REAL input_old = voltage_old - generator_old;
        $REAL history =
            (conductance / ($REAL)2.0 - capacitance / dt) * voltage_old
            - conductance * generator_half
            - capacitance * (generator_new - generator_old) / dt;

        for (int local_pole = 0; local_pole < pole_count; local_pole++) {
            int p = pole_offset + local_pole;
            $REAL half_real =
                exp_half_real[p] * state_real[p]
                - exp_half_imag[p] * state_imag[p]
                + coeff_half_old_real[p] * input_old
                - coeff_half_new_real[p] * generator_new;
            history += half_real;
        }

        $REAL voltage_new;
        if (x < 0) {
            // A volume contributes one scalar constraint, regardless of the
            // number of edges. Current flows into the load, out of the field.
            $REAL weighted_field;
        """
        + volume_sum("info", "params")
        + """
            $REAL amps = (history - alpha * dl * weighted_field / edge_count) / denominator;
            $REAL correction = source_coefficient * amps / area;
        """
        + volume_correct("info", "params")
        + volume_sum("info", "params")
        + """
            // Use the actual stored fields, including precision rounding.
            voltage_new = -(dl / edge_count) * weighted_field;
        }
        else {
            // Only the oriented mean couples to the circuit. Preserve the
            // differences between edges when applying the common current.
        """
        + MEAN_FIELD
        + """
            $REAL electric = (direction * mean_field + source_coefficient * history / area) / denominator;
            if (edge_count == 1) {
                size_t field_index = IDX3D_FIELDS(x,y,z);
                if (polarisation == 0) Ex[field_index] = direction * electric;
                else if (polarisation == 1) Ey[field_index] = direction * electric;
                else Ez[field_index] = direction * electric;
            }
            else {
                $REAL correction = direction * electric - mean_field;
        """
        + CORRECT_FIELD
        + """
            }
            voltage_new = -dl * electric;
        }
        $REAL input_new = voltage_new - generator_new;
        voltage[voltage_offset + iteration + 1] = voltage_new;
        current[current_offset + iteration] = alpha * voltage_new + history;

        for (int local_pole = 0; local_pole < pole_count; local_pole++) {
            int p = pole_offset + local_pole;
            $REAL old_real = state_real[p];
            $REAL old_imag = state_imag[p];
            state_real[p] =
                exp_full_real[p] * old_real - exp_full_imag[p] * old_imag
                + coeff_full_new_real[p] * input_new
                + coeff_full_old_real[p] * input_old;
            state_imag[p] =
                exp_full_real[p] * old_imag + exp_full_imag[p] * old_real
                + coeff_full_new_imag[p] * input_new
                + coeff_full_old_imag[p] * input_old;
        }
    }
"""
    ),
}
