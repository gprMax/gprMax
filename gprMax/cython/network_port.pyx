# cython: cdivision=True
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

from gprMax.config cimport float_or_double, float_or_double_complex


cpdef double update_rational_network_terminal(
    int i,
    int j,
    int k,
    double dl,
    double area,
    double source_coefficient,
    double denominator,
    double alpha,
    double conductance,
    double capacitance,
    double dt,
    double voltage_old,
    double generator_old,
    double generator_new,
    double generator_half,
    float_or_double_complex[::1] exp_half,
    float_or_double_complex[::1] coeff_half_new,
    float_or_double_complex[::1] coeff_half_old,
    float_or_double_complex[::1] exp_full,
    float_or_double_complex[::1] coeff_full_new,
    float_or_double_complex[::1] coeff_full_old,
    float_or_double_complex[::1] states,
    float_or_double[:, :, ::1] electric,
    int axis=0,
    int span=1,
    const int[:, :] volume_edges=None,
    const double[:] volume_weights=None,
):
    """Correct one terminal's provisional field and advance its sparse states once."""

    cdef Py_ssize_t pole_index
    cdef double history
    cdef double voltage_new
    cdef double current_half
    cdef double input_old
    cdef double input_new
    cdef float_or_double_complex state_old
    cdef int edge, count = abs(span)
    cdef int di = axis == 0, dj = axis == 1, dk = axis == 2
    cdef double mean = 0.0, correction

    input_old = voltage_old - generator_old
    history = (
        (conductance / 2.0 - capacitance / dt) * voltage_old
        - conductance * generator_half
        - capacitance * (generator_new - generator_old) / dt
    )
    for pole_index in range(states.shape[0]):
        state_old = (
            exp_half[pole_index] * states[pole_index]
            + coeff_half_old[pole_index] * input_old
            - coeff_half_new[pole_index] * generator_new
        )
        history = history + state_old.real

    if volume_edges is not None:
        # The weights sum to one in each axial cut. dl spans all cuts.
        # Solve the same scalar recurrence once, then distribute its current.
        if (volume_weights is None or volume_edges.shape[1] != 3
                or volume_edges.shape[0] != volume_weights.shape[0] or span <= 0):
            raise ValueError("Invalid volume terminal dimensions")
        for edge in range(volume_edges.shape[0]):
            i, j, k = volume_edges[edge, 0], volume_edges[edge, 1], volume_edges[edge, 2]
            mean += volume_weights[edge] * electric[i, j, k]
        current_half = (history - alpha * dl * mean / count) / denominator
        correction = source_coefficient * current_half / area
        voltage_new = 0.0
        for edge in range(volume_edges.shape[0]):
            i, j, k = volume_edges[edge, 0], volume_edges[edge, 1], volume_edges[edge, 2]
            electric[i, j, k] += correction * volume_weights[edge]
            voltage_new -= volume_weights[edge] * electric[i, j, k]
        voltage_new *= dl / count
    elif span == 1:
        electric[i, j, k] = (
            electric[i, j, k] + source_coefficient * history / area
        ) / denominator
        voltage_new = -dl * electric[i, j, k]
    else:
        # dl is the total length. The oriented mean couples to one circuit
        # current, which crosses each edge of this series path.
        for edge in range(count):
            mean += electric[i + di * edge, j + dj * edge, k + dk * edge]
        mean /= span
        correction = (mean + source_coefficient * history / area) / denominator - mean
        if span < 0:
            correction = -correction
        voltage_new = 0.0
        for edge in range(count):
            electric[i + di * edge, j + dj * edge, k + dk * edge] += correction
            voltage_new -= electric[i + di * edge, j + dj * edge, k + dk * edge]
        voltage_new *= dl / span
    current_half = alpha * voltage_new + history
    input_new = voltage_new - generator_new

    for pole_index in range(states.shape[0]):
        state_old = states[pole_index]
        states[pole_index] = (
            exp_full[pole_index] * state_old
            + coeff_full_new[pole_index] * input_new
            + coeff_full_old[pole_index] * input_old
        )

    return current_half
