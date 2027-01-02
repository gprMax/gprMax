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

from gprMax.cuda_opencl.terminal import (
    CORRECT_FIELD,
    DECODE_AXIS,
    MEAN_FIELD,
    volume_correct,
    volume_sum,
)

update_hertzian_dipole = {
    "args_cuda": Template(
        """
                                        __global__ void update_hertzian_dipole(int NHERTZDIPOLE,
                                            int iteration,
                                            $REAL dx,
                                            $REAL dy,
                                            $REAL dz,
                                            const int* __restrict__ srcinfo1,
                                            const $REAL* __restrict__ srcinfo2,
                                            const $REAL* __restrict__ srcwaveforms,
                                            const unsigned int* __restrict__ ID,
                                            $REAL* __restrict__ Ex,
                                            $REAL* __restrict__ Ey,
                                            $REAL* __restrict__ Ez)
                                        """
    ),
    "args_opencl": Template(
        """
                                            int NHERTZDIPOLE,
                                            int iteration,
                                            $REAL dx,
                                            $REAL dy,
                                            $REAL dz,
                                            __global const int* restrict srcinfo1,
                                            __global const $REAL* restrict srcinfo2,
                                            __global const $REAL* restrict srcwaveforms,
                                            __global const unsigned int* restrict ID,
                                            __global $REAL* restrict Ex,
                                            __global $REAL* restrict Ey,
                                            __global $REAL* restrict Ez
                                        """
    ),
    "args_metal": Template(
        """
                                        kernel void update_hertzian_dipole(device const int& NHERTZDIPOLE,
                                            device const int& iteration,
                                            device const $REAL& dx,
                                            device const $REAL& dy,
                                            device const $REAL& dz,
                                            device const int* srcinfo1,
                                            device const $REAL* srcinfo2,
                                            device const $REAL* srcwaveforms,
                                            device const uint* ID,
                                            device $REAL* Ex,
                                            device $REAL* Ey,
                                            device $REAL* Ez,
                                            uint i [[thread_position_in_grid]])
                                        """
    ),
    "func": Template(
        """
    // Updates electric field values for Hertzian dipole sources.
    //
    //  Args:
    //      NHERTZDIPOLE: Total number of Hertzian dipoles in the model.
    //      iteration: Iteration number of simulation.
    //      dx, dy, dz: Spatial discretisations.
    //      srcinfo1: Source cell coordinates and polarisation information.
    //      srcinfo2: Other source information, e.g. length, resistance etc...
    //      srcwaveforms: Source waveform values.
    //      ID, E: Access to ID and field component arrays.

    $CUDA_IDX

    // Coincident sources may share a field component. One work-item applies
    // the list in CPU order, so no contribution can overwrite another in flight.
    if (i == 0) {
        for (int source = 0; source < NHERTZDIPOLE; ++source) {

            $REAL dl;
            int x, y, z, polarisation;

            x = srcinfo1[IDX2D_SRCINFO(source,0)];
            y = srcinfo1[IDX2D_SRCINFO(source,1)];
            z = srcinfo1[IDX2D_SRCINFO(source,2)];
            polarisation = srcinfo1[IDX2D_SRCINFO(source,3)];
            dl = srcinfo2[source];

            // Precompute reciprocal of cell volume to avoid per-branch division
            $REAL vol_inv = 1 / (dx * dy * dz);

            // 'x' polarised source
            if (polarisation == 0) {
                int materialEx = ID[IDX4D_ID(0,x,y,z)];
                Ex[IDX3D_FIELDS(x,y,z)] = Ex[IDX3D_FIELDS(x,y,z)] - updatecoeffsE[IDX2D_MAT(materialEx,4)] *
                                            srcwaveforms[IDX2D_SRCWAVES(source,iteration)] * dl * vol_inv;
            }

            // 'y' polarised source
            else if (polarisation == 1) {
                int materialEy = ID[IDX4D_ID(1,x,y,z)];
                Ey[IDX3D_FIELDS(x,y,z)] = Ey[IDX3D_FIELDS(x,y,z)] - updatecoeffsE[IDX2D_MAT(materialEy,4)] *
                                            srcwaveforms[IDX2D_SRCWAVES(source,iteration)] * dl * vol_inv;
            }

            // 'z' polarised source
            else if (polarisation == 2) {
                int materialEz = ID[IDX4D_ID(2,x,y,z)];
                Ez[IDX3D_FIELDS(x,y,z)] = Ez[IDX3D_FIELDS(x,y,z)] - updatecoeffsE[IDX2D_MAT(materialEz,4)] *
                                            srcwaveforms[IDX2D_SRCWAVES(source,iteration)] * dl * vol_inv;
            }
        }
    }
"""
    ),
}

update_magnetic_dipole = {
    "args_cuda": Template(
        """
                                        __global__ void update_magnetic_dipole(int NMAGDIPOLE,
                                            int iteration,
                                            $REAL dx,
                                            $REAL dy,
                                            $REAL dz,
                                            const int* __restrict__ srcinfo1,
                                            const $REAL* __restrict__ srcinfo2,
                                            const $REAL* __restrict__ srcwaveforms,
                                            const unsigned int* __restrict__ ID,
                                            $REAL* __restrict__ Hx,
                                            $REAL* __restrict__ Hy,
                                            $REAL* __restrict__ Hz)
                                        """
    ),
    "args_opencl": Template(
        """
                                            int NMAGDIPOLE,
                                            int iteration,
                                            $REAL dx,
                                            $REAL dy,
                                            $REAL dz,
                                            __global const int* restrict srcinfo1,
                                            __global const $REAL* restrict srcinfo2,
                                            __global const $REAL* restrict srcwaveforms,
                                            __global const unsigned int* restrict ID,
                                            __global $REAL* restrict Hx,
                                            __global $REAL* restrict Hy,
                                            __global $REAL* restrict Hz
                                        """
    ),
    "args_metal": Template(
        """
                                        kernel void update_magnetic_dipole(device const int& NMAGDIPOLE,
                                            device const int& iteration,
                                            device const $REAL& dx,
                                            device const $REAL& dy,
                                            device const $REAL& dz,
                                            device const int* srcinfo1,
                                            device const $REAL* srcinfo2,
                                            device const $REAL* srcwaveforms,
                                            device const uint* ID,
                                            device $REAL* Hx,
                                            device $REAL* Hy,
                                            device $REAL* Hz,
                                            uint i [[thread_position_in_grid]])
                                        """
    ),
    "func": Template(
        """
    // Updates magnetic field values for magnetic dipole sources.
    //
    //  Args:
    //      NMAGDIPOLE: Total number of magnetic dipoles in the model.
    //      iteration: Iteration number of simulation.
    //      dx, dy, dz: Spatial discretisations.
    //      srcinfo1: Source cell coordinates and polarisation information.
    //      srcinfo2: Other source information, e.g. length, resistance etc...
    //      srcwaveforms: Source waveform values.
    //      ID, H: Access to ID and field component arrays.

    $CUDA_IDX

    // Coincident sources may share a field component. One work-item applies
    // the list in CPU order, so no contribution can overwrite another in flight.
    if (i == 0) {
        for (int source = 0; source < NMAGDIPOLE; ++source) {

            int x, y, z, polarisation;

            x = srcinfo1[IDX2D_SRCINFO(source,0)];
            y = srcinfo1[IDX2D_SRCINFO(source,1)];
            z = srcinfo1[IDX2D_SRCINFO(source,2)];
            polarisation = srcinfo1[IDX2D_SRCINFO(source,3)];

            // Precompute reciprocal of cell volume to avoid per-branch division
            $REAL vol_inv = 1 / (dx * dy * dz);

            // 'x' polarised source
            if (polarisation == 0) {
                int materialHx = ID[IDX4D_ID(3,x,y,z)];
                Hx[IDX3D_FIELDS(x,y,z)] = Hx[IDX3D_FIELDS(x,y,z)] - updatecoeffsH[IDX2D_MAT(materialHx,4)] *
                                            srcwaveforms[IDX2D_SRCWAVES(source,iteration)] * vol_inv;
            }

            // 'y' polarised source
            else if (polarisation == 1) {
                int materialHy = ID[IDX4D_ID(4,x,y,z)];
                Hy[IDX3D_FIELDS(x,y,z)] = Hy[IDX3D_FIELDS(x,y,z)] - updatecoeffsH[IDX2D_MAT(materialHy,4)] *
                                            srcwaveforms[IDX2D_SRCWAVES(source,iteration)] * vol_inv;
            }

            // 'z' polarised source
            else if (polarisation == 2) {
                int materialHz = ID[IDX4D_ID(5,x,y,z)];
                Hz[IDX3D_FIELDS(x,y,z)] = Hz[IDX3D_FIELDS(x,y,z)] - updatecoeffsH[IDX2D_MAT(materialHz,4)] *
                                            srcwaveforms[IDX2D_SRCWAVES(source,iteration)] * vol_inv;
            }
        }
    }
"""
    ),
}

update_voltage_source = {
    "args_cuda": Template(
        """
                                        __global__ void update_voltage_source(int NVOLTSRC,
                                            int iteration,
                                            $REAL dx,
                                            $REAL dy,
                                            $REAL dz,
                                            const int* __restrict__ srcinfo1,
                                            $REAL* __restrict__ srcinfo2,
                                            const $REAL* __restrict__ srcwaveforms,
                                            const unsigned int* __restrict__ ID,
                                            $REAL* __restrict__ Ex,
                                            $REAL* __restrict__ Ey,
                                            $REAL* __restrict__ Ez)
                                        """
    ),
    "args_opencl": Template(
        """
                                            int NVOLTSRC,
                                            int iteration,
                                            $REAL dx,
                                            $REAL dy,
                                            $REAL dz,
                                            __global const int* restrict srcinfo1,
                                            __global $REAL* restrict srcinfo2,
                                            __global const $REAL* restrict srcwaveforms,
                                            __global const unsigned int* restrict ID,
                                            __global $REAL* restrict Ex,
                                            __global $REAL* restrict Ey,
                                            __global $REAL* restrict Ez
                                        """
    ),
    "args_metal": Template(
        """
                                        kernel void update_voltage_source(device const int& NVOLTSRC,
                                            device const int& iteration,
                                            device const $REAL& dx,
                                            device const $REAL& dy,
                                            device const $REAL& dz,
                                            device const int* srcinfo1,
                                            device $REAL* srcinfo2,
                                            device const $REAL* srcwaveforms,
                                            device const uint* ID,
                                            device $REAL* Ex,
                                            device $REAL* Ey,
                                            device $REAL* Ez,
                                            uint i [[thread_position_in_grid]])
                                        """
    ),
    "func": Template(
        """
    // Updates electric field values for voltage sources.
    //
    //  Args:
    //      NVOLTSRC: Total number of voltage sources in the model.
    //      iteration: Iteration number of simulation.
    //      dx, dy, dz: Spatial discretisations.
    //      srcinfo1: Source cell coordinates and polarisation information.
    //      srcinfo2: Other source information, e.g. length, resistance etc...
    //      srcwaveforms: Source waveform values.
    //      ID, E: Access to ID and field component arrays.

    $CUDA_IDX

    // Preserve CPU list order, including hard assignments mixed with additive
    // voltage drives. Only one work-item may read or write the shared E edges.
    if (i == 0) {
        for (int source = 0; source < NVOLTSRC; ++source) {

            $REAL resistance;
            int x, y, z, polarisation;

            x = srcinfo1[IDX2D_SRCINFO(source,0)];
            y = srcinfo1[IDX2D_SRCINFO(source,1)];
            z = srcinfo1[IDX2D_SRCINFO(source,2)];
            polarisation = srcinfo1[IDX2D_SRCINFO(source,3)];

        """
        + DECODE_AXIS
        + """
            resistance = srcinfo2[source];

            // Voltage activity follows the four-int coordinate rows. Inactive
            // hard sources release the edge; zero samples while active still
            // impose zero E. Soft-source arithmetic and waveform timing are
            // unchanged.
            int activity_offset = 4 * NVOLTSRC + 2 * source;
            int first_active = srcinfo1[activity_offset];
            int last_active = srcinfo1[activity_offset + 1];
            // E(0) was prescribed on the host before upload. This overwrite
            // lands on E(n+1); keep waveform tables on their physical lattice.
            int hard_sample = iteration + 1;
            int active = hard_sample >= first_active && hard_sample <= last_active;

            // Volume terminals have sparse xyz triples instead of an axial stride.
            // Impose one weighted voltage, retaining the orthogonal field components.
            if (x < 0) {
                if (resistance == 0 && !active) continue;
                $REAL step = polarisation == 0 ? dx : (polarisation == 1 ? dy : dz);
                $REAL weighted_field, correction;
        """
        + volume_sum("srcinfo1", "srcinfo2")
        + """
                $REAL free_voltage = -step * weighted_field;
                $REAL norm = step * srcinfo2[z];
                if (resistance == 0) {
                    $REAL target = srcwaveforms[IDX2D_SRCWAVES(source,hard_sample)];
                    correction = (free_voltage - target) / norm;
                }
                else {
                    // All contributing edges have the same material.
                    int material = ID[IDX4D_ID(polarisation,srcinfo1[-x],srcinfo1[1-x],srcinfo1[2-x])];
                    $REAL area = polarisation == 0 ? dy*dz : (polarisation == 1 ? dx*dz : dx*dy);
                    $REAL coefficient = updatecoeffsE[IDX2D_MAT(material,4)] / area;
                    $REAL beta = norm * coefficient;
                    $REAL old_voltage = iteration == 0 ? 0 : srcinfo2[NVOLTSRC + source];
                    $REAL generator = srcwaveforms[IDX2D_SRCWAVES(source,iteration)];
                    $REAL amps = (generator - (free_voltage + old_voltage) / 2) /
                                 (resistance + beta / 2);
                    correction = -coefficient * amps;
                    srcinfo2[NVOLTSRC + source] = free_voltage + beta * amps;
                }
        """
        + volume_correct("srcinfo1", "srcinfo2")
        + """
                continue;
            }

            if (edge_count > 1) {
                if (resistance == 0 && !active) continue;
        """
        + MEAN_FIELD
        + """
                $REAL step = polarisation == 0 ? dx : (polarisation == 1 ? dy : dz);
                $REAL length = edge_count * step;
                $REAL correction;
                if (resistance == 0) {
                    correction = -direction * srcwaveforms[IDX2D_SRCWAVES(source,hard_sample)] /
                                 length - mean_field;
                }
                else {
                    int material = ID[IDX4D_ID(polarisation,x,y,z)];
                    $REAL area = polarisation == 0 ? dy*dz : (polarisation == 1 ? dx*dz : dx*dy);
                    $REAL coefficient = updatecoeffsE[IDX2D_MAT(material,4)] / area;
                    $REAL beta = length * coefficient;
                    $REAL free_voltage = -direction * length * mean_field;
                    $REAL old_voltage = iteration == 0 ? 0 : srcinfo2[NVOLTSRC + source];
                    $REAL generator = srcwaveforms[IDX2D_SRCWAVES(source,iteration)];
                    $REAL amps = (generator - (free_voltage + old_voltage) / 2) /
                                 (resistance + beta / 2);
                    correction = -direction * coefficient * amps;
                    srcinfo2[NVOLTSRC + source] = free_voltage + beta * amps;
                }
        """
        + CORRECT_FIELD
        + """
                continue;
            }

            // 'x' polarised source
            if (polarisation == 0) {
                if (resistance != 0) {
                    int materialEx = ID[IDX4D_ID(0,x,y,z)];
                    $REAL area_inv = 1 / (resistance * dy * dz);
                    Ex[IDX3D_FIELDS(x,y,z)] = Ex[IDX3D_FIELDS(x,y,z)] - updatecoeffsE[IDX2D_MAT(materialEx,4)] *
                                                srcwaveforms[IDX2D_SRCWAVES(source,iteration)] * direction * area_inv;
                }
                else if (active) {
                    Ex[IDX3D_FIELDS(x,y,z)] = -direction * srcwaveforms[IDX2D_SRCWAVES(source,hard_sample)] / dx;
                }
            }

            // 'y' polarised source
            else if (polarisation == 1) {
                if (resistance != 0) {
                    int materialEy = ID[IDX4D_ID(1,x,y,z)];
                    $REAL area_inv = 1 / (resistance * dx * dz);
                    Ey[IDX3D_FIELDS(x,y,z)] = Ey[IDX3D_FIELDS(x,y,z)] - updatecoeffsE[IDX2D_MAT(materialEy,4)] *
                                                srcwaveforms[IDX2D_SRCWAVES(source,iteration)] * direction * area_inv;
                }
                else if (active) {
                    Ey[IDX3D_FIELDS(x,y,z)] = -direction * srcwaveforms[IDX2D_SRCWAVES(source,hard_sample)] / dy;
                }
            }

            // 'z' polarised source
            else if (polarisation == 2) {
                if (resistance != 0) {
                    int materialEz = ID[IDX4D_ID(2,x,y,z)];
                    $REAL area_inv = 1 / (resistance * dx * dy);
                    Ez[IDX3D_FIELDS(x,y,z)] = Ez[IDX3D_FIELDS(x,y,z)] - updatecoeffsE[IDX2D_MAT(materialEz,4)] *
                                                srcwaveforms[IDX2D_SRCWAVES(source,iteration)] * direction * area_inv;
                }
                else if (active) {
                    Ez[IDX3D_FIELDS(x,y,z)] = -direction * srcwaveforms[IDX2D_SRCWAVES(source,hard_sample)] / dz;
                }
            }
        }
    }
"""
    ),
}
