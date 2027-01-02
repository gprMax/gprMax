"""Read FDTD fields and newly recorded receiver samples at convergence checkpoints."""

import numpy as np

from . import config
from .receivers import Rx, requested_current_outputs


def sync_plane_waves(grid, metal):
    """Read the evolving 1-D incident lines, including axial source lines."""
    for wave in getattr(grid, "discreteplanewaves", ()):
        names = ("E_fields", "H_fields")
        if wave.axial:
            names += ("E_fields_s", "H_fields_s")
        for name in names:
            target = getattr(wave, name)
            device = getattr(wave, name + "_dev")
            if metal:
                raw = device.buffer.contents().as_buffer(target.nbytes)
                target[...] = np.frombuffer(raw, dtype=target.dtype).reshape(target.shape)
            else:
                target[...] = device.get()


def sync_for_check(updates, start, stop):
    """Synchronize only for a requested check, leaving resident histories intact."""
    grid = updates.grid
    metal = config.sim_config.general["solver"] == "metal"
    cuda = config.sim_config.general["solver"] == "cuda"
    hybrid = getattr(updates, "hybrid", None) is not None

    def view(array, shape):
        if not metal:
            return array
        raw = array.contents().as_buffer(array.length())
        return np.frombuffer(raw, dtype=grid.Ex.dtype).reshape(shape)

    def read(array):
        return array if metal else array.get()

    if cuda or metal or hybrid:
        if not hasattr(updates, "convergence_reduction"):
            if metal or hybrid:
                from .convergence_metal import MetalConvergence

                updates.convergence_reduction = MetalConvergence(updates)
            else:
                from .convergence_cuda import CUDAConvergence

                updates.convergence_reduction = CUDAConvergence(updates)
        grid.convergence.device_checkpoint = updates.convergence_reduction()
        if hybrid:
            # The CPU already owns all receiver, terminal and NTFF arrays.
            return
    else:
        guides = getattr(grid, "virtual_waveguides", ())
        for owner in (updates, *(getattr(guide, "aux_updates", None) for guide in guides)):
            impedance = getattr(owner, "impedance", None)
            if impedance is not None:
                impedance.download()
        for owner in (grid, *(guide.aux_grid for guide in guides)):
            for component in Rx.defaultoutputs:
                target = getattr(owner, component)
                device = getattr(owner, component + "_dev")
                target[...] = read(view(device, target.shape))
        sync_plane_waves(grid, metal)
    if grid.convergence.spec.dft_tolerance is not None and getattr(grid, "ntff_monitors", ()):
        if (cuda or metal) and updates.convergence_reduction.surfaces is not None:
            grid.convergence.ports.device_norms = updates.convergence_reduction.surfaces()
        else:
            from .convergence_surfaces import sync_surface_dfts

            sync_surface_dfts(updates)
    terminals = getattr(grid, "networkterminals", ())
    if terminals:
        # Histories are terminal-major. Copy only consecutive new samples
        # from each row, retaining the preceding voltage for midpoint V.
        voltage = view(updates.rn_voltage_dev, (len(terminals), grid.iterations + 1))
        current = view(updates.rn_current_dev, (len(terminals), grid.iterations))
        poles = sum(t.states.size for t in terminals)
        if poles:
            real = read(view(updates.rn_state_real_dev, (poles,)))
            imag = read(view(updates.rn_state_imag_dev, (poles,)))
        offset = 0
        for i, terminal in enumerate(terminals):
            terminal.voltage[start : stop + 1] = read(voltage[i, start : stop + 1])
            terminal.network_current[start:stop] = read(current[i, start:stop])
            if terminal.states.size:
                section = slice(offset, offset + terminal.states.size)
                terminal.states.real = real[section]
                terminal.states.imag = imag[section]
                offset += terminal.states.size
    if grid.convergence.spec.dft_tolerance is None:
        return
    split_outputs = getattr(updates, "_split_outputs", None)
    if split_outputs is not None:
        split_outputs.download_receivers(start, stop)
    if not grid.rxs:
        return
    shape = (len(Rx.defaultoutputs), grid.iterations, len(grid.rxs))
    fields = view(updates.rxs_dev, shape)
    for k, component in enumerate(Rx.defaultoutputs):
        channels = [(i, rx.outputs[component]) for i, rx in enumerate(grid.rxs) if component in rx.outputs]
        if channels:
            block = read(fields[k, start:stop, :])
            for i, target in channels:
                target[start:stop] = block[:, i]

    currents = requested_current_outputs(grid)
    if currents:
        device = view(updates.rxcurrents_dev, (grid.iterations, len(currents)))
        block = read(device[start:stop, :])
        for k, (i, component) in enumerate(currents):
            grid.rxs[i].outputs[component][start:stop] = block[:, k]
