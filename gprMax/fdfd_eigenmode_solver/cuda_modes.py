"""CUDA entry point for Yee aperture solves."""

from .gpu_modes import solve_gpu_modes


def solve_cuda_modes(operator, guess, count):
    """Select the nearest Yee roots with CUDA shift-invert iteration."""
    return solve_gpu_modes("cuda", operator, guess, count)
