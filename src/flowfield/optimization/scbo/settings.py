"""Reproducible SCBO model, acquisition, and trust-region settings."""

from ..constrained import _common_constrained_settings


def scbo_settings(initial_points=10, candidates=2048, batch_size=4, mc_samples=128):
    settings = _common_constrained_settings(initial_points, candidates, batch_size, mc_samples)
    settings.update(
        kernel='ARD Matern-5/2', lengthscale_bounds=[.005, 4.], noise_bounds=[1e-8, 1e-3],
        perturbation_probability='min(20 / dimension, 1)',
        acquisition='ConstrainedMaxPosteriorSampling',
        acquisition_search='joint posterior samples over sparse trust-region Sobol candidates, without replacement',
        length_initial=.8, length_min=2.**-7, length_max=1.6,
        success_tolerance=10,
        failure_tolerance='ceil(max(4 / batch_size, dimension / batch_size))',
        improvement_threshold=1e-3,
        restart='fresh Sobol initialization and local GP data; retain all attempted designs and journal')
    return settings
