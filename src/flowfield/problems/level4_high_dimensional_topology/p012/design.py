"""Square-only Neumann Helmholtz filter, tanh projection, and material fields."""

from functools import lru_cache
import math
from numbers import Real


def grid(config):
    n = config.mesh_cells
    coordinates = [config.length * i / n for i in range(n + 1)]
    return coordinates, coordinates.copy()


@lru_cache(maxsize=8)
def operators(config):
    import numpy as np
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu

    n = config.mesh_cells
    area = (config.length / n)**2
    areas = np.full(n*n, area)
    rows, columns, data = [], [], []
    diagonal = areas.copy()
    conductance = config.filter_radius**2

    def edge(a, b):
        rows.extend((a, b)); columns.extend((b, a))
        data.extend((-conductance, -conductance))
        diagonal[a] += conductance; diagonal[b] += conductance

    for j in range(n):
        for i in range(n):
            cell = j*n + i
            if i + 1 < n:
                edge(cell, cell + 1)
            if j + 1 < n:
                edge(cell, cell + n)
    # No boundary edge means zero normal filter flux on the design square.
    matrix = coo_matrix((data, (rows, columns)), shape=(n*n, n*n)).tocsc() + diags(diagonal)
    centers = (np.arange(n) + .5) / n
    ix = np.minimum((centers * config.design_nx).astype(int), config.design_nx - 1)
    iy = np.minimum((centers * config.design_ny).astype(int), config.design_ny - 1)
    mapping = (iy[:, None]*config.design_nx + ix[None, :]).ravel()
    return splu(matrix), areas, mapping


def validate_values(values, config):
    values = list(values)
    if len(values) != config.dimension or any(
            isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or not 0 <= v <= 1
            for v in values):
        raise ValueError(f'Expected {config.dimension} finite design values within [0,1]')
    return [float(v) for v in values]


def projection(values, config):
    import numpy as np
    beta, eta = config.projection_beta, config.projection_threshold
    return (np.tanh(beta * (values - eta)) + math.tanh(beta * eta)) / (
        math.tanh(beta * (1 - eta)) + math.tanh(beta * eta))


def decode(values, config):
    import numpy as np
    from .mesh import mesh_description

    values = validate_values(values, config)
    solve, areas, mapping = operators(config)
    filtered = solve.solve(areas * np.asarray(values)[mapping])
    if np.min(filtered) < -1e-10 or np.max(filtered) > 1 + 1e-10:
        raise ValueError('Helmholtz filter violated its maximum principle')
    filtered = np.clip(filtered, 0., 1.)
    gamma_square = projection(filtered, config)
    m = mesh_description(config)
    indices = np.asarray(m['design_indices'])
    design_mask = indices >= 0
    gamma = np.ones(len(indices))
    gamma[design_mask] = gamma_square[indices[design_mask]]
    all_filtered = np.ones(len(indices))
    all_filtered[design_mask] = filtered[indices[design_mask]]
    brinkman = config.alpha_max * config.ramp_q * (1 - gamma) / (config.ramp_q + gamma)
    conductivity = (1 - gamma) * config.solid_conductivity + gamma * config.fluid_conductivity
    return dict(normalized_design=values, filtered=all_filtered.tolist(),
                indicator=gamma.tolist(), brinkman=brinkman.tolist(), conductivity=conductivity.tolist(),
                design_mask=design_mask.astype(int).tolist(),
                cell_areas=[(config.length/config.mesh_cells)**2] * len(indices),
                volume_fraction=float(areas @ gamma_square / config.length**2),
                design_shape=[config.design_ny, config.design_nx], geometry=config.geometry,
                flattening='x varies fastest in both design square and masked Cartesian CFD mesh; no symmetry',
                brinkman_unit='1/s (paper dimensional alpha divided by water density)',
                conductivity_unit='W/(m K)')


def volume_gradient(values, config):
    import numpy as np

    values = validate_values(values, config)
    solve, areas, mapping = operators(config)
    filtered = solve.solve(areas * np.asarray(values)[mapping])
    beta, eta = config.projection_beta, config.projection_threshold
    derivative = beta * (1 - np.tanh(beta * (filtered - eta))**2) / (
        math.tanh(beta * (1 - eta)) + math.tanh(beta * eta))
    adjoint = solve.solve(areas * derivative / config.length**2, trans='T')
    return np.bincount(mapping, weights=areas * adjoint, minlength=config.dimension).tolist()


def repair_candidates(candidates, config, *, anchor=None):
    import numpy as np

    rows = np.asarray(candidates, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != config.dimension or not np.all(np.isfinite(rows)) or np.any((rows < 0) | (rows > 1)):
        raise ValueError('Expected finite design rows within [0,1]')
    base = np.zeros(config.dimension) if anchor is None else np.asarray(validate_values(anchor, config))
    if np.any(rows < base):
        raise ValueError('Repair anchor must be a componentwise lower bound')
    solve, areas, mapping = operators(config)
    filtered_base = solve.solve(areas * base[mapping])

    def volume(filtered):
        return float(areas @ projection(filtered, config) / config.length**2)

    if volume(filtered_base) > config.volume_limit + 1e-12:
        raise ValueError('Infeasible volume-repair anchor')
    result = rows.copy()
    for i, row in enumerate(rows):
        filtered = solve.solve(areas * row[mapping])
        if volume(filtered) <= config.volume_limit + 1e-12:
            continue
        lo, hi = 0., 1.
        for _ in range(48):
            mid = (lo + hi) / 2
            if volume(filtered_base + mid * (filtered - filtered_base)) <= config.volume_limit - 1e-12:
                lo = mid
            else:
                hi = mid
        result[i] = base + lo * (row - base)
    return result
