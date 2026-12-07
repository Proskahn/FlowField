"""Pure material-preserving nearest-neighbour indices for a P011 initial guess.

The caller must first verify identical physical geometry, configuration and
solver identity. This module has no case/file operations. It does not qualify
an initial guess as a solution, or claim interpolation accuracy or conservation.
Apply the returned indices to every field/component together so source bounds
and affine relations between fields are retained. Run fresh CFD afterward.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _centres(value, name):
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[1] != 3 or not len(raw):
        raise ValueError(f'{name} centres must have nonempty shape (N, 3)')
    if raw.dtype.kind not in 'iuf':
        raise ValueError(f'{name} centres must be real numeric coordinates')
    coordinates = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(coordinates).all():
        raise ValueError(f'{name} centres must be finite')
    return coordinates


def _materials(value, count, name):
    raw = np.asarray(value)
    if raw.shape != (count,) or raw.dtype.kind not in 'iuf':
        raise ValueError(f'{name} material IDs must be a numeric array of shape ({count},)')
    if (not np.isfinite(raw).all() or np.any(raw < 0)
            or np.any(raw > np.iinfo(np.int32).max) or np.any(raw != np.floor(raw))):
        raise ValueError(f'{name} material IDs must be finite nonnegative 32-bit integers')
    return raw.astype(np.int64)


def map_cell_centres(source_centres, source_material, target_centres, target_material):
    """Return ``(source_indices, diagnostics)`` without modifying any inputs.

    Each target cell selects one source cell of the same material. Both point
    sets use a common origin and scale for that material: the minimum and span
    of their combined actual cell-centre bounds. An exactly zero span uses scale
    1 and contributes zero distance. Refinement may put target centres outside
    the source centre envelope; this is reported, not mistaken for a geometry
    mismatch. Geometry equality is a separate mandatory caller check.

    Equal recomputed Euclidean distances choose the smallest original source
    index, including coincident source points. A small search-radius padding
    only gathers possible floating-point ties; it does not change the final
    distance comparison or treat merely close points as equal.
    """
    source = _centres(source_centres, 'Source')
    target = _centres(target_centres, 'Target')
    source_ids = _materials(source_material, len(source), 'Source')
    target_ids = _materials(target_material, len(target), 'Target')
    source_set, target_set = set(source_ids.tolist()), set(target_ids.tolist())
    if source_set != target_set:
        missing_source = sorted(target_set-source_set)
        absent_target = sorted(source_set-target_set)
        raise ValueError('Source and target material sets must match; '
                         f'target materials without source coverage: {missing_source}; '
                         f'source materials absent from target: {absent_target}')
    indices = np.empty(len(target), dtype=np.int64)
    records = []
    for material in sorted(source_set):
        source_index = np.flatnonzero(source_ids == material)
        target_index = np.flatnonzero(target_ids == material)
        src, dst = source[source_index], target[target_index]
        source_min, source_max = src.min(axis=0), src.max(axis=0)
        target_min, target_max = dst.min(axis=0), dst.max(axis=0)
        origin = np.minimum(source_min, target_min)
        upper = np.maximum(source_max, target_max)
        with np.errstate(over='ignore', invalid='ignore'):
            spans = upper-origin
        if not np.isfinite(spans).all():
            raise ValueError(f'Material {material} coordinate spans are not finite')
        scales = np.where(spans > 0, spans, 1.)
        src_normal = (src-origin)/scales
        dst_normal = (dst-origin)/scales
        # Deduplication prevents pathological all-coincident point sets from
        # creating a quadratic tie list. return_index selects the first (thus
        # lowest original) source cell at each normalized location.
        unique_source, first = np.unique(src_normal, axis=0, return_index=True)
        unique_index = source_index[first]
        tree = cKDTree(unique_source)
        nearest, _ = tree.query(dst_normal, k=1, workers=1)
        radii = nearest+32*np.finfo(float).eps*np.maximum(1., nearest)
        candidates = tree.query_ball_point(dst_normal, radii, workers=1, return_sorted=True)
        distances = np.empty(len(dst), dtype=float)
        ties = 0
        for row, nearby in enumerate(candidates):
            if not nearby:
                raise RuntimeError(f'Material {material} nearest-neighbour search returned no source')
            nearby = np.asarray(nearby, dtype=np.int64)
            delta = unique_source[nearby]-dst_normal[row]
            distance = np.hypot(np.hypot(delta[:, 0], delta[:, 1]), delta[:, 2])
            closest = distance.min()
            equal = nearby[distance == closest]
            chosen = int(unique_index[equal].min())
            indices[target_index[row]] = chosen
            distances[row] = closest
            ties += int(len(equal) > 1)
        outside = np.any((dst < source_min) | (dst > source_max), axis=1)
        records.append(dict(material=int(material), source_count=int(len(src)), target_count=int(len(dst)),
            selected_source_count=int(len(np.unique(indices[target_index]))),
            unique_normalized_source_locations=int(len(unique_source)),
            duplicate_normalized_source_locations=int(len(src)-len(unique_source)),
            source_centre_min=source_min.tolist(), source_centre_max=source_max.tolist(),
            target_centre_min=target_min.tolist(), target_centre_max=target_max.tolist(),
            normalization_origin=origin.tolist(), normalization_spans=spans.tolist(), normalization_scales=scales.tolist(),
            zero_span_axes=np.flatnonzero(spans == 0).tolist(),
            target_outside_source_centre_bounds=int(outside.sum()),
            equal_distance_tie_targets=int(ties), max_normalized_distance=float(distances.max()),
            mean_normalized_distance=float(distances.mean())))
    if not np.array_equal(source_ids[indices], target_ids):
        raise RuntimeError('Nearest-neighbour mapping crossed a material interface')
    diagnostics = dict(method='nearest-material', source_count=int(len(source)), target_count=int(len(target)),
        source_material_coverage_complete=True, target_materials_preserved=True,
        max_normalized_distance=max(r['max_normalized_distance'] for r in records),
        target_outside_source_centre_bounds=sum(r['target_outside_source_centre_bounds'] for r in records),
        normalization='Combined source/target actual-centre bounding spans, separately for each material',
        tie_rule='Smallest original source index among equal recomputed Euclidean distances',
        materials=records, qualified_solution=False, conservative_transfer=False,
        required_followup='Run and independently validate a new CFD solve')
    return indices, diagnostics
