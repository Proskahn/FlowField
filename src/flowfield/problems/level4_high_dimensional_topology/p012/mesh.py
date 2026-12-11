"""Conformal Cartesian square plus fixed-fluid stubs for Fig. 2's SC/DC/ODC."""

from pathlib import Path

PATCHES = ('inlet', 'outlet', 'walls', 'frontBack')
DIRECTIONS = (
    ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
    ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
    ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
    ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
    ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
    ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
)


def boundary_patch(m, cell, side):
    i, j, _ = cell
    last = len(m['x']) - 2
    if side in (4, 5):
        return 'frontBack'
    if side == 0 and i == 0:
        return 'inlet'
    if side == 1 and i == last:
        return 'inlet' if m['geometry'] == 'ODC' else 'outlet'
    if m['geometry'] == 'ODC' and ((side == 2 and j == 0) or (side == 3 and j == last)):
        return 'outlet'
    return 'walls'


def mesh_description(config):
    n = config.mesh_cells
    ns = round(config.stub_length / config.length * n)
    spacing = config.length / n
    coordinates = [(i - ns) * spacing for i in range(n + 2 * ns + 1)]
    cells, indices = [], []
    # Integer index ranges put all port edges on mesh faces at every level.
    width = n // (5 if config.geometry == 'SC' else 10)
    centers = (n // 4, 3 * n // 4) if config.geometry == 'DC' else (n // 2,)
    intervals = [(ns + center - width // 2, ns + center + width // 2) for center in centers]
    for j in range(n + 2 * ns):
        for i in range(n + 2 * ns):
            square = ns <= i < ns + n and ns <= j < ns + n
            horizontal = (i < ns or i >= ns + n) and any(a <= j < b for a, b in intervals)
            vertical = (config.geometry == 'ODC' and (j < ns or j >= ns + n)
                        and any(a <= i < b for a, b in intervals))
            if square or horizontal or vertical:
                cells.append((i, j, 0))
                indices.append((j - ns) * n + i - ns if square else -1)
    m = dict(x=coordinates, y=coordinates.copy(), z=[0., config.depth], cells=cells,
             geometry=config.geometry, square_n=n, stub_cells=ns, spacing=spacing,
             design_indices=indices, design_mask=[int(i >= 0) for i in indices],
             port_width=config.port_width, inlet_speed=config.inlet_speed)
    present = set(cells)
    inlet_vectors = []
    counts = dict.fromkeys(PATCHES, 0)
    for cell in cells:
        for side, (direction, _) in enumerate(DIRECTIONS):
            neighbor = tuple(a + b for a, b in zip(cell, direction))
            if neighbor in present:
                continue
            patch = boundary_patch(m, cell, side)
            counts[patch] += 1
            if patch == 'inlet':
                inlet_vectors.append([-d * config.inlet_speed for d in direction])
    m['inlet_vectors'] = inlet_vectors
    m['patch_counts'] = counts
    return m


def header(name, cls='dictionary'):
    return ('FoamFile\n{\n    version 2.0;\n    format ascii;\n'
            f'    class {cls};\n    object {name};\n}}\n\n')


def write(path, body, cls='dictionary'):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header(path.name, cls) + body)


def mesh(case, m):
    case = Path(case)
    coordinates = (m['x'], m['y'], m['z'])
    cells = {cell: index for index, cell in enumerate(m['cells'])}
    points, point_ids, internal = [], {}, []
    boundary = {p: [] for p in PATCHES}
    for owner, cell in enumerate(m['cells']):
        for side, (direction, corners) in enumerate(DIRECTIONS):
            neighbor = cells.get(tuple(a + b for a, b in zip(cell, direction)), -1)
            if 0 <= neighbor < owner:
                continue
            face = []
            for corner in corners:
                key = tuple(a + b for a, b in zip(cell, corner))
                if key not in point_ids:
                    point_ids[key] = len(points)
                    points.append(key)
                face.append(point_ids[key])
            entry = (face, owner, neighbor)
            if neighbor >= 0:
                internal.append(entry)
            else:
                boundary[boundary_patch(m, cell, side)].append(entry)
    poly = case / 'constant/polyMesh'
    point_text = ''.join('(' + ' '.join(f'{axis[i]:.16g}' for axis, i in zip(coordinates, p)) + ')\n' for p in points)
    write(poly / 'points', f'{len(points)}\n(\n{point_text})\n', 'vectorField')
    faces = internal + [entry for group in boundary.values() for entry in group]
    write(poly / 'faces', str(len(faces)) + '\n(\n' + ''.join(
        '4(' + ' '.join(map(str, face)) + ')\n' for face, _, _ in faces) + ')\n', 'faceList')
    write(poly / 'owner', str(len(faces)) + '\n(\n' + ''.join(f'{owner}\n' for _, owner, _ in faces) + ')\n', 'labelList')
    write(poly / 'neighbour', str(len(internal)) + '\n(\n' + ''.join(f'{neighbor}\n' for _, _, neighbor in internal) + ')\n', 'labelList')
    offset, text = len(internal), str(len(PATCHES)) + '\n(\n'
    for patch, entries in boundary.items():
        kind = 'empty' if patch == 'frontBack' else 'wall' if patch == 'walls' else 'patch'
        text += f'{patch}\n{{ type {kind}; nFaces {len(entries)}; startFace {offset}; }}\n'
        offset += len(entries)
    write(poly / 'boundary', text + ')\n', 'polyBoundaryMesh')
    write(poly / 'cellZones', '0\n(\n)\n', 'regIOobject')
    write(poly / 'faceZones', '0\n(\n)\n', 'regIOobject')
    from ....mesh import PolyMesh
    return PolyMesh.from_case(case)


def inlet_velocity_bc(config, description=None):
    """Fixed inward speed on every inlet face, including ODC's right inlet."""
    m = description if description is not None else mesh_description(config)
    values = ['(' + ' '.join(f'{v:.16g}' for v in row) + ')' for row in m['inlet_vectors']]
    return f'type fixedValue; value nonuniform List<vector> {len(values)}\n(\n' + '\n'.join(values) + '\n);'


def field(case, name, dims, values, bcs, vector=False):
    if isinstance(values, list):
        kind = 'vector' if vector else 'scalar'
        entries = [('(' + ' '.join(map(str, v)) + ')') if vector and isinstance(v, (tuple, list)) else str(v) for v in values]
        value = f'nonuniform List<{kind}> {len(values)}\n(\n' + '\n'.join(entries) + '\n)'
    else:
        value = f'uniform {values}'
    body = f'dimensions [{dims}];\ninternalField {value};\nboundaryField\n{{\n'
    body += ''.join(f'{patch} {{ {bcs.get(patch, "type zeroGradient;")} }}\n' for patch in PATCHES) + '}\n'
    write(Path(case) / '0' / name, body, 'volVectorField' if vector else 'volScalarField')
