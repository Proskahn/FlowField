"""Conformal body-fitted hexahedra for the complete tapered PEMFC cell.

All designs at a given level use the same logical mesh and material topology.
Channel width and height are fitted at every axial plane, so linear tapered
walls are actual mesh faces, rather than cell-center material assignments.
The full porous stack joins the electrode grids through a continuous mapping.
Coordinates are in mm here and converted to SI when written to OpenFOAM.
"""
import math
from collections import Counter
from pathlib import Path

from ..p008.geometry import field, header, write

ZONES = ('CBP', 'CCH', 'CGDL', 'CCL', 'PEM', 'ACL', 'AGDL', 'ACH', 'ABP')
FLUID = {1, 2, 3, 5, 6, 7}
PATCHES = ('anodeInlet', 'anodeOutlet', 'cathodeInlet', 'cathodeOutlet',
           'anodeTerminal', 'cathodeTerminal', 'externalWalls')
LENGTH_MM = 20.0
PITCH_MM = 2.0
MESH_POLICY = 'body-fitted-fixed-topology-v3'
# nx, cells across channel, cells across each rib, channel depth, plate,
# GDL, catalyst layer and membrane. Counts never depend on the design.
RESOLUTION = {
    'coarse': (20, 8, 2, 8, 4, 4, 2, 3),
    'medium': (32, 12, 3, 12, 6, 6, 3, 5),
    'fine': (48, 16, 4, 16, 8, 8, 4, 7),
}


def section(g, electrode, position_mm):
    """Continuous design section (width, height)."""
    fraction = position_mm / LENGTH_MM
    if not 0 <= fraction <= 1:
        raise ValueError('Section position must lie in [0, 20] mm')
    return tuple(g[f'{electrode}_inlet_{dimension}_mm'] + fraction * (
        g[f'{electrode}_outlet_{dimension}_mm']-g[f'{electrode}_inlet_{dimension}_mm'])
        for dimension in ('width', 'height'))


def analytic_channel_volume(g, electrode):
    """Integral of the product of two linear dimensions, returned in m3."""
    w0, h0 = section(g, electrode, 0)
    w1, h1 = section(g, electrode, LENGTH_MM)
    return LENGTH_MM * (2*w0*h0 + w0*h1 + w1*h0 + 2*w1*h1) / 6 * 1e-9


def _fractions(count, *, reverse=False, expansion=1., symmetric=False):
    """Fixed positive grading, optionally symmetric about a layer's center.

    For one-sided grading, expansion is the last/first cell-width ratio.
    For symmetric grading, it is the center/interface cell-width ratio.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError('Grading cell count must be a positive integer')
    if not math.isfinite(expansion) or expansion <= 0:
        raise ValueError('Grading expansion must be finite and positive')
    if symmetric:
        middle = max((count-1)//2, 1)
        weights = [expansion**(min(i, count-1-i)/middle) for i in range(count)]
    else:
        weights = [expansion**(i/max(count-1, 1)) for i in range(count)]
    if reverse:
        weights.reverse()
    total, values = sum(weights), [0.]
    for weight in weights:
        values.append(values[-1]+weight/total)
    values[-1] = 1.
    return values


def _mapped_y(width, channel_cells, rib_cells):
    rib = (PITCH_MM-width)/2
    return ([rib*j/rib_cells for j in range(rib_cells)]
            + [rib+width*j/channel_cells for j in range(channel_cells)]
            + [rib+width+rib*j/rib_cells for j in range(rib_cells+1)])


def point(m, i, j, k):
    """Physical mesh vertex in mm; x/y/z arrays are reference axes only."""
    px, py, _ = m['point_shape']
    return m['points_mm'][(k*py+j)*px+i]


def build_geometry(g, config):
    nx, nw, nr, nh, np, ngdl, ncl, nmem = RESOLUTION[config.mesh]
    x = [LENGTH_MM*i/nx for i in range(nx+1)]
    ny = nw+2*nr
    electrode_sections = {e: [section(g, e, xi) for xi in x] for e in ('cathode', 'anode')}
    plate = config.plate_thickness_mm
    cathode_interface = plate+max(g['cathode_inlet_height_mm'], g['cathode_outlet_height_mm'])
    stack = .3+.0129+.108+.0129+.3
    anode_interface = cathode_interface+stack
    terminal = anode_interface+max(g['anode_inlet_height_mm'], g['anode_outlet_height_mm'])+plate
    layers = ([0]*np+[1]*nh+[2]*ngdl+[3]*ncl+[4]*nmem
              +[5]*ncl+[6]*ngdl+[7]*nh+[8]*np)
    nz = len(layers)
    z_planes = []
    for i in range(nx+1):
        ch = electrode_sections['cathode'][i][1]
        ah = electrode_sections['anode'][i][1]
        # a, b, count, reverse, expansion, symmetric. The anode CL is
        # concentrated toward PEM; PEM grading is symmetric at both CL faces.
        intervals = [(0., cathode_interface-ch, np, True, 3.375, False),
                     (cathode_interface-ch, cathode_interface, nh, False, 1., False),
                     (cathode_interface, cathode_interface+.3, ngdl, True, 2.25, False),
                     (cathode_interface+.3, cathode_interface+.3129, ncl, False, 1., False),
                     (cathode_interface+.3129, cathode_interface+.4209, nmem, False, 8., True),
                     (cathode_interface+.4209, cathode_interface+.4338, ncl, False, 8., False),
                     (cathode_interface+.4338, anode_interface, ngdl, False, 2.25, False),
                     (anode_interface, anode_interface+ah, nh, False, 1., False),
                     (anode_interface+ah, terminal, np, False, 3.375, False)]
        z = [0.]
        for a, b, count, reverse, expansion, symmetric in intervals:
            z.extend(a+(b-a)*f for f in _fractions(count, reverse=reverse,
                expansion=expansion, symmetric=symmetric)[1:])
        z_planes.append(z)
    points = []
    for k in range(nz+1):
        rows = []
        for i in range(nx+1):
            zi = z_planes[i][k]
            blend = max(0., min(1., (zi-cathode_interface)/stack))
            width = ((1-blend)*electrode_sections['cathode'][i][0]
                     +blend*electrode_sections['anode'][i][0])
            rows.append(_mapped_y(width, nw, nr))
        for j in range(ny+1):
            points.extend((xi, rows[i][j], z_planes[i][k]) for i, xi in enumerate(x))
    cells, ids = [], []
    for k, layer in enumerate(layers):
        for j in range(ny):
            material = layer
            if layer in (1, 7) and not nr <= j < nr+nw:
                material = 0 if layer == 1 else 8
            for i in range(nx):
                cells.append((i, j, k))
                ids.append(material)
    m = dict(x=x, y=_mapped_y(electrode_sections['cathode'][0][0], nw, nr),
             z=z_planes[0], points_mm=points, point_shape=(nx+1, ny+1, nz+1),
             cells=cells, ids=ids, area=LENGTH_MM*PITCH_MM*1e-6,
             layer_materials=layers, channel_band=(nr, nr+nw),
             channel_interfaces_mm={'cathode': cathode_interface, 'anode': anode_interface})
    volume, ports = Counter(), Counter()
    areas = {e: [0.]*nx for e in electrode_sections}
    # Channel cell widths and heights are linear in x. These exact prism
    # integrals measure the written fitted cells, independently of the
    # analytical full-channel expression above.
    for cell, (i, j, k) in enumerate(cells):
        if ids[cell] not in (1, 7):
            continue
        electrode = 'cathode' if ids[cell] == 1 else 'anode'
        p0, p1 = point(m, i, j, k), point(m, i+1, j, k)
        w0 = point(m, i, j+1, k)[1]-p0[1]
        w1 = point(m, i+1, j+1, k)[1]-p1[1]
        h0 = point(m, i, j, k+1)[2]-p0[2]
        h1 = point(m, i+1, j, k+1)[2]-p1[2]
        volume[electrode] += (p1[0]-p0[0])*(2*w0*h0+w0*h1+w1*h0+2*w1*h1)/6*1e-9
        areas[electrode][i] += (w0+w1)*(h0+h1)/4*1e-6
        if i == 0:
            ports[electrode+'Inlet'] += w0*h0*1e-6
        if i == nx-1:
            ports[electrode+'Outlet'] += w1*h1*1e-6
    ports = dict(ports)
    exact = {e: analytic_channel_volume(g, e) for e in electrode_sections}
    spacings = {axis: [] for axis in ('x', 'y', 'z')}
    for axis, dimension in (('x', 0), ('y', 1), ('z', 2)):
        ranges = (range(nx+1-(axis == 'x')), range(ny+1-(axis == 'y')), range(nz+1-(axis == 'z')))
        for k in ranges[2]:
            for j in ranges[1]:
                for i in ranges[0]:
                    p0 = point(m, i, j, k)
                    p1 = point(m, i+(axis == 'x'), j+(axis == 'y'), k+(axis == 'z'))
                    spacings[axis].append(p1[dimension]-p0[dimension])
    m.update(port_areas=ports, channel_sections_m2=areas)
    m['approximation'] = dict(
        representation='conformal body-fitted hexahedra with linear tapered channel walls',
        mesh_policy=MESH_POLICY,
        topology='fixed across all designs at a given mesh level',
        endpoint_fitting='exact channel rectangles at both ends',
        geometry_limitations='mapped porous-stack faces can be nonplanar; corrected nonorthogonal operators and mesh refinement are required',
        axial_sampling='channel walls fitted at every axial vertex plane; no endpoint hold or voxel classification',
        cells_per_axis=[nx, ny, nz],
        channel_width_cells=nw, rib_width_cells=nr, channel_height_cells=nh,
        minimum_spacing_mm={axis: min(values) for axis, values in spacings.items()},
        maximum_spacing_mm={axis: max(values) for axis, values in spacings.items()},
        maximum_channel_wall_slope=max(abs(section(g, e, LENGTH_MM)[d]-section(g, e, 0)[d])/LENGTH_MM
                                       for e in electrode_sections for d in (0, 1)),
        target_port_area_m2=1e-6, port_areas_m2=ports,
        port_area_relative_errors={name: abs(value/1e-6-1) for name, value in ports.items()},
        analytical_channel_volume_m3=exact, meshed_channel_volume_m3=dict(volume),
        channel_volume_relative_errors={e: abs(volume[e]/exact[e]-1) for e in exact},
        maximum_section_area_relative_errors={e: max(abs(area/(math.prod(section(g, e, (x[i]+x[i+1])/2))*1e-6)-1)
            for i, area in enumerate(areas[e])) for e in electrode_sections},
        plate_thickness_mm=plate, active_area_m2=m['area'])
    if min(min(values) for values in spacings.values()) <= 0:
        raise ValueError('P011 body-fitted mapping produced a nonpositive coordinate interval')
    if max(m['approximation']['channel_volume_relative_errors'].values()) > 1e-10:
        raise ValueError('P011 fitted channel volume differs from its prescribed taper')
    return m


def boundary_patch(m, cell, side):
    material = m['ids'][cell]
    if material in (1, 7) and side in (0, 1):
        return ('cathode' if material == 1 else 'anode') + ('Inlet' if side == 0 else 'Outlet')
    return 'cathodeTerminal' if side == 4 else 'anodeTerminal' if side == 5 else 'externalWalls'


def mesh(case, m):
    """Write owner-oriented conformal mapped hexahedra as OpenFOAM polyMesh."""
    case = Path(case)
    nx, ny, nz = (size-1 for size in m['point_shape'])
    points, point_ids, internal = [], {}, []
    boundary = {name: [] for name in PATCHES}
    directions = [((-1,0,0), ((0,0,0),(0,0,1),(0,1,1),(0,1,0))),
                  ((1,0,0), ((1,0,0),(1,1,0),(1,1,1),(1,0,1))),
                  ((0,-1,0), ((0,0,0),(1,0,0),(1,0,1),(0,0,1))),
                  ((0,1,0), ((0,1,0),(0,1,1),(1,1,1),(1,1,0))),
                  ((0,0,-1), ((0,0,0),(0,1,0),(1,1,0),(1,0,0))),
                  ((0,0,1), ((0,0,1),(1,0,1),(1,1,1),(0,1,1)))]
    inlet_areas = Counter()
    inlet_face_areas = {name: [] for name in PATCHES if name.endswith('Inlet')}
    for cell, (i, j, k) in enumerate(m['cells']):
        for side, ((di, dj, dk), corners) in enumerate(directions):
            ii, jj, kk = i+di, j+dj, k+dk
            neighbour = (kk*ny+jj)*nx+ii if 0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz else -1
            if 0 <= neighbour < cell:
                continue
            face = []
            for a, b, d in corners:
                key = i+a, j+b, k+d
                if key not in point_ids:
                    point_ids[key] = len(points)
                    points.append(point(m, *key))
                face.append(point_ids[key])
            if neighbour >= 0:
                internal.append((face, cell, neighbour))
            else:
                patch = boundary_patch(m, cell, side)
                boundary[patch].append((face, cell, -1))
                if patch.endswith('Inlet'):
                    # Inlet faces lie on x=0 and remain exact rectangles.
                    area = ((point(m, i, j+1, k)[1]-point(m, i, j, k)[1])
                            *(point(m, i, j, k+1)[2]-point(m, i, j, k)[2]))*1e-6
                    inlet_areas[patch] += area
                    inlet_face_areas[patch].append(area)
    poly = case/'constant/polyMesh'
    poly.mkdir(parents=True, exist_ok=True)
    write(poly/'points', str(len(points))+'\n(\n'+''.join(
        f'({p[0]*1e-3:.14g} {p[1]*1e-3:.14g} {p[2]*1e-3:.14g})\n' for p in points)+')\n', 'vectorField')
    all_faces = internal+[face for group in boundary.values() for face in group]
    write(poly/'faces', str(len(all_faces))+'\n(\n'+''.join(
        '4('+' '.join(map(str, face))+')\n' for face, _, _ in all_faces)+')\n', 'faceList')
    write(poly/'owner', str(len(all_faces))+'\n(\n'+''.join(
        f'{owner}\n' for _, owner, _ in all_faces)+')\n', 'labelList')
    write(poly/'neighbour', str(len(internal))+'\n(\n'+''.join(
        f'{neighbour}\n' for _, _, neighbour in internal)+')\n', 'labelList')
    offset, btext = len(internal), str(len(PATCHES))+'\n(\n'
    for patch, faces in boundary.items():
        kind = 'patch' if patch.endswith(('Inlet', 'Outlet')) else 'wall'
        btext += f'{patch}\n{{ type {kind}; nFaces {len(faces)}; startFace {offset}; }}\n'
        offset += len(faces)
    write(poly/'boundary', btext+')\n', 'polyBoundaryMesh')
    zones = '9\n(\n'
    for material, name in enumerate(ZONES):
        labels = [cell for cell, value in enumerate(m['ids']) if value == material]
        zones += f'{name}\n{{ type cellZone; cellLabels List<label> {len(labels)}\n(\n'+'\n'.join(map(str, labels))+'\n); }\n'
    write(poly/'cellZones', zones+')\n', 'regIOobject')
    write(poly/'faceZones', '0\n(\n)\n', 'regIOobject')
    m['inlet_areas'] = dict(inlet_areas)
    m['inlet_face_areas'] = inlet_face_areas
    from ....mesh import PolyMesh
    return PolyMesh.from_case(case)
