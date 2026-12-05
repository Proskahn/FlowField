#!/usr/bin/env python3
"""Read qualified barycentric P011 cases; never launch CFD or alter a case.

Each invocation creates a NEW output archive for exactly the supplied cases.
It does not infer a complete mesh matrix or declare agreement with the paper.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'source'))
from field_tools import block, polyhedral_geometry, values

from flowfield.evaluation import CaseEvaluator
from flowfield.problems.level1_small_continuous.p011.evaluation import CASE
from flowfield.problems.level1_small_continuous.p011.reference import reference_summary

R = 8.314462618
F = 96485.33212
PORTS = ('cathodeInlet', 'cathodeOutlet', 'anodeInlet', 'anodeOutlet')
REGIONS = {1:'cathode_channel', 2:'cathode_GDL', 3:'cathode_CL',
           5:'anode_CL', 6:'anode_GDL', 7:'anode_channel'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(recorded, audited, label):
    if isinstance(audited, dict):
        if not isinstance(recorded, dict) or set(recorded) != set(audited):
            raise ValueError(f'{label}: result/audit keys differ')
        for key in audited:
            compare(recorded[key], audited[key], f'{label}.{key}')
    elif isinstance(audited, list):
        if not isinstance(recorded, list) or len(recorded) != len(audited):
            raise ValueError(f'{label}: result/audit lists differ')
        for i, value in enumerate(audited):
            compare(recorded[i], value, f'{label}[{i}]')
    elif isinstance(audited, (int, float)) and not isinstance(audited, bool):
        if (isinstance(recorded, bool) or not isinstance(recorded, (int, float))
                or not math.isfinite(recorded) or not math.isfinite(audited)
                or not math.isclose(recorded, audited, rel_tol=1e-10, abs_tol=1e-13)):
            raise ValueError(f'{label}: numerical result disagrees with audit')
    elif type(recorded) is not type(audited) or recorded != audited:
        raise ValueError(f'{label}: recorded metadata disagrees with audit')


def verify_hashes(root, expected):
    checked = {}
    for name, digest in expected.items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError(f'Unsafe recorded relative path: {name}')
        checked[name] = sha(root/path)
        if checked[name] != digest:
            raise ValueError(f'Recorded input/source changed: {root/path}')
    return checked


def case_directory(path):
    path = Path(path).resolve()
    matches = ([path/'case.json'] if (path/'case.json').is_file() else [])
    matches += sorted(path.glob('P011-*/case.json'))
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one direct or child case: {path}')
    return matches[0].parent


def read_mesh(case, cells):
    poly = case/'constant/polyMesh'
    def body(name):
        match = re.search(r'\n\s*\d+\s*\n\((.*)\)\s*$', (poly/name).read_text(), re.S)
        if not match:
            raise ValueError(f'Invalid mesh list: {name}')
        return match[1]
    points = np.fromstring(body('points').replace('(', ' ').replace(')', ' '), sep=' ').reshape(-1, 3)
    faces = []
    for count, text in re.findall(r'(\d+)\s*\(([^)]+)\)', body('faces')):
        face = [int(x) for x in text.split()]
        if len(face) != int(count):
            raise ValueError('Malformed mesh face')
        faces.append(face)
    owner = np.fromstring(body('owner'), sep=' ', dtype=int)
    internal = np.fromstring(body('neighbour'), sep=' ', dtype=int)
    neighbour = np.full(len(owner), -1, dtype=int); neighbour[:len(internal)] = internal
    geom = polyhedral_geometry(points, faces, owner, neighbour, cells)
    boundary = (poly/'boundary').read_text(); patches = {}
    for name in (*PORTS, 'anodeTerminal', 'cathodeTerminal', 'externalWalls'):
        text = block(boundary, name)
        start, count = (int(re.search(key+r'\s+(\d+)', text)[1]) for key in ('startFace', 'nFaces'))
        patches[name] = np.arange(start, start+count)
    return dict(o=owner, n=neighbour, ni=len(internal), patches=patches, **geom)


def rectangular_duct(width, height):
    """Constant-viscosity fully developed conductance and peak/mean ratio."""
    if min(width, height) <= 0:
        raise ValueError('Duct dimensions must be positive')
    a, b = max(width, height), min(width, height)
    n = np.arange(1., 1000., 2.); t = n*np.pi*a/(2*b)
    factor = 1-192*b/(np.pi**5*a)*np.sum(np.tanh(t)/n**5)
    sech = 2*np.exp(-t)/(1+np.exp(-2*t))
    peak = np.sum((-1.)**((n-1)/2)*(1-sech)/n**3)
    return a*b**3*factor/12, 48*peak/(np.pi**3*factor)


def weighted_mean(value, weight):
    denominator = float(np.sum(weight))
    return float(np.asarray(value)@np.asarray(weight)/denominator) if denominator != 0 else None


def pressure_work(pressure_and_outward_flux):
    """Mechanical work entering the selected ports, using outward flux signs."""
    return -sum(float(np.asarray(p)@np.asarray(q)) for p, q in pressure_and_outward_flux)


def port_statistics(pressure, dynamic, area, volume, mass, inlet):
    """Flux signs are outward. Absolute and signed means stay separate."""
    result = {}
    weights = dict(area=area, abs_volume_flow=np.abs(volume), abs_mass_flow=np.abs(mass),
                   signed_volume_flow=volume, signed_mass_flow=mass)
    for name, weight in weights.items():
        result['static_'+name+'_mean_Pa'] = weighted_mean(pressure, weight)
        result['total_'+name+'_mean_Pa'] = weighted_mean(pressure+dynamic, weight)
    direction = -1 if inlet else 1
    result.update(area_m2=float(np.sum(area)), signed_outward_volume_flow_m3_s=float(np.sum(volume)),
        signed_outward_mass_flow_kg_s=float(np.sum(mass)),
        gross_inflow_volume_m3_s=float(np.maximum(-volume, 0).sum()),
        gross_outflow_volume_m3_s=float(np.maximum(volume, 0).sum()),
        counterflow_faces=int(np.count_nonzero(direction*volume < 0)),
        static_min_Pa=float(np.min(pressure)), static_max_Pa=float(np.max(pressure)),
        dynamic_min_Pa=float(np.min(dynamic)), dynamic_max_Pa=float(np.max(dynamic)))
    return result


def point(value, region, support, index, location, material=None):
    return dict(pressure_Pa=float(value), sign='positive' if value > 0 else 'negative' if value < 0 else 'zero',
                region=region, material_id=material, support=support, index=int(index), location_m=np.asarray(location).tolist())


def range_record(points):
    low, high = min(points, key=lambda x:x['pressure_Pa']), max(points, key=lambda x:x['pressure_Pa'])
    return dict(minimum=low, maximum=high, range_Pa=high['pressure_Pa']-low['pressure_Pa'],
                extrema_in_different_electrodes=low['region'].startswith('anode') != high['region'].startswith('anode'),
                is_cathode_port_pumping_loss=False)


def qualify(item):
    case = case_directory(item['case_directory'])
    manifest = json.loads((case/'case.json').read_text())
    result = json.loads((case/'result.json').read_text())
    status = json.loads((case/'postProcessing/p011/status.json').read_text())
    if (result.get('status') != 'ok' or result.get('paper_validated') is not False
            or status.get('converged') is not True):
        raise ValueError(f'{item["label"]}: successful qualification is required')
    if (manifest['model_revision'] != 'tapered-pemfc-two-phase-v11'
            or manifest['config'].get('gas_velocity_frame') != 'mass_average'):
        raise ValueError('This supplement requires an explicit v11 mass-average case')
    for key in manifest:
        if json.dumps(result[key], sort_keys=True, allow_nan=False) != json.dumps(manifest[key], sort_keys=True, allow_nan=False):
            raise ValueError(f'{item["label"]}: result/manifest mismatch: {key}')
    if sha(case/'bin/flowfieldP011Foam') != result['solver_binary_sha256']:
        raise ValueError('Recorded solver binary changed')
    audited = CaseEvaluator(CASE).extract_results(case)
    for key in audited:
        compare(result[key], audited[key], item['label']+'.'+key)
    if 'qualified_observation' in item:
        previous = item['qualified_observation']
        if previous.get('numerical_audit_passed') is not True:
            raise ValueError('Input report observation is not numerically qualified')
        for key in ('config', 'config_sha256', 'model_revision'):
            if previous[key] != manifest[key]:
                raise ValueError(f'Input qualified report disagrees with case: {key}')
        verify_hashes(case, previous['final_field_sha256'])
        if previous['solver_binary_sha256'] != result['solver_binary_sha256']:
            raise ValueError('Qualified report binary hash differs')
    init = manifest.get('initialization'); init_checks = None
    if init:
        source = Path(init['source_case'])
        init_checks = dict(source_case=str(source),
            source_saved_sha256=verify_hashes(source, init['source_saved_sha256']),
            source_input_sha256=verify_hashes(source, init['source_input_sha256']),
            target_initial_sha256=verify_hashes(case, init['target_initial_sha256']))
    return case, manifest, status, audited, init_checks


def inspect(item, qualified):
    case, manifest, status, audited, init_checks = qualified
    cfg = manifest['config']; design = manifest['design_geometry']; final = case/str(int(status['iteration']))
    mesh = read_mesh(case, manifest['cells']); nc = manifest['cells']; owners = mesh['o']
    names = ('p', 'T', 'yr', 'yw', 's', 'material', 'U')
    texts = {name:(final/name).read_text() for name in names}
    fields = {name:values(texts[name], 'internalField', nc, 3 if name == 'U' else 1) for name in names}
    material = fields['material'].astype(int)
    flux = {}
    for name in ('Mass', 'Volume'):
        text = (final/('phi'+name)).read_text(); q = np.zeros(len(owners))
        q[:mesh['ni']] = values(text, 'internalField', mesh['ni'])
        for patch, idx in mesh['patches'].items():
            q[idx] = values(block(text, patch), 'value', len(idx))
        flux[name] = q
    def boundary(name, patch):
        idx = mesh['patches'][patch]; text = block(texts[name], patch)
        if re.search(r'\bvalue\s', text):
            return values(text, 'value', len(idx), 3 if name == 'U' else 1)
        if not re.search(r'\btype\s+zeroGradient\s*;', text):
            raise ValueError(f'Unsupported boundary state: {name}/{patch}')
        return fields[name][owners[idx]].copy()
    ports = {}; raw = {}; extrema = []; region_ranges = {}
    yw_feed = cfg['humidity_percent']*.01*101325*10**(-2.1794+.02953*(cfg['temperature_K']-273.15)
        -9.1837e-5*(cfg['temperature_K']-273.15)**2+1.4454e-7*(cfg['temperature_K']-273.15)**3)/cfg['outlet_pressure']
    for patch in PORTS:
        idx = mesh['patches'][patch]; area = mesh['area'][idx]
        p = boundary('p', patch); u = boundary('U', patch)
        q, mass = flux['Volume'][idx], flux['Mass'][idx]
        anode, inlet = patch.startswith('anode'), patch.endswith('Inlet')
        temperature = fields['T'][owners[idx]].copy()
        yr = fields['yr'][owners[idx]].copy(); yw = fields['yw'][owners[idx]].copy()
        reservoir = np.ones(len(idx), dtype=bool) if inlet else mass < 0
        temperature[reservoir] = cfg['temperature_K']; yw[reservoir] = yw_feed
        yr[reservoir] = (1-yw_feed)*(1 if anode else .21)
        rho = cfg['outlet_pressure']/(R*temperature)*(yr*(.002 if anode else .032)+yw*.018+(0 if anode else (1-yr-yw)*.028))
        # A zeroGradient saved patch is the viscous continuation. Incoming
        # convective momentum uses the declared reservoir normal carrier U.
        if not inlet:
            u[reservoir] = mesh['normal'][idx[reservoir]]*(q[reservoir]/area[reservoir])[:,None]
        scale = max(float(np.max(np.abs(mass))), 1e-30)
        if np.max(np.abs(mass-rho*q))/scale > 1e-10:
            raise ValueError('Port mass/volume fluxes disagree with the declared face EOS')
        dynamic = .5*rho*np.sum(u*u, axis=1)
        row = port_statistics(p, dynamic, area, q, mass, inlet)
        row.update(max_barycentric_speed_m_s=float(np.linalg.norm(u, axis=1).max()),
            signed_volume_from_boundary_U_m3_s=float(np.sum(np.einsum('ij,ij->i',u,mesh['normal'][idx])*area)),
            max_abs_U_volume_flux_difference_m3_s=float(np.max(np.abs(np.einsum('ij,ij->i',u,mesh['normal'][idx])*area-q))),
            dynamic_state='Saved barycentric boundary U/owner continuation for outflow; declared reservoir normal U for outlet inflow; mass-frame carrier EOS.',
            source_volume_flux='Saved phiVolume, not phiGas/ct', source_mass_flux='Saved phiMass')
        ports[patch] = row; raw[patch] = dict(p=p, dynamic=dynamic, q=q, mass=mass)
        for local in (int(np.argmin(p)), int(np.argmax(p))):
            extrema.append(point(p[local], patch, 'boundary_face', idx[local], mesh['face_centers'][idx[local]], int(material[owners[idx[local]]])))
    for identifier, region in REGIONS.items():
        idx = np.flatnonzero(material == identifier)
        points = [point(fields['p'][c], region, 'cell_center', c, mesh['centers'][c], identifier)
                  for c in (idx[np.argmin(fields['p'][idx])], idx[np.argmax(fields['p'][idx])])]
        extrema.extend(points); region_ranges[region] = range_record(points)
    ranges = {name:range_record([x for x in extrema if (not prefix or x['region'].startswith(prefix))])
              for name, prefix in [('cathode_gas_including_ports','cathode'), ('anode_gas_including_ports','anode'), ('both_electrodes_gas_including_ports','')]}
    ranges['cathode_channel_including_ports'] = range_record([x for x in extrema if x['region'] in ('cathode_channel','cathodeInlet','cathodeOutlet')])
    pin, pout = ports['cathodeInlet'], ports['cathodeOutlet']; drops = {}
    for key in pin:
        if key.endswith('_mean_Pa'):
            drops[key.replace('_mean','_drop')] = pin[key]-pout[key] if pin[key] is not None and pout[key] is not None else None
    qin = -raw['cathodeInlet']['q'].sum()
    if qin <= 0:
        raise ValueError('Cathode inlet flow must be positive inward')
    for label, total in [('static_pressure_work',False), ('total_mechanical_pressure_work',True)]:
        work = pressure_work([(raw[name]['p']+(raw[name]['dynamic'] if total else 0), raw[name]['q'])
                              for name in ('cathodeInlet','cathodeOutlet')])
        drops[label+'_W'] = work; drops[label+'_divided_by_inlet_Q_Pa'] = work/qin
    bound = max(pin['dynamic_max_Pa'], pout['dynamic_max_Pa'])
    for name in ('area','abs_volume_flow','abs_mass_flow'):
        if abs(drops['total_'+name+'_drop_Pa']-drops['static_'+name+'_drop_Pa']) > bound+1e-12:
            raise ValueError('Positive-weight total/static pressure bound failed')
    for key, actual in [('pressure_drop_Pa',drops['static_area_drop_Pa']),('inlet_flow_m3_s',qin)]:
        compare(actual, audited['metrics'][key], 'independent_pressure.'+key)
    with (case/'postProcessing/p011/history.csv').open() as stream:
        last = list(csv.DictReader(stream))[-1]
    if int(float(last['iteration'])) != int(status['iteration']):
        raise ValueError('Final history and status iterations differ')
    compare(drops['static_area_drop_Pa'], float(last['pressure_drop_Pa']), 'independent_pressure.history')
    channel = np.flatnonzero(material == 1); peak = channel[np.argmax(np.linalg.norm(fields['U'][channel], axis=1))]
    declared_q = cfg['reference_current_density']*design['active_area_m2']*cfg['cathode_stoichiometry']/(4*F*.21*(1-yw_feed))*R*cfg['temperature_K']/cfg['outlet_pressure']
    compare(qin, declared_q, 'independent_pressure.fixed_feed')
    conductance, peak_ratio = rectangular_duct(.001,.001); length = design['length_mm']*.001
    reference_name = next((name for name, ref in reference_summary()['designs'].items()
        if ref['geometry']['normalized_design'] == design['normalized_design']), None)
    published = {'CFC':14.23,'GA':15.88,'IGA':16.05}.get(reference_name)
    square_scale = dict(side_m=.001, length_m=length, viscosity_Pa_s=cfg['air_viscosity'],
        declared_inlet_Q_m3_s=declared_q, independently_read_inlet_Q_m3_s=float(qin),
        fully_developed_pressure_drop_Pa=cfg['air_viscosity']*declared_q*length/conductance,
        fully_developed_peak_to_mean_ratio=peak_ratio,
        fully_developed_peak_speed_m_s=peak_ratio*declared_q/1e-6,
        paper_CFC_cross_section_maximum_m_s=.824,
        conditional_paper_velocity_scale_drop_Pa=cfg['air_viscosity']*(.824/peak_ratio*1e-6)*length/conductance,
        caveat='Constant-viscosity, nonreacting, fully developed square-duct scale. Omits entrance, porous exchange and phase/reaction sources; not a rigorous CFD bound or an exact feed inference from the paper cross-section maximum.')
    hashes = {str(path.relative_to(case)):sha(path) for path in sorted(final.iterdir()) if path.is_file()}
    hashes.update({name:sha(case/name) for name in ('case.json','design.json','result.json','postProcessing/p011/status.json','postProcessing/p011/history.csv','bin/flowfieldP011Foam')})
    return dict(label=item['label'], case_directory=str(case), reference_design=reference_name,
        variant=item.get('variant'), model_revision=manifest['model_revision'], config=cfg,
        config_sha256=manifest['config_sha256'], mesh=cfg['mesh'], cells=nc, iteration=int(status['iteration']),
        initialization=manifest.get('initialization'), initialization_provenance=init_checks,
        numerical_qualification_passed=True, independent_audit=audited,
        current_density_A_cm2=audited['metrics']['current_density_A_cm2'], published_cathode_drop_Pa=published,
        valid_cathode_port_static_drop_relative_error=(drops['static_area_drop_Pa']/published-1 if published else None),
        ports=ports, cathode_pressure_definitions=drops, material_pressure_ranges=region_ranges,
        range_observables=ranges, positive_weight_total_static_difference_bound_Pa=bound,
        bound_scope='Area and absolute-flow weighted normalized means only. Signed means with counterflow are not covered.',
        cathode_channel_cell_max_barycentric_speed_m_s=float(np.linalg.norm(fields['U'][peak])),
        cathode_channel_maximum_location_m=mesh['centers'][peak].tolist(),
        cathode_channel_maximum_cell=int(peak), fixed_feed_square_duct_scale=square_scale,
        actual_input_sha256=verify_hashes(case, manifest['input_sha256']), observed_saved_sha256=hashes,
        cross_electrode_range_warning='The anode and cathode are disconnected pressure domains, each with its own outlet reference. A range spanning them is not cathode inlet-to-outlet pumping loss and depends on their relative pressure reference. It is not adopted as the objective.',
        pressure_work_sign='Outward-positive phiVolume: pressure work = -sum_ports(p*phiVolume). Qin is -sum_cathodeInlet(phiVolume). This diagnostic uses the recorded zero-outlet gauge; production pumping work is Qin times the static area port drop.',
        paper_validated=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--case', action='append', metavar='LABEL=PATH')
    selection.add_argument('--qualified-report', type=Path)
    parser.add_argument('--variant', action='append', help='Filter variants from a qualified reconstruction report')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Choose a new output archive; existing evidence is immutable')
    if args.variant and not args.qualified_report:
        parser.error('--variant requires --qualified-report')
    report_input = None
    if args.qualified_report:
        report_input = json.loads(args.qualified_report.read_text())
        if report_input.get('numerical_audits_passed') is not True or report_input.get('paper_validated') is not False:
            raise ValueError('Input must be a qualified reconstruction report without a paper-validation claim')
        items = [dict(label=x['label'], case_directory=x['case_directory'], variant=x['variant'], qualified_observation=x)
                 for x in report_input['observations'] if not args.variant or x['variant'] in args.variant]
    else:
        items = []
        for value in args.case:
            label, separator, path = value.partition('=')
            if not separator:
                raise ValueError('--case requires LABEL=PATH')
            items.append(dict(label=label, case_directory=path))
    labels = [x['label'] for x in items]
    if not labels or len(set(labels)) != len(labels) or any(not x or Path(x).name != x or x in ('.','..') for x in labels):
        raise ValueError('Select nonempty, unique, simple case labels')
    # All gates run before any output archive is created.
    qualified = [qualify(item) for item in items]
    rows = [inspect(item, case) for item, case in zip(items, qualified)]
    sources = {str(Path(module.__file__).resolve()):sha(module.__file__)
               for name, module in list(sys.modules.items()) if name.startswith('flowfield')
               and getattr(module, '__file__', None) and Path(module.__file__).suffix == '.py'}
    result = dict(scope='Pressure observables for exactly the supplied qualified v11 cases; no complete-matrix or mesh-ranking conclusion.',
        cases=rows, numerical_audits_passed=True, calibration_performed=False, paper_validated=False,
        cfd_launched=False, final_matrix_summary=False, qualification_python=sys.executable,
        qualification_source_sha256=sources, extractor_sha256=sha(Path(__file__)),
        field_parser_sha256=sha(HERE/'source/field_tools.py'),
        qualified_report_input=(dict(path=str(args.qualified_report.resolve()),sha256=sha(args.qualified_report)) if args.qualified_report else None),
        source_definition='Li2026 Eq19/Fig6 and Xia2021 Eq28 specify cathode pressure difference times cathode inlet volume flow. Cross-electrode ranges are not that observable.',
        spatial_reference_caveat='Paper velocity plots selected cross sections. Global saved channel-cell speed is only a scale comparison, not an identical selection.')
    args.output.mkdir(parents=True)
    (args.output/'source').mkdir(); shutil.copy2(Path(__file__), args.output/'pressure_audit.py')
    shutil.copy2(HERE/'source/field_tools.py', args.output/'source/field_tools.py')
    if args.qualified_report:
        shutil.copy2(args.qualified_report, args.output/'qualified-input-report.json')
    for row in rows:
        target = args.output/row['label']; target.mkdir(); case = Path(row['case_directory'])
        for name in ('case.json','design.json','result.json'):
            shutil.copy2(case/name,target/name)
        (target/'independent-audit.json').write_text(json.dumps(row.pop('independent_audit'),indent=2,allow_nan=False)+'\n')
    (args.output/'pressure-report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    inventory = {str(path.relative_to(args.output)):sha(path) for path in sorted(args.output.rglob('*')) if path.is_file()}
    (args.output/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output), cases=[dict(label=x['label'],
        static_port_drop_Pa=x['cathode_pressure_definitions']['static_area_drop_Pa'],
        total_volume_weighted_port_drop_Pa=x['cathode_pressure_definitions']['total_abs_volume_flow_drop_Pa'],
        cathode_gas_range_Pa=x['range_observables']['cathode_gas_including_ports']['range_Pa'],
        both_electrode_range_Pa=x['range_observables']['both_electrodes_gas_including_ports']['range_Pa']) for x in rows],
        final_matrix_summary=False, paper_validated=False),indent=2))


if __name__ == '__main__':
    main()
