#!/usr/bin/env python3
"""Read saved converged fields; distinguish hydraulic observables without a CFD run.

Run with project Python. All numbers use recorded geometry/configuration and
saved fields, not current defaults. Output goes to this evidence directory;
existing output is refused unless --replace-report is supplied. This archived
copy is invoked with explicit --case arguments from cases.json.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'source'))
from field_tools import block, polyhedral_geometry, values

R = 8.314462618
F = 96485.33212


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_mesh(case, cell_count):
    poly = case / 'constant/polyMesh'
    def body(name):
        text = (poly / name).read_text()
        match = re.search(r'\n\s*\d+\s*\n\((.*)\)\s*$', text, re.S)
        if not match:
            raise ValueError(f'Invalid mesh list: {name}')
        return match[1]
    points = np.fromstring(body('points').replace('(', ' ').replace(')', ' '), sep=' ').reshape(-1, 3)
    faces = []
    for size, row in re.findall(r'(\d+)\s*\(([^)]+)\)', body('faces')):
        face = [int(v) for v in row.split()]
        if len(face) != int(size):
            raise ValueError('Malformed face')
        faces.append(face)
    owner = np.fromstring(body('owner'), sep=' ', dtype=int)
    neighbour_internal = np.fromstring(body('neighbour'), sep=' ', dtype=int)
    neighbour = np.full(len(owner), -1, dtype=int)
    neighbour[:len(neighbour_internal)] = neighbour_internal
    geom = polyhedral_geometry(points, faces, owner, neighbour, cell_count)
    boundary = (poly / 'boundary').read_text()
    patches = {}
    for name in ('anodeInlet', 'anodeOutlet', 'cathodeInlet', 'cathodeOutlet',
                 'anodeTerminal', 'cathodeTerminal', 'externalWalls'):
        data = block(boundary, name)
        start = int(re.search(r'startFace\s+(\d+)', data)[1])
        count = int(re.search(r'nFaces\s+(\d+)', data)[1])
        patches[name] = np.arange(start, start + count)
    return dict(o=owner, n=neighbour, ni=len(neighbour_internal), patches=patches, **geom)


def rectangular_duct(width, height):
    """Poiseuille conductance and center/mean speed from odd Fourier series.

    Returns C=mu*Q/(dp/dx) [m4] and Umax/Umean.
    This is fully developed, no-slip, constant-viscosity, nonreacting theory.
    """
    a, b = max(width, height), min(width, height)
    n = np.arange(1., 1000., 2.)
    t = n * np.pi * a / (2 * b)
    factor = 1 - 192 * b / (np.pi**5 * a) * np.sum(np.tanh(t) / n**5)
    sech = 2 * np.exp(-t) / (1 + np.exp(-2 * t))
    center_sum = np.sum((-1.)**((n - 1) / 2) * (1 - sech) / n**3)
    return a * b**3 * factor / 12, 48 * center_sum / (np.pi**3 * factor)


def inspect(previous, output_directory):
    case = Path(previous['case_directory'])
    manifest = json.loads((case / 'case.json').read_text())
    cfg = manifest['config']
    design = json.loads((case / 'design.json').read_text())
    status = json.loads((case / 'postProcessing/p011/status.json').read_text())
    if status['converged'] is not True:
        raise ValueError(f'Unconverged case: {case}')
    final = case / str(int(status['iteration']))
    nc = int(manifest['cells'])
    a = read_mesh(case, nc)
    names = ('p', 'T', 'yr', 'yw', 's', 'material', 'srcGas', 'srcVapor', 'srcLiquid')
    texts = {name: (final / name).read_text() for name in names}
    fields = {name: values(text, 'internalField', nc) for name, text in texts.items()}
    utext = (final / 'U').read_text()
    velocity = values(utext, 'internalField', nc, 3)
    material = fields['material'].astype(int)
    flux_texts = {name: (final / ('phi' + name)).read_text() for name in ('Gas', 'React', 'Vapor', 'Liquid')}
    fluxes = {}
    for name, text in flux_texts.items():
        flux = np.zeros(len(a['o']))
        flux[:a['ni']] = values(text, 'internalField', a['ni'])
        for patch, idx in a['patches'].items():
            flux[idx] = values(block(text, patch), 'value', len(idx))
        fluxes[name] = flux
    def boundary(name, patch):
        idx = a['patches'][patch]
        text = block(utext if name == 'U' else texts[name], patch)
        if re.search(r'\bvalue\s', text):
            return values(text, 'value', len(idx), 3 if name == 'U' else 1)
        if not re.search(r'\btype\s+zeroGradient\s*;', text):
            raise ValueError(f'Unsupported boundary field: {name} {patch}')
        return velocity[a['o'][idx]] if name == 'U' else fields[name][a['o'][idx]]
    ports = {}
    raw = {}
    for patch in ('cathodeInlet', 'cathodeOutlet', 'anodeInlet', 'anodeOutlet'):
        idx = a['patches'][patch]
        area = a['area'][idx]
        ub = boundary('U', patch)
        pb = boundary('p', patch)
        tb = boundary('T', patch)
        yr, yw = boundary('yr', patch), boundary('yw', patch)
        molar_mass = yr * .002 + yw * .018 if patch.startswith('anode') else yr * .032 + yw * .018 + (1 - yr - yw) * .028
        rho = cfg['outlet_pressure'] / (R * tb) * molar_mass
        # Respect production molar-flux concentration: faceC=ct(owner) at the
        # outlet; prescribed inlet volume flow uses prescribed inlet T.
        flow_temperature = np.full(len(idx), cfg['temperature_K']) if patch.endswith('Inlet') else fields['T'][a['o'][idx]]
        q = np.abs(fluxes['Gas'][idx]) * R * flow_temperature / cfg['outlet_pressure']
        expected_sign = -1 if patch.endswith('Inlet') else 1
        if np.any(expected_sign * fluxes['Gas'][idx] <= 0):
            raise ValueError(f'Port backflow requires signed-weight review: {patch}')
        mass = .002*fluxes['React'][idx]+.018*fluxes['Vapor'][idx] if patch.startswith('anode') else (
            .032*fluxes['React'][idx]+.018*fluxes['Vapor'][idx]+.028*(fluxes['Gas'][idx]-fluxes['React'][idx]-fluxes['Vapor'][idx]))
        mass = expected_sign*mass
        if np.any(mass<=0):
            raise ValueError('Nonpositive incoming/outgoing conserved mass flux')
        if patch.endswith('Inlet'):
            # Danckwerts specifies total species flux, not Dirichlet face
            # composition. Incoming-feed density therefore follows the
            # prescribed species fluxes and T, not extrapolated scalar values.
            rho = mass/q
        dynamic = .5 * rho * np.sum(ub**2, axis=1)
        uq = np.abs(np.einsum('ij,ij->i', ub, a['normal'][idx])) * area
        raw[patch] = dict(p=pb, dynamic=dynamic, q=q, mass=mass, area=area)
        ports[patch] = dict(area_m2=float(area.sum()),
            static_area_mean_Pa=float(np.average(pb, weights=area)),
            static_volume_flow_mean_Pa=float(np.average(pb, weights=q)),
            static_mass_flow_mean_Pa=float(np.average(pb, weights=mass)),
            total_area_mean_Pa=float(np.average(pb + dynamic, weights=area)),
            total_volume_flow_mean_Pa=float(np.average(pb + dynamic, weights=q)),
            total_mass_flow_mean_Pa=float(np.average(pb + dynamic, weights=mass)),
            static_min_Pa=float(pb.min()), static_max_Pa=float(pb.max()),
            dynamic_min_Pa=float(dynamic.min()), dynamic_max_Pa=float(dynamic.max()),
            volume_flow_from_conserved_molar_flux_m3_s=float(q.sum()),
            volume_flow_from_saved_U_m3_s=float(uq.sum()),
            signed_molar_flux_mol_s=float(fluxes['Gas'][idx].sum()),
            conserved_mass_flux_magnitude_kg_s=float(mass.sum()),
            max_speed_m_s=float(np.linalg.norm(ub, axis=1).max()),
            max_pressure_location_m=a['face_centers'][idx[np.argmax(pb)]].tolist())
    pin, pout = ports['cathodeInlet'], ports['cathodeOutlet']
    definitions = {}
    for key in ('static_area_mean_Pa', 'static_volume_flow_mean_Pa', 'static_mass_flow_mean_Pa',
                'total_area_mean_Pa', 'total_volume_flow_mean_Pa', 'total_mass_flow_mean_Pa'):
        definitions[key.replace('_mean', '_drop')] = pin[key] - pout[key]
    ri, ro = raw['cathodeInlet'], raw['cathodeOutlet']
    definitions['static_pressure_work_divided_by_inlet_Q_Pa'] = float((ri['p'] @ ri['q'] - ro['p'] @ ro['q']) / ri['q'].sum())
    definitions['total_mechanical_pressure_work_divided_by_inlet_Q_Pa'] = float(((ri['p'] + ri['dynamic']) @ ri['q'] - (ro['p'] + ro['dynamic']) @ ro['q']) / ri['q'].sum())
    definitions['inlet_point_max_minus_outlet_point_min_Pa'] = pin['static_max_Pa'] - pout['static_min_Pa']
    definitions['inlet_point_min_minus_outlet_point_max_Pa'] = pin['static_min_Pa'] - pout['static_max_Pa']
    for name, ids in (('cathode_channel', (1,)), ('all_cathode_gas', (1, 2, 3)), ('both_electrodes_gas', (1, 2, 3, 5, 6, 7))):
        mask = np.isin(material, ids)
        low = min(float(fields['p'][mask].min()), pin['static_min_Pa'], pout['static_min_Pa'])
        high = max(float(fields['p'][mask].max()), pin['static_max_Pa'], pout['static_max_Pa'])
        definitions[name + '_range_including_ports_Pa'] = high - low
    with (case/'postProcessing/p011/history.csv').open() as stream:
        history = list(csv.DictReader(stream))
    if int(float(history[-1]['iteration'])) != int(status['iteration']):
        raise ValueError('History and status iteration differ')
    if not math.isclose(definitions['static_area_drop_Pa'], float(history[-1]['pressure_drop_Pa']), rel_tol=1e-12):
        raise ValueError('Independent area mean disagrees with final solver history')
    if 'cathode_port_area_mean_drop_Pa' in previous and not math.isclose(definitions['static_area_drop_Pa'], previous['cathode_port_area_mean_drop_Pa'], rel_tol=1e-12):
        raise ValueError('Independent area mean disagrees with prior field audit')
    ct = cfg['outlet_pressure'] / (R * fields['T'])
    inter = a['n'] >= 0
    face_ct = ct[a['o']].copy()
    face_ct[inter] = 2 / (1 / ct[a['o'][inter]] + 1 / ct[a['n'][inter]])
    # Exact mesh-plane sums, not U*area. Tapered cross-sections are planar in
    # x. The fluxes at channel/GDL interfaces are not counted as axial planes.
    plane = inter & (np.abs(a['normal'][:, 0]) > 1 - 1e-10)
    nx = len(np.unique(np.round(a['face_centers'][plane, 0], 12))) + 1
    rows = []
    for ix in range(1, nx):
        xi = design['length_mm'] * 1e-3 * ix / nx
        selected = plane & np.isclose(a['face_centers'][:, 0], xi, rtol=0, atol=1e-11)
        row = dict(x_m=xi)
        for region, ids in (('channel', (1,)), ('all_cathode', (1, 2, 3))):
            mask = selected & np.isin(material[a['o']], ids) & np.isin(material[np.maximum(a['n'], 0)], ids)
            sign = np.sign(a['normal'][mask, 0])
            row[region + '_gas_mol_s'] = float(fluxes['Gas'][mask] @ sign)
            row[region + '_gas_volume_m3_s'] = float((fluxes['Gas'][mask] / face_ct[mask]) @ sign)
            row[region + '_vapor_mol_s'] = float(fluxes['Vapor'][mask] @ sign)
            row[region + '_liquid_mol_s'] = float(fluxes['Liquid'][mask] @ sign)
            if region == 'channel':
                row['channel_area_m2'] = float(a['area'][mask].sum())
                row['channel_bulk_speed_m_s'] = row['channel_gas_volume_m3_s'] / row['channel_area_m2']
        rows.append(row)
    label = previous['label']
    with (output_directory / (label + '-axial-flux.csv')).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    channel = material == 1
    max_idx = np.flatnonzero(channel)[np.argmax(np.linalg.norm(velocity[channel], axis=1))]
    total_pressure_correction_bound = max(pin['dynamic_max_Pa'], pout['dynamic_max_Pa'])
    for kind in ('area', 'volume_flow', 'mass_flow'):
        if abs(definitions[f'total_{kind}_drop_Pa']-definitions[f'static_{kind}_drop_Pa']) > total_pressure_correction_bound+1e-12:
            raise ValueError('Total/static normalized-average bound violated')
    for key in ('static_volume_flow_drop_Pa','static_mass_flow_drop_Pa','static_pressure_work_divided_by_inlet_Q_Pa'):
        if not math.isclose(definitions[key],definitions['static_area_drop_Pa'],rel_tol=1e-10):
            raise ValueError('Uniform-inlet pressure averaging identity violated')
    qin = pin['volume_flow_from_conserved_molar_flux_m3_s']
    length = design['length_mm'] * 1e-3
    positions = np.linspace(0, 1, 2001)
    w0, w1 = design['cathode_inlet_width_mm'] * 1e-3, design['cathode_outlet_width_mm'] * 1e-3
    h0, h1 = design['cathode_inlet_height_mm'] * 1e-3, design['cathode_outlet_height_mm'] * 1e-3
    conductance = np.array([rectangular_duct(w0 + t*(w1-w0), h0 + t*(h1-h0))[0] for t in positions])
    area = (w0 + positions*(w1-w0)) * (h0 + positions*(h1-h0))
    scale = dict(interpretation='Slowly varying local fully developed constant-flow estimate; omits entrance/inertia/porous flow/reaction and is not a bound on the full reacting CFD.',
        constant_inlet_flow_dp_Pa=float(cfg['air_viscosity'] * qin * length * np.trapezoid(1/conductance, positions)),
        inlet_peak_to_mean_factor=rectangular_duct(w0, h0)[1],
        outlet_peak_to_mean_factor=rectangular_duct(w1, h1)[1],
        inlet_area_m2=w0*h0, outlet_area_m2=w1*h1, maximum_interior_area_m2=float(area.max()),
        fixed_flow_inlet_fully_developed_peak_m_s=qin/(w0*h0)*rectangular_duct(w0,h0)[1],
        fixed_flow_outlet_fully_developed_peak_m_s=qin/(w1*h1)*rectangular_duct(w1,h1)[1])
    # Fully developed pressure-gradient fit away from entrance/outlet. This
    # is an axial line fit in channel slab averages, not |grad p| integrated
    # through dissimilar porous layers.
    centers = a['centers']; volume = a['volumes']
    plane_x, plane_p = [], []
    for ix in range(nx):
        mask = channel & (centers[:,0] >= ix*length/nx) & (centers[:,0] < (ix+1)*length/nx)
        plane_x.append(float(np.average(centers[mask,0],weights=volume[mask])))
        plane_p.append(float(np.average(fields['p'][mask],weights=volume[mask])))
    fit = (np.array(plane_x) > .3*length) & (np.array(plane_x) < .7*length)
    slope = np.polyfit(np.array(plane_x)[fit], np.array(plane_p)[fit], 1)[0]
    definitions['interior_axial_gradient_times_length_Pa'] = float(-slope * length)
    inputs = [case/'case.json', case/'design.json', case/'postProcessing/p011/status.json',case/'postProcessing/p011/history.csv']
    inputs += [final/name for name in (*names, 'U', 'phiGas', 'phiReact', 'phiVapor', 'phiLiquid')]
    inputs += [case/'constant/polyMesh'/name for name in ('points','faces','owner','neighbour','boundary')]
    return dict(label=label, case_directory=str(case), iteration=int(status['iteration']),
        model_revision=manifest['model_revision'], configuration_sha256=sha(case/'case.json'),
        pressure_definitions=definitions, ports=ports, local_duct_scale=scale,
        rigorous_saved_port_dynamic_pressure_bound_Pa=total_pressure_correction_bound,
        dynamic_bound_statement='For any of area/positive-volume-flow/positive-mass-flow normalized port means, |delta(total pressure)-delta(static pressure)| <= max(max_inlet(0.5*rho*U^2),max_outlet(0.5*rho*U^2)). This bound uses saved port states; no sign/reversal change is present.',
        cathode_peak_speed_m_s=float(np.linalg.norm(velocity[max_idx])),
        cathode_peak_speed_location_m=centers[max_idx].tolist(),
        cathode_channel_saturation_volume_mean=float(np.average(fields['s'][channel],weights=volume[channel])),
        cathode_channel_saturation_max=float(fields['s'][channel].max()),
        conditional_linear_viscosity_mixture_max_relative_change=float(fields['s'][channel].max()*(cfg['liquid_viscosity']/cfg['air_viscosity']-1)),
        viscosity_mixture_caveat='Diagnostic only: mu_mix=(1-s)*mu_g+s*mu_l. Xia names liquid-gas mixture viscosity but does not state this mixing law. This bound does not represent resolved droplets/slugs or interfacial capillary losses.',
        gas_source_by_region_mol_s={str(i):float(fields['srcGas'][material==i] @ volume[material==i]) for i in (1,2,3,5,6,7)},
        axial_flux_file=label+'-axial-flux.csv',
        input_sha256={str(path.relative_to(case)):sha(path) for path in inputs})


def paper_consistency(q_model):
    paper = dict(CFC=dict(j_A_cm2=1.2021, power_density_mW_cm2=480.84, dp_Pa=14.23, maxU_m_s=.824),
        GA=dict(j_A_cm2=1.3729, power_density_mW_cm2=549.16, dp_Pa=15.88, fitness=3.1169),
        IGA=dict(j_A_cm2=1.4307, power_density_mW_cm2=572.28, dp_Pa=16.05, fitness=2.9673,maxU_m_s=.909))
    for case in ('GA', 'IGA'):
        p = paper[case]
        # mW/cm2 -> W/m2 multiplies by10. Q/A is independent of the assumed
        # active area; Q uses the explicit40mm2 repeat-area reconstruction.
        p['inferred_Q_over_active_area_m_s'] = p['fitness'] * p['power_density_mW_cm2'] * 10 / (1e5*p['dp_Pa'])
        p['inferred_Q_m3_s_if_active_area40mm2'] = p['inferred_Q_over_active_area_m_s'] * 4e-5
        p['ratio_to_model_inlet_Q'] = p['inferred_Q_m3_s_if_active_area40mm2'] / q_model
        # Conservative interval using half the last displayed digit in all
        # three printed quantities. The intervals test rounding alone.
        lo = (p['fitness']-.00005)*(p['power_density_mW_cm2']-.005)*10/(1e5*(p['dp_Pa']+.005))
        hi = (p['fitness']+.00005)*(p['power_density_mW_cm2']+.005)*10/(1e5*(p['dp_Pa']-.005))
        p['inferred_Q_over_area_rounding_interval_m_s'] = [lo,hi]
    ga, iga = paper['GA'],paper['IGA']
    ratio = ga['inferred_Q_over_active_area_m_s']/iga['inferred_Q_over_active_area_m_s']
    conductance, peak_ratio = rectangular_duct(.001,.001)
    square_q_from_peak = paper['CFC']['maxU_m_s']/peak_ratio*1e-6
    return dict(paper=paper, derivation='f=k*(dp*Q)/(PD*A) => Q/A=f*PD/(k*dp), with k=100000 and PD in W/m2.',
        GA_to_IGA_inferred_Q_over_area_ratio=ratio,
        inferred_equal_feed_rounding_intervals_overlap=not(ga['inferred_Q_over_area_rounding_interval_m_s'][0]>iga['inferred_Q_over_area_rounding_interval_m_s'][1]),
        conclusion='GA/IGA imply different Q/A by about1.88%, beyond their displayed rounding intervals. The paper says same inlet velocity for CFC/OFC; GA/IGA share1mm2 endpoints and presumed same active area. Do not select either inferred feed as an exact recovered input.',
        CFC_square_duct_scale_from_reported_peak=dict(Q_m3_s=square_q_from_peak,
            viscosity_Pa_s=2e-5, length_m=.02,
            fully_developed_dp_Pa=2e-5*square_q_from_peak*.02/conductance,
            viscosity_needed_if_fully_developed_dp14p23_Pa_s=paper['CFC']['dp_Pa']*conductance/(square_q_from_peak*.02),
            note='Scale check using no-slip fully developed square profile, not a fit recommendation or exact reacting-flow bound.'),
        IGA_over_CFC_paper_peak_ratio=paper['IGA']['maxU_m_s']/paper['CFC']['maxU_m_s'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replace-report', action='store_true')
    parser.add_argument('--case', action='append', metavar='LABEL=PATH',
                        help='Read another converged case; repeat for multiple cases. Default: archived seven v8 cases.')
    parser.add_argument('--output', type=Path, default=HERE,
                        help='Output directory; use a different directory for new model states.')
    args = parser.parse_args()
    output_directory=args.output.resolve()
    output = output_directory/'pressure-reconstruction.json'
    if output.exists() and not args.replace_report:
        raise FileExistsError(output)
    previous_path = HERE/'source/v8-static-pressure-diagnostic.json'
    if args.case:
        specifications=[]
        for item in args.case:
            label,separator,path=item.partition('=')
            if not separator or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',label):
                raise ValueError('--case requires LABEL=PATH with a filename-safe label')
            if label in {case['label'] for case in specifications}:
                raise ValueError('Duplicate case label')
            specifications.append(dict(label=label,case_directory=str(Path(path).resolve())))
    else:
        specifications=json.loads(previous_path.read_text())['cases']
    output_directory.mkdir(parents=True,exist_ok=True)
    cases = [inspect(case,output_directory) for case in specifications]
    square_conductance,square_peak=rectangular_duct(.001,.001)
    if not math.isclose(1e-12/square_conductance,28.454153769562,rel_tol=1e-10):
        raise ValueError('Square-duct Fourier conductance self-check failed')
    if not math.isclose(square_peak,2.096256,rel_tol=1e-7):
        raise ValueError('Square-duct peak-to-mean self-check failed')
    report = dict(scope=f'Read-only pressure-definition reconstruction, {len(cases)} completed field sets; not a new CFD run and not paper validation.',
        model_changes=False, paper_validated=False,
        dimensions=dict(Econ='Pa * m/s * m2 = W',
            pressure_symbol='Li Eq19 calls its nabla-p-c symbol a cathode pressure drop with unitsPa; it is a scalar difference in that equation.',
            independent_notation_check='Li Fig6 on the same page6 labels the COMSOL output explicitly as Delta-p-c, supporting a scalar pressure difference.',
            gradient_rejection='A literal gradient(Pa/m)*u(m/s)*A(m2) has unitsW/m, contradicting Econ(W). No extra length factor or output multiplier is justified.'),
        definitions=dict(default='Area-mean inlet static gas pressure minus area-mean outlet static gas pressure.',
            pumping_work='Integral(p_in*u_n,in*dA)-Integral(p_out*u_n,out*dA), with u_n,in=-U.n_outward and u_n,out=U.n_outward. Uniform prescribed inlet and zero gauge outlet make this exactly Qin*default deltaP, including nonuniform inlet pressure.',
            mechanical_work_caveat='Integrated pressure/kinetic work divided by Qin uses the saved zero-outlet gauge and differing reacting inlet/outlet flows. It is an alternative diagnostic, not a complete gauge-invariant mechanical-energy balance: source-volume and reaction contributions would also be required.',
            total_pressure='Static+rho*|U|^2/2; reported separately because it is a distinct observable. Normalized port averages do not require equal inlet/outlet flow.',
            density_and_mass_weight='Inlet density uses prescribed incoming species fluxes and T because scalar BCs are Danckwerts; outlet density uses saved extrapolated state. Mass weights use conserved species molar fluxes times molar masses, rather than rho times cell-centered U.',
            point_extrema='Pointwise inlet maxima are sensitive to the uniform-inlet/no-slip corner and are not the pressure-work average.',
            global_range='Whole cathode gas extrema include CL Darcy pressure variations. Both-electrode extrema additionally mix disconnected gas domains. Neither equals pumping loss at the cathode ports.',
            interior_gradient='Linear fit to channel slab-average p for0.3L<x<0.7L, multiplied byL; an independent viscous scale, not a replacement of port drop.'),
        cases=cases, source_consistency=paper_consistency(cases[0]['ports']['cathodeInlet']['volume_flow_from_conserved_molar_flux_m3_s']),
        extraction_defect_found=False,
        script_sha256=sha(Path(__file__)), prior_evidence_sha256=sha(previous_path) if not args.case else None,
        parser_sha256=sha(HERE/'source/field_tools.py'))
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for case in cases:
        d=case['pressure_definitions']
        print(case['label'], 'static=',d['static_area_drop_Pa'], 'total=',d['total_volume_flow_drop_Pa'],
              'point-max=',d['inlet_point_max_minus_outlet_point_min_Pa'],
              'all-cathode=',d['all_cathode_gas_range_including_ports_Pa'], flush=True)
    print(output)


if __name__ == '__main__':
    main()
