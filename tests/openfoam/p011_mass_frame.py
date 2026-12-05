#!/usr/bin/env python3
"""One-CPU manufactured verification of the unchanged P011 mass-flow operator.

Scalar fields and sources are prescribed, not solved. This verifies continuity,
variable-density pressure/Darcy coupling, the channel momentum fixed point and
face-frame identities; it is not coupled fuel-cell or paper validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

import numpy as np
from flowfield.problems.level1_small_continuous.p011.config import TaperedConfig
from flowfield.problems.level1_small_continuous.p011.runtime import eigen_headers
from p011_hydraulics import header, mesh_dictionary


RGAS = 8.314462618
FARADAY = 96485.33212


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(output):
    files = [{"path": str(p.relative_to(output)), "bytes": p.stat().st_size,
              "sha256": sha256(p)} for p in sorted(output.rglob('*'))
             if p.is_file() and p.name != 'inventory.json']
    (output/'inventory.json').write_text(json.dumps({"files": files}, indent=2)+'\n')


def prepare(output, image, suite='all'):
    root = Path(__file__).resolve().parents[2]
    production = root/'src/flowfield/problems/level1_small_continuous/p011/solver'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite evidence: {output}')
    source = output/'source'
    (source/'Make').mkdir(parents=True)
    hashes = {}
    for name in ('Common.H', 'NonOrth.H', 'Darcy.H', 'Mixture.H', 'Gas.H'):
        shutil.copy2(production/name, source/name)
        hashes[name] = sha256(source/name)
    shutil.copy2(Path(__file__).with_suffix('.C'), source/'p011_mass_frame.C')
    shutil.copy2(production/'Make/options', source/'Make/options')
    (source/'Make/files').write_text('p011_mass_frame.C\n\nEXE = $(FOAM_USER_APPBIN)/p011MassFrame\n')
    (output/'tools').mkdir()
    for path in (Path(__file__), Path(__file__).with_name('p011_hydraulics.py')):
        shutil.copy2(path, output/'tools'/path.name)
    specifications = []
    for layout in ('channel', 'slab'):
        for frame in ('molar_average', 'mass_average'):
            specifications.append((f'uniform-{layout}-{frame}', layout, 'uniform', 0., 40, False, frame))
    specifications += [
        ('layered-slab-cathode', 'slab', 'layered', 0., 40, False, 'mass_average'),
        ('layered-slab-anode', 'slab', 'layered', 0., 40, True, 'mass_average'),
        ('loaded-channel', 'channel', 'smooth', .25, 40, False, 'mass_average'),
        ('outlet-backflow-channel', 'channel', 'smooth', -1.25, 40, False, 'mass_average'),
    ]
    for sign, loading in (('injection', .25), ('removal', -.25)):
        for nx in (40, 80):
            specifications.append((f'{sign}-slab-n{nx}', 'slab', 'smooth', loading, nx, False, 'mass_average'))
    if suite == 'backflow':
        specifications = [s for s in specifications if s[0] == 'outlet-backflow-channel']
    cases = []
    for name, layout, profile, loading, nx, anode, frame in specifications:
        case = output/name
        for directory in ('system', 'constant', '0'):
            (case/directory).mkdir(parents=True)
        cfg = TaperedConfig(reference_current_density=100., permeability_cl=1.76e-11,
                            gas_velocity_frame=frame, momentum_mass_transfer_model='comoving').to_dict()
        cfg.update(reactionArea=4e-5, mass_test_length=.02, mass_test_side=.001,
                   mass_test_layout=layout, mass_test_profile=profile,
                   mass_test_loading=loading, mass_test_nx=nx, mass_test_anode=int(anode))
        (case/'constant/modelProperties').write_text(header('modelProperties')+
            ''.join(f'{key} {value};\n' for key, value in cfg.items() if value is not None))
        (case/'system/blockMeshDict').write_text(mesh_dictionary(nx, 4, .02, .001))
        (case/'system/controlDict').write_text(header('controlDict')+'''
application p011MassFrame;
startFrom startTime; startTime 0; stopAt endTime; endTime 1500; deltaT 1;
writeControl timeStep; writeInterval 1500; writeFormat ascii;
writePrecision 16; timeFormat general; timePrecision 10; runTimeModifiable false;
''')
        (case/'system/fvSchemes').write_text(header('fvSchemes')+'''
ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; }
divSchemes { default none; } laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; } snGradSchemes { default corrected; }
''')
        (case/'system/fvSolution').write_text(header('fvSolution')+'solvers {}\n')
        cases.append(dict(name=name, config=cfg, cells=nx*16))
    manifest = dict(image=image, cpu_limit=1, suite=suite, production_header_sha256=hashes,
        harness_sha256=sha256(source/'p011_mass_frame.C'),
        harness_python_sha256=sha256(__file__), cases=cases,
        assumptions=[
            'Unmodified production Model::flow plus flux reconstruction; physical gas density is retained.',
            '20 mm x 1 mm x 1 mm straight duct, uniform feed, zero outlet pressure, sealed/no-slip side walls.',
            'Slab cases have channel ends and a porous central 60%; the independent CL permeability is set to the GDL value for a simple manufactured test.',
            'Frozen gas composition/T profiles and reaction/phase/sorption sources are manufactured data; species, charge, water and heat are not advanced.',
            'Uniform controls have exactly zero diffusion and source and compare legacy and barycentric flow using identical physical inputs.',
            'The layered test changes both composition and T at the middle plane. It checks piecewise Darcy resistance and cell velocity, including the density jump.',
            'Smooth loading/removal tests use analytically prescribed integrated mass flow with +/-25% total change. Darcy continuum integrals are checked at two axial resolutions.',
            'A loaded pure-channel case exercises production convection and co-moving source assembly; mass balance and momentum residual are tested, not an invented analytic channel profile.',
            'The backflow case prescribes 125% net removal, forcing outlet inflow. In-memory convective U is checked against the reservoir EOS; serialized zeroGradient U remains the viscous continuation.',
            'The pressure operator uses cell rho*rAU/rho*H. F/rho_face uses a separate mass-donor face EOS; their interpolations are not assumed identical on nonuniform-density grids.',
            'All thresholds are numerical verification tolerances, not paper or experimental uncertainties.'])
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (output/'README.txt').write_text(__doc__+'\n\n'+'\n'.join(manifest['assumptions'])+'\n')
    inventory(output)
    return manifest


def execute(output, manifest):
    eigen, eigen_meta = eigen_headers()
    manifest['eigen'] = eigen_meta
    manifest['image_id'] = subprocess.check_output(
        ['docker', 'image', 'inspect', '--format', '{{.Id}}', manifest['image']], text=True).strip()
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    base = ['docker', 'run', '--rm', '--pull', 'never', '--init', '--cpus', '1',
        '--user', f'{os.getuid()}:{os.getgid()}', '--env', 'HOME=/tmp', '--env', 'USER=foam',
        '--env', 'OMP_NUM_THREADS=1', '--env', 'OPENBLAS_NUM_THREADS=1', '--env', 'MKL_NUM_THREADS=1',
        '--env', 'FLOWFIELD_EIGEN_INCLUDE=/eigen',
        '--mount', f'type=bind,source={output},target=/work',
        '--mount', f'type=bind,source={eigen},target=/eigen,readonly',
        '--entrypoint', '/bin/bash', manifest['image_id'], '-c']
    preamble = 'source /usr/lib/openfoam/openfoam2312/etc/bashrc || exit $?; '
    commands = [('build', preamble+'export FOAM_USER_APPBIN=/work/bin; wmake /work/source')]
    commands += [(c['name'], preamble+f'blockMesh -case /work/{c["name"]} > /work/{c["name"]}/log.blockMesh 2>&1 && /work/bin/p011MassFrame -case /work/{c["name"]}') for c in manifest['cases']]
    for name, command in commands:
        container = 'flowfield-p011-mass-test-'+uuid.uuid4().hex
        start = time.monotonic()
        print(f'{name}: started (one CPU)', flush=True)
        try:
            with (output/f'log.{name}').open('x') as stream:
                result = subprocess.run([*base[:2], '--name', container, *base[2:], command],
                    stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
        except BaseException:
            subprocess.run(['docker', 'rm', '-f', container], capture_output=True, timeout=30)
            inventory(output)
            raise
        print(f'{name}: exit={result.returncode}; seconds={time.monotonic()-start:.1f}', flush=True)
        if result.returncode:
            inventory(output)
            raise RuntimeError(f'{name} failed; inspect {output/f"log.{name}"}')
    audit(output, manifest)


def read_csv(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def feed_state(cfg):
    t = cfg['temperature_K']-273.15
    water = cfg['humidity_percent']*.01*101325*10**(-2.1794+.02953*t-9.1837e-5*t*t+1.4454e-7*t*t*t)/cfg['outlet_pressure']
    anode = bool(cfg['mass_test_anode'])
    masses = np.array([.002 if anode else .032, .018, .028])
    fractions = np.array([(1 if anode else .21)*(1-water), water, 0 if anode else .79*(1-water)])
    feed = float(cfg['reference_current_density']*cfg['reactionArea']*cfg['anode_stoichiometry' if anode else 'cathode_stoichiometry']/((2 if anode else 4)*FARADAY*fractions[0]))
    ct = cfg['outlet_pressure']/(RGAS*cfg['temperature_K'])
    return masses, fractions, feed, ct


def analytic_density(x, cfg):
    _, fractions, _, _ = feed_state(cfg)
    z = np.clip((np.asarray(x)/cfg['mass_test_length']-.2)/.6, 0, 1)
    profile = cfg['mass_test_profile']
    variation = (z >= .5).astype(float) if profile == 'layered' else z if profile == 'smooth' else z*0
    water = fractions[1]+(.65-fractions[1])*variation
    temp = cfg['temperature_K']*(1+.1*variation)
    molar = (.002*(1-water)+.018*water if cfg['mass_test_anode'] else
             (.032*.21+.028*.79)*(1-water)+.018*water)
    return cfg['outlet_pressure']/(RGAS*temp)*molar


def analytic_mass_flow(x, cfg, feed_mass):
    z = np.clip((np.asarray(x)/cfg['mass_test_length']-.2)/.6, 0, 1)
    return feed_mass*(1+cfg['mass_test_loading']*z)


def audit_case(output, case):
    name, cfg = case['name'], case['config']
    result = json.loads((output/name/'mass-frame-result.json').read_text())
    c, f = read_csv(output/name/'mass-frame-cells.csv'), read_csv(output/name/'mass-frame-faces.csv')
    masses, feed_x, feed, feed_c = feed_state(cfg)
    feed_mass = feed*float(feed_x@masses)
    anode = bool(cfg['mass_test_anode'])
    o, n = f['owner'].astype(int), f['neighbour'].astype(int)
    boundary, inlet, outlet = n < 0, f['kind'] == 1, f['kind'] == 2
    reaction = np.where(np.isin(c['material'], [3, 5]), -np.abs(c['iVol_A_m3'])/((2 if anode else 4)*FARADAY), 0.)
    source = masses[0]*reaction-.018*(c['phase_mol_m3_s']+c['sorption_mol_m3_s'])
    divergence = np.zeros(len(c['cell']))
    np.add.at(divergence, o, f['mass_kg_s'])
    np.add.at(divergence, n[~boundary], -f['mass_kg_s'][~boundary])
    local_error = float(np.abs(divergence-source*c['volume_m3']).sum()/feed_mass)
    flow_out, flow_in = float(f['mass_kg_s'][outlet].sum()), -float(f['mass_kg_s'][inlet].sum())
    global_error = abs(flow_out-flow_in-float(source@c['volume_m3']))/feed_mass
    plane_errors = []
    axial = np.abs(f['nx']) > .999
    for coordinate in np.unique(np.round(f['x_m'][axial], 12)):
        select = axial & (np.abs(f['x_m']-coordinate) < 1e-11)
        actual = float((f['mass_kg_s'][select]*f['nx'][select]).sum())
        plane_errors.append(abs(actual-float(analytic_mass_flow(coordinate, cfg, feed_mass)))/feed_mass)
    total_species = np.column_stack([f['reactant_mol_s'], f['water_mol_s'], f['inert_mol_s']])
    weighted_error = float(np.max(np.abs(total_species@masses-f['mass_kg_s']))/feed_mass)
    molar_error = float(np.max(np.abs(total_species.sum(axis=1)-f['total_mol_s']))/feed)
    cell_x = np.column_stack([c['yr'], c['yw'], 1-c['yr']-c['yw']])
    if anode:
        cell_x[:, 0], cell_x[:, 2] = 1-c['yw'], 0
    donor = np.where((f['mass_kg_s'] >= 0) | boundary, o, np.maximum(n, 0))
    face_x = cell_x[donor].copy()
    imposed = inlet | (outlet & (f['mass_kg_s'] < 0))
    face_x[imposed] = feed_x
    cell_ct = cfg['outlet_pressure']/(RGAS*c['T_K'])
    face_ct = cell_ct[o].copy()
    face_ct[~boundary] = 2/(1/cell_ct[o[~boundary]]+1/cell_ct[n[~boundary]])
    face_ct[imposed] = feed_c
    volume_error = float(np.max(np.abs(f['volume_m3_s']*face_ct*(face_x@masses)-f['mass_kg_s']))/feed_mass)
    raw_j = np.column_stack([f['reactant_base_diffusion_mol_s'], f['water_base_diffusion_mol_s'],
                             -f['reactant_base_diffusion_mol_s']-f['water_base_diffusion_mol_s']])
    if anode:
        raw_j[:, 0], raw_j[:, 2] = -raw_j[:, 1], 0
    diff_mass = raw_j@masses
    correction = -diff_mass/(face_x@masses)
    expected_n = face_x*((f['mass_kg_s']-diff_mass)/(face_x@masses))[:, None]+raw_j
    decomposition_error = float(np.max(np.abs(expected_n-total_species))/feed)
    mass_frame_j = raw_j+face_x*correction[:, None]
    weighted_diffusion_error = float(np.max(np.abs(mass_frame_j@masses))/feed_mass)
    source_scale = max(feed_mass/(cfg['mass_test_side']**2*cfg['mass_test_length']), 1e-30)
    numbers = dict(result, independent_feed_mass_kg_s=feed_mass,
        local_mass_balance_relative=local_error, global_mass_balance_relative=global_error,
        max_plane_mass_flow_relative_error=max(plane_errors), inlet_mass_kg_s=flow_in, outlet_mass_kg_s=flow_out,
        max_species_weighted_mass_relative_error=weighted_error, max_species_molar_sum_relative_error=molar_error,
        max_volume_eos_relative_error=volume_error, max_decomposition_relative_error=decomposition_error,
        max_mass_frame_diffusion_weighted_relative_error=weighted_diffusion_error,
        opposite_mass_and_molar_face_count=int(np.sum(f['mass_kg_s']*f['total_mol_s'] < -1e-30)),
        density_ratio=float(c['rho_kg_m3'].max()/c['rho_kg_m3'].min()))
    checks = dict(converged=bool(result['converged']), momentum_converged=result['momentum_residual'] < 1e-8,
        continuity_converged=result['continuity_residual'] < 1e-9, independent_feed=abs(flow_in/feed_mass-1) < 1e-12,
        local_mass_conservation=local_error < 1e-7, global_mass_conservation=global_error < 1e-8,
        exact_plane_mass_flow=max(plane_errors) < 1e-7,
        independent_eos=float(np.max(np.abs(c['rho_kg_m3']/analytic_density(c['x_m'], cfg)-1))) < 1e-12,
        independent_source=float(np.max(np.abs(source-c['expected_mass_source_kg_m3_s']))/source_scale) < 1e-12,
        species_weighted_mass=weighted_error < 1e-11, species_molar_sum=molar_error < 1e-11,
        carrier_volume_eos=volume_error < 1e-11, mass_frame_decomposition=decomposition_error < 1e-10,
        weighted_zero_relative_diffusion=weighted_diffusion_error < 1e-11,
        wall_mass_sealed=float(np.abs(f['mass_kg_s'][f['kind'] == 3]).sum()/feed_mass) < 1e-12)
    if cfg['mass_test_loading'] < -1:
        incoming = outlet & (f['mass_kg_s'] < 0)
        boundary_u = np.column_stack([f['boundary_Ux_m_s'], f['boundary_Uy_m_s'], f['boundary_Uz_m_s']])
        normal = np.column_stack([f['nx'], f['ny'], f['nz']])
        exact_u = normal*(f['mass_kg_s']/(feed_c*float(feed_x@masses)*f['area_m2']))[:, None]
        reference_u = feed/(feed_c*cfg['mass_test_side']**2)
        backflow_u_error = float(np.max(np.abs(boundary_u[incoming]-exact_u[incoming]))/reference_u) if np.any(incoming) else float('inf')
        numbers['backflow_boundary_velocity_relative_error'] = backflow_u_error
        numbers['backflow_boundary_face_count'] = int(np.sum(incoming))
        numbers['backflow_owner_to_feed_density_ratio'] = float(np.mean(c['rho_kg_m3'][o[incoming]])/(feed_c*float(feed_x@masses))) if np.any(incoming) else None
        checks['outlet_backflow_exercised'] = bool(np.any(incoming)) and flow_out < 0
        checks['convective_backflow_velocity_uses_feed_eos'] = backflow_u_error < 1e-10
        checks['backflow_eos_differs_from_owner'] = bool(np.any(incoming)) and abs(numbers['backflow_owner_to_feed_density_ratio']-1) > .05
        checks['opposite_mass_molar_signs_exercised'] = numbers['opposite_mass_and_molar_face_count'] > 0
        # Negative control: retaining N but switching its donor from F to N
        # changes the weighted species sum on counterdiffusing faces.
        wrong_donor = np.where((f['total_mol_s'] >= 0) | boundary, o, np.maximum(n, 0))
        wrong_x = cell_x[wrong_donor].copy()
        wrong_x[inlet | (outlet & (f['total_mol_s'] < 0))] = feed_x
        wrong_n = wrong_x*f['total_mol_s'][:, None]+raw_j
        wrong_donor_error = float(np.max(np.abs(wrong_n@masses-f['mass_kg_s']))/feed_mass)
        numbers['negative_control_molar_donor_mass_relative_error'] = wrong_donor_error
        checks['wrong_molar_donor_detected'] = wrong_donor_error > 1e-8
    if cfg['mass_test_layout'] == 'slab':
        x_values = np.unique(np.round(c['x_m'], 12))
        planes = []
        for x in x_values:
            select = np.abs(c['x_m']-x) < 1e-11
            planes.append((x, float(np.mean(c['p_Pa'][select])), float(np.mean(c['Ux_m_s'][select]))))
        interior = np.array([p for p in planes if .35*cfg['mass_test_length'] < p[0] < .65*cfg['mass_test_length']])
        x, pressure, velocity = interior.T
        exact_velocity = analytic_mass_flow(x, cfg, feed_mass)/(cfg['mass_test_side']**2*analytic_density(x, cfg))
        velocity_error = float(np.max(np.abs(velocity/exact_velocity-1)))
        viscosity = cfg['hydrogen_viscosity' if anode else 'air_viscosity']
        permeability = cfg['permeability_cl']
        def pressure_integral(left, right):
            if cfg['mass_test_profile'] == 'layered':
                middle = .5*cfg['mass_test_length']
                cuts = [left]+([middle] if left < middle < right else [])+[right]
                return sum(feed_mass*(b-a)/(cfg['mass_test_side']**2*float(analytic_density((a+b)/2, cfg)))
                           for a, b in zip(cuts[:-1], cuts[1:]))*viscosity/permeability
            grid = np.linspace(left, right, 10001)
            values = analytic_mass_flow(grid, cfg, feed_mass)/(cfg['mass_test_side']**2*analytic_density(grid, cfg))*viscosity/permeability
            return float(np.sum((values[1:]+values[:-1])*.5*np.diff(grid)))
        exact_dp = pressure_integral(x[0], x[-1])
        pressure_error = float(abs((pressure[0]-pressure[-1])/exact_dp-1))
        numbers.update(interior_pressure_drop_Pa=float(pressure[0]-pressure[-1]), analytic_Darcy_pressure_drop_Pa=exact_dp,
                       Darcy_pressure_relative_error=pressure_error, Darcy_velocity_relative_error=velocity_error)
        tolerance = .01 if cfg['mass_test_profile'] == 'smooth' else 1e-5
        checks['Darcy_continuum_pressure'] = pressure_error < tolerance
        checks['Darcy_superficial_velocity'] = velocity_error < tolerance
    numbers.update(name=name, checks=checks, passed=all(checks.values()))
    return numbers, c


def audit(output, manifest):
    results, cell_fields = [], {}
    for case in manifest['cases']:
        result, cells = audit_case(output, case)
        results.append(result); cell_fields[case['name']] = cells
    comparisons = []
    for layout in ('channel', 'slab'):
        if f'uniform-{layout}-molar_average' not in cell_fields:
            continue
        legacy = cell_fields[f'uniform-{layout}-molar_average']
        mass = cell_fields[f'uniform-{layout}-mass_average']
        fields = {}
        for key in ('p_Pa', 'Ux_m_s', 'Uy_m_s', 'Uz_m_s'):
            scale = max(float(np.max(np.abs(legacy[key]))), float(np.max(np.abs(legacy['Ux_m_s']))) if key != 'p_Pa' else float(np.max(np.abs(legacy[key]))), 1e-30)
            fields[key] = float(np.max(np.abs(mass[key]-legacy[key]))/scale)
        comparisons.append(dict(layout=layout, relative_field_differences=fields,
                                passed=max(fields.values()) < 2e-6))
    refinements = []
    indexed = {r['name']: r for r in results}
    for sign in ('injection', 'removal'):
        if f'{sign}-slab-n40' not in indexed:
            continue
        coarse, fine = indexed[f'{sign}-slab-n40'], indexed[f'{sign}-slab-n80']
        errors = {key: [coarse[key], fine[key]] for key in ('Darcy_pressure_relative_error', 'Darcy_velocity_relative_error')}
        refinements.append(dict(loading=sign, coarse_and_fine_errors=errors,
                                passed=all(b < .75*a+1e-8 for a, b in errors.values())))
    source_checks = {name: sha256(output/'source'/name) == digest
                     for name, digest in manifest['production_header_sha256'].items()}
    summary = dict(passed=all(r['passed'] for r in results) and all(c['passed'] for c in comparisons+refinements) and all(source_checks.values()),
        cases=results, uniform_frame_equivalence=comparisons, continuum_refinement=refinements,
        production_headers_unmodified=all(source_checks.values()), production_source_integrity=source_checks,
        coupled_species_or_heat_validated=False, paper_validated=False,
        limitations=['Frozen scalar/source data isolate the flow operator. No claim is made that these manufactured profiles satisfy the species or heat PDEs.',
                     'The channel loading check tests conservative mass flow and the converged production momentum residual; it has no analytic channel velocity-profile reference.',
                     'Face species identities verify frame algebra and source units, not convergence of the segregated species solve.',
                     'This suite is orthogonal; existing nonorthogonal operator tests and the full tapered CFD audits provide separate skew-mesh coverage.'])
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    inventory(output)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary['passed']:
        raise RuntimeError('Production mass-frame manufactured verification failed')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--image', default='opencfd/openfoam-default:2312')
    parser.add_argument('--suite', choices=('all', 'backflow'), default='all')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--prepared', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args(); output = args.output.resolve()
    manifest = json.loads((output/'manifest.json').read_text()) if args.prepared or args.audit_only else prepare(output, args.image, args.suite)
    if args.audit_only:
        audit(output, manifest)
    elif args.execute:
        execute(output, manifest)
    else:
        print(f'Prepared {output}')
