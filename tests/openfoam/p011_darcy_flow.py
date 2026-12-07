#!/usr/bin/env python3
"""One-CPU actual-production Darcy slab verification; no SSH or source patches."""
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


def prepare(output, image):
    root = Path(__file__).resolve().parents[2]
    production = root/'src/flowfield/problems/level1_small_continuous/p011/solver'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite evidence: {output}')
    source = output/'source'
    (source/'Make').mkdir(parents=True)
    hashes = {}
    for name in ('Common.H', 'NonOrth.H', 'Darcy.H', 'Gas.H'):
        shutil.copy2(production/name, source/name)
        hashes[name] = hashlib.sha256((source/name).read_bytes()).hexdigest()
    shutil.copy2(Path(__file__).with_suffix('.C'), source/'p011_darcy_flow.C')
    shutil.copy2(production/'Make/options', source/'Make/options')
    (source/'Make/files').write_text('p011_darcy_flow.C\n\nEXE = $(FOAM_USER_APPBIN)/p011DarcyFlow\n')
    cases = []
    specifications = [('porosity02', .2, 0., 'darcy_superficial'),
                      ('porosity04', .4, 0., 'darcy_superficial'),
                      ('porosity07', .7, 0., 'darcy_superficial'),
                      ('porosity04-wet', .4, .3, 'darcy_superficial'),
                      ('legacy-porosity04', .4, 0., 'legacy_porosity_squared')]
    for name, porosity, saturation, mode in specifications:
        case = output/name
        for directory in ('system', 'constant', '0'):
            (case/directory).mkdir(parents=True)
        config = TaperedConfig(gdl_porosity=porosity, reference_current_density=100.,
                              porous_mobility_model=mode).to_dict()
        config.update(reactionArea=4e-5, darcy_length=.02, darcy_side=.001,
                      darcy_nx=40, darcy_saturation=saturation)
        (case/'constant/modelProperties').write_text(header('modelProperties')+
            ''.join(f'{key} {value};\n' for key, value in config.items() if value is not None))
        (case/'system/blockMeshDict').write_text(mesh_dictionary(40, 4, .02, .001))
        (case/'system/controlDict').write_text(header('controlDict')+'''
application p011DarcyFlow;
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
        cases.append(dict(name=name, config=config, cells=640))
    manifest = dict(image=image, cpu_limit=1, production_header_sha256=hashes,
        harness_sha256=hashlib.sha256((source/'p011_darcy_flow.C').read_bytes()).hexdigest(),
        harness_python_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        assumptions=['20mm x 1mm x 1mm duct; central60% homogeneous porous slab; channel ends avoid zero-size momentum block.',
          'Unmodified production Model::flow; constant temperature/composition/saturation; zero convection density only.',
          'Prescribed flow, zero outlet pressure; all side boundaries sealed/no-slip as appropriate to each production material.',
          'Uniform permeability1.76e-11m2 and viscosity2e-5Pa.s. Compare porous-interior pressure gradient to mu*Q/(A*K*(1-s)^3).',
          'Porosity variations hold permeability and face flow fixed. Legacy case is an intentional negative control, not a physical validation.'],
        cases=cases)
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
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
    commands += [(c['name'], preamble+f'blockMesh -case /work/{c["name"]} > /work/{c["name"]}/log.blockMesh 2>&1 && /work/bin/p011DarcyFlow -case /work/{c["name"]}') for c in manifest['cases']]
    for name, command in commands:
        container = 'flowfield-p011-darcy-'+uuid.uuid4().hex
        start = time.monotonic()
        print(f'{name}: started (one CPU)', flush=True)
        try:
            with (output/f'log.{name}').open('x') as stream:
                result = subprocess.run([*base[:2], '--name', container, *base[2:], command],
                    stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
        except BaseException:
            subprocess.run(['docker', 'rm', '-f', container], capture_output=True, timeout=30)
            raise
        print(f'{name}: exit={result.returncode}; seconds={time.monotonic()-start:.1f}', flush=True)
        if result.returncode:
            raise RuntimeError(f'{name} failed; inspect {output/f"log.{name}"}')
    audit(output, manifest)


def audit(output, manifest):
    results = []
    for case in manifest['cases']:
        name, cfg = case['name'], case['config']
        result = json.loads((output/name/'darcy-result.json').read_text())
        with (output/name/'darcy-planes.csv').open() as stream:
            planes = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        interior = [p for p in planes if .35*cfg['darcy_length'] < p['x_m'] < .65*cfg['darcy_length']]
        x = np.array([p['x_m'] for p in interior]); pressure = np.array([p['mean_p_Pa'] for p in interior])
        gradient = -float(np.dot(x-x.mean(), pressure-pressure.mean())/np.dot(x-x.mean(), x-x.mean()))
        physical = cfg['air_viscosity']*result['inlet_flow_m3_s']/(
            cfg['darcy_side']**2*cfg['permeability_gdl']*(1-cfg['darcy_saturation'])**3)
        ratio = cfg['gdl_porosity']**2 if cfg['porous_mobility_model']=='legacy_porosity_squared' else 1.
        checks = dict(converged=result['converged'], gradient_matches_physical_or_explicit_legacy=abs(gradient/(physical*ratio)-1)<1e-6,
            independent_plane_gradient_matches=abs(gradient/result['interior_gradient_Pa_m']-1)<1e-10,
            flow_conserved=abs(result['outlet_flow_m3_s']/result['inlet_flow_m3_s']-1)<1e-8,
            local_balance=result['gas_cell_balance']<1e-8,
            momentum_converged=result['momentum_residual']<1e-8,
            superficial_velocity=result['interior_mean_velocity_relative_error']<1e-6)
        results.append(dict(name=name, **result, independent_gradient_Pa_m=gradient,
            physical_gradient_Pa_m=physical, checks=checks, passed=all(checks.values()),
            physical_darcy_law_passes=abs(gradient/physical-1)<1e-6))
    summary = dict(passed=all(r['passed'] for r in results), cases=results,
        conclusion='Corrected production porous throughflow must be independent of porosity at fixed absolute permeability; legacy fails the physical law by design.',
        paper_validated=False)
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)
    if not summary['passed']:
        raise RuntimeError('Darcy production verification failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--image', default='opencfd/openfoam-default:2312')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--prepared', action='store_true')
    args = parser.parse_args(); output = args.output.resolve()
    manifest = json.loads((output/'manifest.json').read_text()) if args.prepared else prepare(output, args.image)
    if args.execute:
        execute(output, manifest)
    else:
        print(f'Prepared {output}')
