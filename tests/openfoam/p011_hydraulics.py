#!/usr/bin/env python3
"""One-CPU Docker verification of the unchanged P011 carrier-flow block.

Run from the checkout using its Python environment. Only the requested output
directory is populated. Preparation is default; --execute builds/runs Docker.
Uniform-inlet suites snapshot production headers without altering them. The
separate developed-inlet control archives an explicit inlet-data-only patch;
its interior operators and the checkout's production files are unchanged.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from flowfield.problems.level1_small_continuous.p011.config import TaperedConfig
from flowfield.problems.level1_small_continuous.p011.runtime import eigen_headers


def header(name: str, kind: str = 'dictionary') -> str:
    return f'FoamFile\n{{ version 2.0; format ascii; class {kind}; object {name}; }}\n'


def mesh_dictionary(nx: int, n: int, length: float, side: float) -> str:
    vertices = [(0, 0, 0), (length, 0, 0), (length, side, 0), (0, side, 0),
                (0, 0, side), (length, 0, side), (length, side, side), (0, side, side)]
    points = '\n'.join('(%s %s %s)' % v for v in vertices)
    return header('blockMeshDict') + f'''scale 1;
vertices ({points});
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {n} {n}) simpleGrading (1 1 1));
edges ();
boundary (
cathodeInlet {{ type patch; faces ((0 4 7 3)); }}
cathodeOutlet {{ type patch; faces ((1 2 6 5)); }}
walls {{ type wall; faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)); }}
);
mergePatchPairs ();
'''


def prepare(output: Path, image: str, iterations: int, suite: str) -> dict:
    root = Path(__file__).resolve().parents[2]
    production = root/'src/flowfield/problems/level1_small_continuous/p011/solver'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite verification evidence: {output}')
    source = output/'source'
    (source/'Make').mkdir(parents=True)
    hashes = {}
    for name in ('Common.H', 'NonOrth.H', 'Darcy.H', 'Gas.H'):
        shutil.copy2(production/name, source/name)
        hashes[name] = hashlib.sha256((source/name).read_bytes()).hexdigest()
    shutil.copy2(Path(__file__).with_suffix('.C'), source/'p011_hydraulics.C')
    (source/'Make/files').write_text('p011_hydraulics.C\n\nEXE = $(FOAM_USER_APPBIN)/p011Hydraulics\n')
    shutil.copy2(production/'Make/options', source/'Make/options')
    if suite == 'developed-inlet':
        original = (source/'Gas.H').read_text()
        assert original.count('feed(f.o)') == 4, 'Production inlet code changed: review the control patch'
        changed = original.replace('feed(f.o)', '(feed(f.o)*hydraulicInletWeight(f,mesh))')
        (source/'Gas.H').write_text(changed)
        (output/'test-only-inlet-control.patch').write_text(''.join(difflib.unified_diff(
            original.splitlines(keepends=True), changed.splitlines(keepends=True),
            fromfile='production/Gas.H', tofile='test-only/Gas.H')))
        options = (source/'Make/options').read_text()
        (source/'Make/options').write_text(options.replace('EXE_INC = ',
            'EXE_INC = -DP011_HYDRAULICS_DEVELOPED_INLET '))
    cases = []
    cubic = [('n04-inertial', 80, 4, 1), ('n08-inertial', 160, 8, 1),
             ('n12-inertial', 240, 12, 1), ('n12-stokes', 240, 12, 0)]
    # First three match the production channel nx/nw/nh exactly. The last
    # extends that refinement family to check the interior asymptotic error.
    production_cases = [('production-coarse', 20, 8, 1), ('production-medium', 32, 12, 1),
                        ('production-fine', 48, 16, 1), ('production-refined', 72, 24, 1)]
    axial_corners = [('n08-axial40', 40, 8, 1), ('n08-axial80', 80, 8, 1),
                     ('n04-stokes', 80, 4, 0), ('n08-stokes', 160, 8, 0)]
    developed = [('developed-coarse', 20, 8, 1), ('developed-axial', 160, 8, 1),
                 ('developed-fine', 48, 16, 1)]
    specifications = (cubic if suite == 'cubic' else production_cases
                      if suite == 'production-aspect' else axial_corners
                      if suite == 'axial-corners' else developed
                      if suite == 'developed-inlet' else [('production-fine-boundary', 48, 16, 1)]
                      if suite == 'fine-boundary' else [('production-fine-boundary-consistent', 48, 16, 1)]
                      if suite == 'boundary-consistency' else cubic + production_cases + axial_corners)
    for name, nx, n, inertia in specifications:
        case = output/name
        (case/'system').mkdir(parents=True)
        (case/'constant').mkdir()
        (case/'0').mkdir()
        config = asdict(TaperedConfig())
        config.update(reactionArea=4e-5, hydraulic_inertia_scale=inertia,
                      hydraulic_length=.02, hydraulic_side=.001, hydraulic_nx=nx)
        (case/'constant/modelProperties').write_text(header('modelProperties') +
            ''.join(f'{key} {value};\n' for key, value in config.items()))
        (case/'system/blockMeshDict').write_text(mesh_dictionary(nx, n, .02, .001))
        (case/'system/controlDict').write_text(header('controlDict') + f'''
application p011Hydraulics;
startFrom startTime; startTime 0; stopAt endTime; endTime {iterations}; deltaT 1;
writeControl timeStep; writeInterval {iterations}; writeFormat ascii;
writePrecision 16; timeFormat general; timePrecision 10; runTimeModifiable false;
''')
        (case/'system/fvSchemes').write_text(header('fvSchemes') + '''
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
''')
        (case/'system/fvSolution').write_text(header('fvSolution')+'solvers {}\n')
        cases.append(dict(name=name, nx=nx, transverse_cells=n, inertia_scale=inertia,
                          cells=nx*n*n, config=config))
    manifest = dict(image=image, suite=suite, cpu_limit=1, production_header_sha256=hashes,
        saved_boundary_field_policy='Production U patch types: fixedValue at inlet/walls, zeroGradient at outlet; p calculated.',
        executed_header_sha256={name: hashlib.sha256((source/name).read_bytes()).hexdigest()
                                for name in hashes},
        inlet_profile=('test-only normalized fully developed square-duct Fourier profile'
                       if suite == 'developed-inlet' else 'unchanged production uniform profile'),
        harness_sha256=hashlib.sha256((source/'p011_hydraulics.C').read_bytes()).hexdigest(),
        assumptions=['Single 20 mm long square duct; side 1 mm; all walls no-slip.',
          ('Test-only normalized fully developed inlet; same prescribed total feed and zero outlet pressure.'
           if suite == 'developed-inlet' else 'Uniform inlet velocity and zero outlet pressure, exactly as Model::flow().'),
          'No porous region; no reaction, phase, sorption, species, or heat solves.',
          'Constant T343.14 K, viscosity2e-5 Pa s; saturated air composition.',
          'Inertial cases retain production convective momentum; Stokes case sets density to zero only in that term.',
          'Interior gradient and profile use x in [0.3L,0.7L], independently of port pressure.',
          'Analytic comparison is the infinite fully developed square-duct Fourier-series solution; end pressures need not equal it.'],
        analytic_source='https://doi.org/10.1103/PhysRevE.71.057301', cases=cases)
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


def execute(output: Path, manifest: dict) -> None:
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
    for case in manifest['cases']:
        name = case['name']
        commands.append((name, preamble + f'blockMesh -case /work/{name} > /work/{name}/log.blockMesh 2>&1 && /work/bin/p011Hydraulics -case /work/{name}'))
    for name, command in commands:
        start = time.monotonic()
        container = 'flowfield-p011-hydraulics-'+uuid.uuid4().hex
        with (output/f'log.{name}').open('x') as log:
            print(f'{name}: started (one CPU)', flush=True)
            try:
                # Insert --name before the image/entrypoint arguments. A timeout
                # or interruption must not leave the verification consuming CPU.
                status = subprocess.run([*base[:2], '--name', container, *base[2:], command],
                                        stdout=log, stderr=subprocess.STDOUT, timeout=7200)
            except BaseException:
                subprocess.run(['docker', 'rm', '-f', container], capture_output=True, timeout=30)
                raise
        print(f'{name}: exit={status.returncode}; seconds={time.monotonic()-start:.1f}', flush=True)
        if status.returncode:
            raise RuntimeError(f'{name} failed: inspect {output/f"log.{name}"}')
    summary = [dict(name=c['name'], **json.loads((output/c['name']/'hydraulics-result.json').read_text()))
               for c in manifest['cases']]
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--image', default='opencfd/openfoam-default:2312')
    parser.add_argument('--iterations', type=int, default=1200)
    parser.add_argument('--suite', choices=('all', 'cubic', 'production-aspect', 'axial-corners', 'developed-inlet', 'fine-boundary', 'boundary-consistency'), default='all')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--prepared', action='store_true', help='Execute an already prepared directory')
    args = parser.parse_args()
    output = args.output.resolve()
    manifest = (json.loads((output/'manifest.json').read_text()) if args.prepared
                else prepare(output, args.image, args.iterations, args.suite))
    if args.execute:
        execute(output, manifest)
    else:
        print(f'Prepared {output}')


if __name__ == '__main__':
    main()
