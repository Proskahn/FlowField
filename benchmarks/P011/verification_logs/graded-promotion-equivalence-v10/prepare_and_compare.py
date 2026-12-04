#!/usr/bin/env python3
"""Prepare an unapplied v10 mesh candidate and compare frozen probe inputs.

No production source, original case, or CFD solve is modified or executed.
The immutable v9 source archive plus the graded-probe overlay reconstruct the
tested source tree. Candidate cases and source are generated in a new /tmp tree.
"""
import argparse
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parents[4]
ARCHIVE = Path(__file__).resolve().parent
PROBE = REPO/'benchmarks/P011/verification_logs/graded-mesh-probe-v9'
BASE = REPO/'benchmarks/P011/verification_logs/wet-reconstruction-v9/python-source'
REL = Path('flowfield/problems/level1_small_continuous/p011')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Candidate source anchor must occur once: {old!r}')
    return text.replace(old, new, 1)


def candidate_geometry(text):
    text = replace_once(text, "MESH_POLICY = 'body-fitted-fixed-topology-v3-graded-probe'",
                        "MESH_POLICY = 'body-fitted-fixed-topology-v3'")
    start = text.index('def _fractions(')
    end = text.index('\n\ndef _mapped_y', start)
    text = text[:start]+'''def _fractions(count, *, reverse=False, expansion=1., symmetric=False):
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
'''+text[end:]
    start = text.index('        intervals = [')
    end = text.index('        z_planes.append(z)', start)
    text = text[:start]+'''        # a, b, count, reverse, expansion, symmetric. The anode CL is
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
'''+text[end:]
    return text


def generate(work):
    from flowfield.problems.level1_small_continuous.p011 import config, geometry
    from flowfield.problems.level1_small_continuous.p011.case import generate_case
    if Path(geometry.__file__).resolve() != work/'src'/REL/'geometry.py':
        raise ValueError('The candidate source tree was not imported')
    if config.MODEL_REVISION != 'tapered-pemfc-two-phase-v10':
        raise ValueError('Unexpected candidate model revision')
    # Independent algebraic probes protect the new positive API, including
    # count=1 and even counts, rather than only testing the production 3/5/7.
    for n in range(1, 10):
        for ratio in (1., 2.25, 3.375, 8.):
            for symmetric in (False, True):
                f = geometry._fractions(n, expansion=ratio, symmetric=symmetric)
                widths = [b-a for a, b in zip(f, f[1:])]
                assert f[0] == 0. and f[-1] == 1. and min(widths) > 0
                if symmetric:
                    assert max(abs(a-b) for a,b in zip(widths,reversed(widths))) < 5e-16
                elif n > 1:
                    assert math.isclose(widths[-1]/widths[0], ratio, rel_tol=1e-14)
    for ratio in (-8., 0., math.nan, math.inf):
        try:
            geometry._fractions(3, expansion=ratio)
        except ValueError:
            pass
        else:
            raise AssertionError('The removed negative sentinel remains accepted')
    observations = []
    for design in ('CFC', 'IGA'):
        for level in ('coarse', 'medium', 'fine'):
            label = f'{design}-{level}'
            expected = json.loads((PROBE/label/'case.json').read_text())
            c = config.TaperedConfig(**expected['config'])
            case = work/'cases'/label
            case.parent.mkdir(exist_ok=True)
            generate_case(case, expected['design_geometry'], c)
            candidate = json.loads((case/'case.json').read_text())
            if candidate['input_sha256'] != expected['input_sha256']:
                mismatch = [name for name in sorted(set(candidate['input_sha256'])|set(expected['input_sha256']))
                            if candidate['input_sha256'].get(name) != expected['input_sha256'].get(name)]
                raise ValueError(f'{label}: physical input mismatch: {mismatch}')
            original = Path('/private/tmp/p011-graded-mesh-quality')/label
            original_exists = original.exists()
            if original_exists:
                for name, digest in expected['input_sha256'].items():
                    if sha(original/name) != digest or (case/name).read_bytes() != (original/name).read_bytes():
                        raise ValueError(f'{label}: original probe bytes changed: {name}')
            assert candidate['config'] == expected['config']
            assert candidate['design_geometry'] == expected['design_geometry']
            assert candidate['cells'] == expected['cells']
            # Only revision/source/policy metadata may differ in the manifest.
            allowed = {'model_revision', 'config_sha256', 'geometry_source_sha256', 'geometry_diagnostics'}
            changed = {key for key in candidate if candidate[key] != expected[key]}
            assert changed <= allowed, changed
            old_diag = dict(expected['geometry_diagnostics']); new_diag = dict(candidate['geometry_diagnostics'])
            old_diag.pop('mesh_policy'); new_diag.pop('mesh_policy')
            assert old_diag == new_diag
            observations.append(dict(label=label, cells=candidate['cells'], case_directory=str(case),
                physical_input_files=len(candidate['input_sha256']), input_sha256=candidate['input_sha256'],
                all_physical_hashes_equal=True, direct_original_byte_comparison=original_exists,
                manifest_changes=sorted(changed),
                mesh_quality_sha256=sha(case/'system/meshQualityDict'),
                model_revision=candidate['model_revision'], mesh_policy=geometry.MESH_POLICY))
            print(f'{label}: {len(candidate["input_sha256"])} identical physical input files; cells={candidate["cells"]}', flush=True)
    (work/'comparison.json').write_text(json.dumps(observations, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generate', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.generate is not None:
        generate(args.generate.resolve()); return
    if (ARCHIVE/'report.json').exists():
        raise ValueError('Historical equivalence evidence is immutable')
    core = [REPO/'src'/REL/name for name in ('geometry.py', 'config.py', 'case.py')]
    production_before = {str(p.relative_to(REPO)): sha(p) for p in core}
    work = Path(tempfile.mkdtemp(prefix='p011-graded-promotion-proof-', dir='/private/tmp'))
    shutil.copytree(BASE, work/'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('geometry.py', 'config.py', 'case.py'):
        shutil.copyfile(PROBE/'source'/name, work/'src'/REL/name)
    expected_source = json.loads((PROBE/'summary.json').read_text())['source_sha256']
    for name, digest in expected_source.items():
        if sha(work/'src'/name) != digest:
            raise ValueError(f'Tested probe source cannot be reconstructed: {name}')
    geo = work/'src'/REL/'geometry.py'; conf = work/'src'/REL/'config.py'
    geo.write_text(candidate_geometry(geo.read_text()))
    conf.write_text(replace_once(conf.read_text(), "MODEL_REVISION = 'tapered-pemfc-two-phase-v9-graded-probe'",
                                "MODEL_REVISION = 'tapered-pemfc-two-phase-v10'"))
    for name in ('geometry.py', 'config.py'):
        candidate = work/'src'/REL/name
        shutil.copyfile(candidate, ARCHIVE/(name+'.candidate'))
        old = (REPO/'src'/REL/name).read_text().splitlines(keepends=True)
        new = candidate.read_text().splitlines(keepends=True)
        (ARCHIVE/(name+'.proposed.patch')).write_text(''.join(difflib.unified_diff(old, new,
            fromfile=str(Path('a/src')/REL/name), tofile=str(Path('b/src')/REL/name))))
    environment = dict(os.environ, PYTHONPATH=str(work/'src'), PYTHONDONTWRITEBYTECODE='1',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    subprocess.run([sys.executable, str(Path(__file__).resolve()), '--generate', str(work)],
                   check=True, env=environment, cwd=REPO)
    production_after = {str(p.relative_to(REPO)): sha(p) for p in core}
    if production_before != production_after:
        raise ValueError('Production source changed during this proof; recheck before applying')
    report = dict(candidate_only=True, production_edited=False, cfd_launched=False,
        work_directory=str(work), source_base=str(BASE.relative_to(REPO)), source_overlay=str(PROBE.relative_to(REPO)),
        probe_source_sha256=expected_source, production_sha256=production_before,
        candidate_geometry_sha256=sha(geo), candidate_config_sha256=sha(conf),
        changes='Explicit symmetric grading replaces the negative sentinel; physical graded mesh is unchanged. '
                'ACL ratio 8, symmetric PEM ratio 8, PEM counts 3/5/7. Model v10, mesh policy v3.',
        physical_parameters_changed=False, quality_thresholds_changed=False,
        observations=json.loads((work/'comparison.json').read_text()))
    (ARCHIVE/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(archive=str(ARCHIVE), work_directory=str(work), all_six_cases_identical=True), indent=2))


if __name__ == '__main__':
    main()
