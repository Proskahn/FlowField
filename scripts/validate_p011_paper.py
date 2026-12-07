#!/usr/bin/env python3
"""Summarize qualified P011 reference runs without fitting or replacing metrics.

Input directories are named default-{CFC,GA,IGA}-{coarse,medium,fine} and
contain the immutable P011 case directories produced by the evaluate CLI.
The requested matrix must be complete; partial reports are never marked ready.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

from flowfield.problems.level1_small_continuous.p011 import TaperedConfig
from flowfield.problems.level1_small_continuous.p011.config import MODEL_REVISION
from flowfield.problems.level1_small_continuous.p011.evaluation import CASE
from flowfield.problems.level1_small_continuous.p011.reference import reference_summary
from flowfield.evaluation import CaseEvaluator


METRICS = ('current_density_A_cm2', 'pressure_drop_Pa', 'objective')
REQUIRED_CASES = tuple((design, mesh) for design in ('CFC', 'IGA')
                      for mesh in ('coarse', 'medium', 'fine')) + (('GA', 'medium'),)
DEFAULT_SNAPSHOT = (Path(__file__).resolve().parents[1]/'benchmarks/P011/configs'
                    /MODEL_REVISION.rsplit('-',1)[-1]/'default.json')
REPO=Path(__file__).resolve().parents[1]
AUDIT_SOURCES=('src/flowfield/evaluation.py',
    'src/flowfield/problems/level4_high_dimensional_topology/p007/metrics.py',
    *(f'src/flowfield/problems/level1_small_continuous/p011/{name}.py'
      for name in ('config','case','geometry','kinetics','evaluation','metrics','reference')))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def match_numbers(saved, audited, label):
    """Reject nonfinite or changed numeric outputs, including audit checks."""
    if isinstance(audited, dict):
        if not isinstance(saved, dict) or set(saved) != set(audited):
            raise ValueError(f'{label}: mismatched numeric record keys')
        for key, value in audited.items():
            match_numbers(saved[key], value, f'{label}.{key}')
    elif (isinstance(saved, bool) or not isinstance(saved, (int, float))
          or not math.isfinite(saved) or not math.isfinite(audited)
          or not math.isclose(saved, audited, rel_tol=1e-10, abs_tol=1e-13)):
        raise ValueError(f'{label}: recorded value disagrees with independent extraction')


def qualified_case(path, design, mesh, reference, default):
    """Validate immutable inputs and re-audit saved output; never launch CFD."""
    result = json.loads(path.read_text())
    manifest = json.loads((path.parent/'case.json').read_text())
    if (result.get('status') != 'ok' or result.get('model_revision') != MODEL_REVISION
            or result.get('paper_validated') is not False):
        raise ValueError(f'{path}: wrong revision, failed simulation or unsupported paper-validation claim')
    if result.get('config') != dict(default, mesh=mesh):
        raise ValueError(f'{path}: does not use the frozen current defaults')
    for key in ('problem','model_revision','config','config_sha256','design_geometry','cells',
                'input_sha256','geometry_source_sha256'):
        if key not in manifest or result.get(key) != manifest[key]:
            raise ValueError(f'{path}: result/manifest mismatch for {key}')
    if result['design_geometry']['normalized_design'] != reference['geometry']['normalized_design']:
        raise ValueError(f'{path}: wrong {design} reference geometry')
    binary = path.parent/'bin/flowfieldP011Foam'
    if not binary.is_file() or sha(binary) != result.get('solver_binary_sha256'):
        raise ValueError(f'{path}: solver binary hash mismatch')
    # This enforces input/source fingerprints, mesh qualification, complete
    # convergence history and five qualifying iterations, final fields, and
    # independently reconstructed local balances/constitutive relations.
    audited = CaseEvaluator(CASE).extract_results(path.parent)
    metrics = audited['metrics']
    if (audited.get('paper_validated') is not False or metrics.get('paper_validated') is not False
            or result.get('metrics',{}).get('paper_validated') is not False):
        raise ValueError(f'{path}: numerical qualification is not paper validation')
    for key, value in metrics.items():
        if isinstance(value,(int,float)) and not isinstance(value,bool):
            match_numbers(result['metrics'].get(key),value,f'{path}: metrics.{key}')
    match_numbers(result['metrics'].get('checks'),metrics['checks'],f'{path}: checks')
    for key in ('objective','unpenalized_objective','objectives'):
        match_numbers(result.get(key),audited[key],f'{path}: {key}')
    if result.get('feasible') is not True or result.get('constraints') != audited['constraints']:
        raise ValueError(f'{path}: infeasible or inconsistent constraint record')
    return result, audited


def shared_solver_sources(case_directories):
    """Validate the complete declared source inventory before writing archives."""
    names = sorted(name for name in CASE.inputs if name.startswith('solver/'))
    digests = {name:sha(case_directories[0]/name) for name in names}
    for case in case_directories:
        manifest=json.loads((case/'case.json').read_text())
        declared={name:value for name,value in manifest['input_sha256'].items() if name.startswith('solver/')}
        if declared != digests:
            raise ValueError(f'{case}: mixed solver source inventory or hashes')
        for name,digest in digests.items():
            if sha(case/name) != digest:
                raise ValueError(f'Mixed solver sources: {case/name}')
    return digests


def published_ranking_screen(by_case, references):
    """Separate published directions from numerical ranking resolution.

    The paper does not give an exact CFC scalar objective. Its expected
    improvement is inferred conditionally from pressure/current ratios and
    common feed, active area, voltage and objective scaling; no absolute
    baseline objective is invented.
    """
    signs={'current_density_A_cm2':1,'pressure_drop_Pa':1,'objective':-1}
    common_keys=('inlet_flow_m3_s','active_area_m2','cell_voltage_V','objective_scale')
    per_mesh={}
    for mesh in ('coarse','medium','fine'):
        cfc,iga=by_case['CFC',mesh],by_case['IGA',mesh]
        common={key:all(isinstance(row.get(key),(int,float)) and not isinstance(row.get(key),bool)
                        and math.isfinite(row[key]) and row[key]>0 for row in (cfc,iga))
                    and math.isclose(cfc[key],iga[key],rel_tol=1e-8,abs_tol=0.) for key in common_keys}
        directions={key:(iga[key]-cfc[key])*sign>0 for key,sign in signs.items()}
        matches=dict(directions)
        if not all(common.values()):matches['objective']=None
        per_mesh[mesh]=dict(common_objective_inputs=common,
            objective_expectation_applicable=all(common.values()),
            matches_expected_direction=matches,
            all_expected_directions_match=all(value is True for value in matches.values()))
    cfc,iga=references['CFC'],references['IGA']
    ratio=(iga['pressure_drop_Pa']/iga['current_density_A_cm2'])/(cfc['pressure_drop_Pa']/cfc['current_density_A_cm2'])
    return dict(expected_directions={
        'current_density_A_cm2':'IGA > CFC (Figure 7f)',
        'pressure_drop_Pa':'IGA > CFC (Figure 7f)',
        'objective':'IGA < CFC, conditional on common flow, active area, voltage and scale'},
        objective_expectation=dict(
            basis='Under the listed common inputs, objective is proportional to pressure_drop/current_density. '
                  'Figure 7f therefore implies a lower IGA objective, consistent with the reported improvement.',
            exact_published_CFC_objective_available=False,
            conditional_IGA_to_CFC_ratio_from_figure7f=ratio,
            common_input_relative_tolerance=1e-8,
            uncertainty='This conditional direction is not an exact published CFC objective or validation of unreported inlet settings.'),
        per_mesh=per_mesh,
        fine_expected_ranking_match=per_mesh['fine']['all_expected_directions_match'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--figure', type=Path)
    args = parser.parse_args(argv)
    if args.archive.exists():
        parser.error('Archive must be a new directory')
    reference_data = reference_summary()
    references = reference_data['designs']
    observations = []
    independent_audits = {}
    default = json.loads(DEFAULT_SNAPSHOT.read_text())
    if default != TaperedConfig().to_dict():
        raise ValueError(f'Frozen {MODEL_REVISION} default snapshot differs from current defaults')
    # Validate the whole requested matrix before spending time on field audits.
    selected = []
    for design, mesh in REQUIRED_CASES:
        label = f'default-{design}-{mesh}'
        paths = list((args.root/label).glob('P011-*/result.json'))
        if len(paths) != 1:
            raise ValueError(f'{label}: expected exactly one result, found {len(paths)}')
        selected.append((design,mesh,label,paths[0]))
    for design,mesh,label,path in selected:
        result,audited=qualified_case(path,design,mesh,references[design],default)
        independent_audits[label]=audited
        metrics=audited['metrics']
        with (path.parent/'postProcessing/p011/history.csv').open() as stream:
            history = list(csv.DictReader(stream))
        observation = dict(design=design, mesh=mesh, label=label,
            case_directory=str(path.parent.resolve()), cells=result['cells'],
            config_sha256=result['config_sha256'], result_sha256=sha(path),
            solver_binary_sha256=result['solver_binary_sha256'],
            solver_source_sha256={key:value for key,value in result['input_sha256'].items() if key.startswith('solver/')},
            geometry_source_sha256=result['geometry_source_sha256'],
            current_density_A_cm2=metrics['current_density_A_cm2'],
            power_density_mW_cm2=metrics['power_density_mW_cm2'],
            inlet_flow_m3_s=metrics['inlet_flow_m3_s'],
            active_area_m2=result['design_geometry']['active_area_m2'],
            cell_voltage_V=result['config']['cell_voltage'],objective_scale=result['config']['objective_scale'],
            pressure_drop_Pa=metrics['pressure_drop_Pa'], objective=audited['objective'],
            checks=metrics['checks'], final_history={k: float(v) for k,v in history[-1].items()},
            relative_error_vs_paper={key: metrics[key]/references[design][key]-1
                for key in ('current_density_A_cm2', 'pressure_drop_Pa')},
            evidence_directory=str(args.archive/label))
        observations.append(observation)
    solver_hashes=shared_solver_sources([Path(row['case_directory']) for row in observations])
    by_case = {(row['design'], row['mesh']): row for row in observations}
    refinement = {}
    for design in ('CFC', 'IGA'):
        refinement[design] = {key: {
            'coarse_to_medium_relative_change': by_case[design, 'medium'][key]/by_case[design, 'coarse'][key]-1,
            'medium_to_fine_relative_change': by_case[design, 'fine'][key]/by_case[design, 'medium'][key]-1}
            for key in METRICS}
    rankings = {}
    for key in METRICS:
        gaps = {mesh: by_case['IGA', mesh][key]-by_case['CFC', mesh][key]
                for mesh in ('coarse', 'medium', 'fine')}
        shift = sum(abs(by_case[d, 'fine'][key]-by_case[d, 'medium'][key]) for d in ('CFC', 'IGA'))
        rankings[key] = dict(IGA_minus_CFC=gaps,
            same_sign_on_all_three_meshes=all(x>0 for x in gaps.values()) or all(x<0 for x in gaps.values()),
            sum_absolute_medium_to_fine_shifts=shift,
            fine_gap_exceeds_combined_refinement_shift=abs(gaps['fine'])>shift,
            interpretation='Empirical two-design resolution check, not a discretization error bound or global ranking proof.')
    # Declared engineering screens, not reported paper experimental uncertainties.
    paper_tolerance = .05
    mesh_tolerance = .02
    paper_pass = all(abs(e)<=paper_tolerance for row in observations
                     for e in row['relative_error_vs_paper'].values())
    mesh_pass = all(abs(v['medium_to_fine_relative_change'])<=mesh_tolerance
                    for d in refinement.values() for v in d.values())
    ranking_pass = all(row['same_sign_on_all_three_meshes'] and row['fine_gap_exceeds_combined_refinement_shift']
                       for row in rankings.values())
    published_rankings=published_ranking_screen(by_case,references)
    expected_ranking_pass=published_rankings['fine_expected_ranking_match']
    report = dict(problem='P011', date='2026-12-04', model_revision=MODEL_REVISION,
        defaults_changed=True, default_config=f'configs/{MODEL_REVISION.rsplit("-",1)[-1]}/default.json',
        default_config_file_sha256=sha(DEFAULT_SNAPSHOT),default_config_sha256=TaperedConfig().fingerprint,
        solver_source_sha256=solver_hashes,
        audit_source_sha256={name:sha(REPO/name) for name in AUDIT_SOURCES},
        validation_script_sha256=sha(Path(__file__)),
        calibration_performed=False, paper_validated=False,
        benchmark_restart_recommended=paper_pass and mesh_pass and ranking_pass and expected_ranking_pass,
        source='Table 3 and Figure 7(f) at 0.4 V; current density [A/cm2] = power density [mW/cm2] / (1000 * voltage [V]).',
        comparison_policy=dict(paper_relative_tolerance=paper_tolerance,
            medium_to_fine_relative_tolerance=mesh_tolerance,
            tolerance_status='Engineering comparison screens; no reported measurement uncertainties.',
            pressure_observable='Cathode inlet minus outlet area-mean static pressure; used with volumetric feed for pumping work.'),
        numerical_qualification_passed=True, paper_comparison_passed=paper_pass,
        qualification_method='Immutable input/source checks and independent extraction of saved fields; '
                             'full histories, five qualifying final iterations and local constitutive/balance checks.',
        refinement_screen_passed=mesh_pass, ranking_resolution_screen_passed=ranking_pass,
        expected_published_ranking_screen_passed=expected_ranking_pass,
        paper_reference=references, paper_reference_caveats=reference_data['caveats'],
        observations=observations, refinement=refinement, IGA_vs_CFC=rankings,
        published_IGA_vs_CFC=published_rankings,
        limitations=[
            'Conservation and nonlinear convergence do not establish paper agreement.',
            'Unreported constitutive/boundary inputs remain explicit reconstruction assumptions.',
            'Local hydration can desaturate the PEM; it does not enforce a permanently saturated reading of the paper membrane assumption.',
            'Saturated PEM conductivity and Tref=328 K runs are sensitivity cases, not this default.',
            'No current, viscosity, flow or output multiplier was calibrated to force paper agreement.',
            'Archived independent-audit records and logs preserve qualification; full mesh/fields remain in the original case directories.',
            'Optimization records from historical model revisions cannot be resumed or mixed with the current revision.'])
    args.archive.mkdir(parents=True)
    for row in observations:
        src = Path(row['case_directory']); dst = args.archive/row['label']; dst.mkdir()
        for name in ('case.json','design.json','result.json','log.checkMesh','log.wmake','log.flowfieldP011Foam'):
            shutil.copyfile(src/name, dst/name)
        shutil.copyfile(src/'postProcessing/p011/history.csv', dst/'history.csv')
        shutil.copyfile(src/'postProcessing/p011/status.json', dst/'status.json')
        (dst/'independent-audit.json').write_text(json.dumps(independent_audits[row['label']],indent=2,allow_nan=False)+'\n')
    # One physical source snapshot is sufficient only when every source agrees.
    source = Path(observations[0]['case_directory'])
    for name in solver_hashes:
        dst = args.archive/name; dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/name, dst)
    shutil.copyfile(DEFAULT_SNAPSHOT,args.archive/'default-config.json')
    shutil.copyfile(Path(__file__),args.archive/'validate_p011_paper.py')
    for name in AUDIT_SOURCES:
        dst=args.archive/'audit_source'/name;dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(REPO/name,dst)
    inventory = {str(p.relative_to(args.archive)): sha(p) for p in args.archive.rglob('*') if p.is_file()}
    (args.archive/'sha256.json').write_text(json.dumps(inventory, indent=2)+'\n')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if args.figure:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        fig, axes = plt.subplots(1,2,figsize=(10,4.8))
        fig.subplots_adjust(left=.08,right=.985,bottom=.13,top=.76,wspace=.27)
        names = ('CFC','GA','IGA'); x = np.arange(3)
        for ax, key, ylabel in zip(axes, METRICS[:2], ('Current density (A/cm²)', 'Cathode pressure drop (Pa)')):
            target = [references[d][key] for d in names]
            model = [by_case[d,'medium'][key] for d in names]
            bars = (ax.bar(x-.18,target,.36,label='Paper',color='#71717a'),
                    ax.bar(x+.18,model,.36,label=MODEL_REVISION.rsplit('-',1)[-1]+' / medium mesh',color='#16758b'))
            for group in bars:
                ax.bar_label(group,fmt='%.3f' if key==METRICS[0] else '%.2f',padding=3,fontsize=8)
            ax.set_xticks(x,names); ax.set_ylabel(ylabel); ax.set_ylim(0,1.12*max(target+model))
            ax.spines[['top','right']].set_visible(False)
            ax.set_axisbelow(True); ax.grid(axis='y',color='#eeeeee',linewidth=.6)
        fig.suptitle('P011 at 0.4 V: paper comparison',fontsize=13,y=.98)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.92),ncol=2,frameon=False)
        fig.text(.5,.015,'Target: Li et al. (2026), Fig. 7(f). Model uses declared reconstruction inputs.',ha='center',fontsize=8)
        args.figure.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(args.figure,dpi=180); fig.savefig(args.figure.with_suffix('.pdf'))
    print(json.dumps({k:report[k] for k in ('model_revision','paper_comparison_passed','refinement_screen_passed',
        'expected_published_ranking_screen_passed','benchmark_restart_recommended')},indent=2))


if __name__ == '__main__':
    main()
