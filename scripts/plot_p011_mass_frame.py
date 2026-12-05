#!/usr/bin/env python3
"""Plot qualified P011 reconstruction observations without filling missing data.

Consumes validate_p011_reconstruction.py report JSON; writes new PNG/PDF files
and a provenance sidecar. No CFD, parameter fitting or numerical interpolation
is performed. Missing/refused observations remain visibly absent. This plotting
step trusts the report's per-case numerical qualification; it does not re-audit
the underlying CFD fields or infer agreement with the paper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import textwrap

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'flowfield-p011-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

DESIGNS = ('CFC', 'GA', 'IGA')
MESHES = ('coarse', 'medium', 'fine')
CORE = ('current_density_A_cm2', 'pressure_drop_Pa', 'objective')
RH_METRICS = {'CCL_RH_max': 'CCL', 'ACH_RH_max': 'ACH'}
COLORS = {'CFC': '#176B91', 'GA': '#378553', 'IGA': '#C25435'}
MARKERS = {'CFC': 'o', 'GA': '^', 'IGA': 's'}
COMMON_INPUTS = ('inlet_flow_m3_s', 'active_area_m2', 'cell_voltage_V', 'objective_scale')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_number(value, *, positive=False):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and (not positive or value > 0))


def key_for(row):
    if not isinstance(row, dict):
        raise ValueError('Observation/declaration must be an object')
    values = tuple(row.get(name) for name in ('variant', 'design', 'mesh'))
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError('Each case requires nonempty variant/design/mesh strings')
    return values


def parse_report(report):
    if not isinstance(report, dict) or not isinstance(report.get('observations'), list):
        raise ValueError('Report must contain an observations list')
    study = report.get('study', {})
    if not isinstance(study, dict):
        raise ValueError('study must be an object')
    qualified, refused, seen, references = {}, {}, set(), {}
    reference_origins = {}
    for row in report['observations']:
        key = key_for(row)
        if key in seen:
            raise ValueError(f'Duplicate variant/design/mesh observation: {key}')
        seen.add(key)
        if key[1] not in DESIGNS or key[2] not in MESHES:
            raise ValueError(f'Unsupported reference design or mesh: {key}')
        comparison = row.get('published_comparison', {})
        if not isinstance(comparison, dict):
            raise ValueError(f'{key}: published_comparison must be an object')
        for metric in CORE[:2]:
            record = comparison.get(metric)
            if record is None:
                continue
            reference = record.get('published') if isinstance(record, dict) else None
            if not finite_number(reference, positive=True):
                raise ValueError(f'{key}: invalid published {metric}')
            previous = references.setdefault(key[1], {}).get(metric)
            if previous is not None and not math.isclose(previous, reference, rel_tol=1e-12, abs_tol=0.):
                raise ValueError(f'{key}: conflicting published {metric}')
            references[key[1]][metric] = reference
            reference_origins.setdefault(key[1], {}).setdefault(metric, []).append(row.get('label', list(key)))
        reasons = []
        if row.get('numerical_audit_passed') is not True:
            reasons.append('numerical_audit_passed is not true')
        reasons.extend(f'missing/nonfinite/non-numeric {metric}' for metric in CORE
                       if not finite_number(row.get(metric)))
        if reasons:
            refused[key] = reasons
        else:
            qualified[key] = row
    declarations = study.get('cases', [])
    if not isinstance(declarations, list):
        raise ValueError('study.cases must be a list when supplied')
    declared = set()
    for row in declarations:
        key = key_for(row)
        if key in declared:
            raise ValueError(f'Duplicate declared case: {key}')
        declared.add(key)
    return dict(report=report, study=study, qualified=qualified, refused=refused,
                references=references, reference_origins=reference_origins, declared=declared)


def load_report(path):
    payload = Path(path).read_bytes()
    parsed = parse_report(json.loads(payload))
    parsed['loaded_report_sha256'] = hashlib.sha256(payload).hexdigest()
    return parsed


def observation(parsed, key, metric):
    """An exact plotted value or an explicit absence reason; never a fallback."""
    if key in parsed['refused']:
        return dict(case=list(key), metric=metric, state='refused', value=None,
                    reason='; '.join(parsed['refused'][key]))
    row = parsed['qualified'].get(key)
    if row is None:
        return dict(case=list(key), metric=metric, state='missing', value=None,
                    reason='No qualified observation in report')
    if metric in RH_METRICS:
        value = row.get('regional_water_diagnostics', {})
        for part in ('regions', RH_METRICS[metric], 'relative_humidity', 'max'):
            value = value.get(part) if isinstance(value, dict) else None
        path = f'regional_water_diagnostics.regions.{RH_METRICS[metric]}.relative_humidity.max'
    else:
        value, path = row.get(metric), metric
    if not finite_number(value):
        return dict(case=list(key), metric=metric, state='missing', value=None,
                    reason=f'Missing/nonfinite/non-numeric {path}')
    return dict(case=list(key), metric=metric, state='plotted', value=value,
                report_label=row.get('label'), report_field=path)


def conditional_scalar_directions(parsed, primary_variant):
    """Ordering only, never a purported published scalar objective value."""
    records = []
    for mesh in MESHES:
        available = {design: parsed['qualified'][(primary_variant, design, mesh)]
                     for design in DESIGNS if (primary_variant, design, mesh) in parsed['qualified']}
        usable = {design: row for design, row in available.items()
                  if all(metric in parsed['references'].get(design, {}) for metric in CORE[:2])}
        checks = {}
        for field in COMMON_INPUTS:
            values = [row.get(field) for row in usable.values()]
            checks[field] = bool(len(values) >= 2 and all(finite_number(x, positive=True) for x in values)
                and all(math.isclose(x, values[0], rel_tol=1e-10, abs_tol=1e-14) for x in values))
        checks['reference_voltage_0_4V'] = bool(len(usable) >= 2 and all(
            finite_number(row.get('cell_voltage_V')) and math.isclose(row['cell_voltage_V'], .4, rel_tol=0., abs_tol=1e-12)
            for row in usable.values()))
        applicable = all(checks.values())
        ratios = ({design: parsed['references'][design]['pressure_drop_Pa']/parsed['references'][design]['current_density_A_cm2']
                   for design in usable} if applicable else {})
        groups = []
        for design in sorted(ratios, key=lambda d: (ratios[d], DESIGNS.index(d))):
            if groups and ratios[design] == ratios[groups[-1][0]]:
                groups[-1].append(design)
            else:
                groups.append([design])
        records.append(dict(mesh=mesh, applicable=applicable, common_input_checks=checks,
            common_inputs={key: next(iter(usable.values())).get(key) for key in COMMON_INPUTS} if applicable else None,
            source_pressure_over_current_ratios=ratios, lower_objective_order=groups,
            description='Conditional direction from recorded paper pressure/current ratios and common feed, area, 0.4 V and scale; not a published scalar value.'))
    return records


def closure_variants(parsed, primary_variant):
    variants = [primary_variant]
    diagnostic = parsed['study'].get('diagnostic_variants', {})
    if not isinstance(diagnostic, dict):
        raise ValueError('study.diagnostic_variants must be an object when supplied')
    for variant in diagnostic:
        if not isinstance(variant, str) or not variant:
            raise ValueError('Diagnostic variant names must be nonempty strings')
        if variant not in variants:
            variants.append(variant)
    for row in parsed['study'].get('cases', []):
        variant, design, mesh = key_for(row)
        if design == 'CFC' and mesh == 'coarse' and variant not in variants:
            variants.append(variant)
    return variants


def style_axis(ax):
    ax.grid(axis='y', color='#E4E9ED', linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#ACB6BE')
    ax.tick_params(colors='#34424E', labelsize=10)


def set_extent(ax, values):
    low, high = min([0., *values]), max([0., *values])
    span = high-low or 1.
    ax.set_ylim(low-.04*span if low < 0 else 0., high+.23*span if high else 1.)


def draw_observation(ax, x, record, color, marker):
    if record['state'] == 'plotted':
        ax.plot(x, record['value'], marker=marker, markersize=6.5, color=color, linestyle='none', zorder=4)
    else:
        text = '!' if record['state'] == 'refused' else '×'
        ax.text(x, -.055, text, transform=ax.get_xaxis_transform(), ha='center', va='center',
                color='#A22B36' if text == '!' else color, fontsize=11, fontweight='bold', clip_on=False)


def reference_lines(ax, parsed, metric, designs):
    records = []
    for design in designs:
        value = parsed['references'].get(design, {}).get(metric)
        if value is not None:
            ax.axhline(value, color=COLORS[design], linestyle=(0, (5, 3)), linewidth=1.2, alpha=.9)
            records.append(dict(design=design, metric=metric, value=value,
                                report_origins=parsed['reference_origins'][design][metric]))
    return records


def case_status(parsed, keys):
    present = sum(key in parsed['qualified'] for key in keys)
    refused = sum(key in parsed['refused'] for key in keys)
    missing = len(keys)-present-refused
    return dict(expected=len(keys), qualified=present, refused=refused, missing=missing,
                complete=present == len(keys))


def status_text(status):
    text = (f'{status["qualified"]}/{status["expected"]} qualified cases' if status['complete'] else
            f'INCOMPLETE — {status["qualified"]}/{status["expected"]} qualified; '
            f'{status["missing"]} missing, {status["refused"]} refused')
    if status.get('missing_metric_values'):
        text += f'; {status["missing_metric_values"]} missing regional values'
    return text


def refinement_figure(parsed, primary_variant):
    keys = [(primary_variant, design, mesh) for design in DESIGNS for mesh in MESHES]
    status = case_status(parsed, keys)
    directions = conditional_scalar_directions(parsed, primary_variant)
    fig, axes = plt.subplots(1, 3, figsize=(15., 6.1))
    fig.subplots_adjust(left=.065, right=.985, bottom=.25, top=.76, wspace=.28)
    title = parsed['study'].get('mass_frame_plot_title', 'P011 mass-frame model: mesh comparison')
    fig.suptitle(title, x=.065, y=.96, ha='left', fontsize=17, fontweight='bold')
    fig.text(.065, .904, f'Primary variant: {primary_variant}  ·  {status_text(status)}', fontsize=10.5,
             color='#8D5A16' if not status['complete'] else '#506371')
    handles = [Line2D([], [], color=COLORS[d], marker=MARKERS[d], linestyle='none', label=d, markersize=6) for d in DESIGNS]
    handles += [Line2D([], [], color='#626D76', linestyle=(0, (5, 3)), label='Recorded paper value')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.055, .866), ncol=4, frameon=False, fontsize=10)
    observations, references = [], []
    titles = ('(a) Current density', '(b) Port-mean static pressure drop', '(c) Scalar objective — lower is better')
    ylabels = ('Current density (A cm$^{-2}$)', 'Pressure drop (Pa)', 'Scalar objective')
    for ax, metric, title, ylabel in zip(axes, CORE, titles, ylabels):
        style_axis(ax)
        refs = reference_lines(ax, parsed, metric, DESIGNS) if metric != 'objective' else []
        references.extend(refs)
        values = [record['value'] for record in refs]
        for i, design in enumerate(DESIGNS):
            for j, mesh in enumerate(MESHES):
                record = observation(parsed, (primary_variant, design, mesh), metric)
                observations.append(record)
                draw_observation(ax, j+(i-1)*.09, record, COLORS[design], MARKERS[design])
                if record['value'] is not None:
                    values.append(record['value'])
        set_extent(ax, values)
        ax.set_xlim(-.3, 2.3)
        ax.set_xticks(range(3), [x.title() for x in MESHES])
        ax.tick_params(axis='x', pad=16)
        ax.set_xlabel('Mesh level', labelpad=8)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(title, fontsize=11.5, loc='left', pad=13)
    ordering = {}
    for record in directions:
        if record['applicable']:
            label = ' < '.join(' = '.join(group) for group in record['lower_objective_order'])
            ordering.setdefault(label, []).append(record['mesh'])
    text = ('Conditional paper direction: '+ '; '.join(f'{label} ({", ".join(meshes)})' for label, meshes in ordering.items())
            if ordering else 'Conditional paper scalar direction unavailable: common-input/reference evidence is incomplete.')
    fig.text(.065, .135, '\n'.join(textwrap.wrap(text, 155)), fontsize=9, color='#506371', va='top')
    fig.text(.065, .079, 'Points are exact report observations; no joining curves, interpolation or fits. × below an axis: missing; !: refused.',
             fontsize=9, color='#506371')
    fig.text(.065, .042, 'Dashed references are reported values, not uncertainty intervals. No published scalar value is invented; numerical qualification does not imply paper agreement.',
             fontsize=8.7, color='#506371')
    return fig, dict(status=status, observations=observations, paper_references=references,
                     scalar_reference_directions=directions)


def closure_figure(parsed, primary_variant):
    variants = closure_variants(parsed, primary_variant)
    custom_labels = parsed['study'].get('variant_plot_labels', {})
    if not isinstance(custom_labels, dict):
        raise ValueError('study.variant_plot_labels must be an object')
    keys = [(variant, 'CFC', 'coarse') for variant in variants]
    status = case_status(parsed, keys)
    status['missing_metric_values'] = sum(observation(parsed, key, metric)['state'] != 'plotted'
        for key in keys if key in parsed['qualified'] for metric in RH_METRICS)
    status['complete'] = status['complete'] and status['missing_metric_values'] == 0
    width = max(11.5, min(22., 2.1*len(variants)+2.5))
    fig, axes = plt.subplots(2, 2, figsize=(width, 8.9))
    fig.subplots_adjust(left=.085, right=.98, bottom=.20, top=.83, wspace=.23, hspace=.66)
    fig.suptitle('P011 coarse CFC: declared closure sensitivities', x=.085, y=.97, ha='left', fontsize=17, fontweight='bold')
    fig.text(.085, .922, f'Primary: {primary_variant}  ·  {status_text(status)}  ·  Diagnostic alternatives are not fitted parameters',
             fontsize=10, color='#8D5A16' if not status['complete'] else '#506371')
    metric_names = (*CORE[:2], *RH_METRICS)
    titles = ('(a) Current density', '(b) Port-mean static pressure drop',
              '(c) Cathode catalyst layer: maximum RH', '(d) Anode channel: maximum RH')
    ylabels = ('Current density (A cm$^{-2}$)', 'Pressure drop (Pa)', 'Maximum RH (dimensionless)', 'Maximum RH (dimensionless)')
    labels = [str(custom_labels.get(v, textwrap.fill(v.replace('-', ' '), 18))) for v in variants]
    labels[0] = 'Primary\n'+labels[0]
    observations, references = [], []
    for ax, metric, title, ylabel in zip(axes.ravel(), metric_names, titles, ylabels):
        style_axis(ax)
        ax.axvspan(-.42, .42, color='#F0F3F5', zorder=0)
        refs = reference_lines(ax, parsed, metric, ('CFC',)) if metric in CORE else []
        references.extend(refs)
        values = [record['value'] for record in refs]
        if metric in RH_METRICS:
            ax.axhline(1., color='#737D86', linestyle=':', linewidth=1.1)
            values.append(1.)
        for i, variant in enumerate(variants):
            record = observation(parsed, (variant, 'CFC', 'coarse'), metric)
            observations.append(record)
            draw_observation(ax, i, record, COLORS['CFC'] if i == 0 else '#665185', 'o' if i == 0 else 'D')
            if record['value'] is not None:
                values.append(record['value'])
        set_extent(ax, values)
        ax.set_xlim(-.5, len(variants)-.5)
        ax.set_xticks(range(len(variants)), labels)
        ax.tick_params(axis='x', pad=15, labelsize=8.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11.2, loc='left', pad=10)
    fig.text(.085, .105, 'RH uses the regional gas maximum, p_out·y_water / p_sat(T). Dotted RH = 1 denotes vapor saturation, not a paper target.',
             fontsize=9, color='#506371')
    fig.text(.085, .069, 'Dashed current/pressure lines: recorded CFC paper values. ×: missing diagnostic/observation; !: refused case. No values are substituted.',
             fontsize=9, color='#506371')
    fig.text(.085, .033, 'These are declared model sensitivities on the coarse mesh. A closure result alone establishes neither mesh convergence nor paper replication.',
             fontsize=9, color='#506371')
    return fig, dict(variants=variants, status=status, observations=observations, paper_references=references,
                     relative_humidity_reference=dict(value=1., meaning='Vapor saturation; not a published uncertainty interval'))


def render(report_path, output, *, primary_variant=None, dpi=180):
    report_path, output = Path(report_path), Path(output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    if not isinstance(dpi, int) or isinstance(dpi, bool) or not 72 <= dpi <= 1200:
        raise ValueError('DPI must be an integer between 72 and 1200')
    parsed = load_report(report_path)
    primary = primary_variant or parsed['study'].get('primary_variant', 'default')
    if not isinstance(primary, str) or not primary:
        raise ValueError('Primary variant must be a nonempty string')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'axes.unicode_minus': False})
    figures = []
    try:
        figures.append(('mass-frame-mesh-comparison', *refinement_figure(parsed, primary)))
        figures.append(('mass-frame-closure-sensitivity', *closure_figure(parsed, primary)))
        output.mkdir(parents=True, exist_ok=False)
        details = {}
        for stem, figure, detail in figures:
            details[stem] = detail
            for suffix in ('png', 'pdf'):
                figure.savefig(output/f'{stem}.{suffix}', dpi=dpi, facecolor='white',
                               metadata={'Creator': 'FlowField P011 mass-frame report plotter'})
        provenance = dict(report=str(report_path.resolve()), report_sha256=parsed['loaded_report_sha256'],
            generator=str(Path(__file__).resolve()), generator_sha256=sha(Path(__file__)),
            python_version=platform.python_version(), numpy_version=np.__version__, matplotlib_version=matplotlib.__version__,
            primary_variant=primary, report_paper_validated=parsed['report'].get('paper_validated'),
            report_numerical_audits_passed=parsed['report'].get('numerical_audits_passed'),
            qualifications='Only rows with numerical_audit_passed=true and finite numeric core metrics are plotted; no new CFD audit is performed.',
            interpolation_performed=False, fitting_performed=False, uncertainty_bands_drawn=False,
            figures=details, files_sha256={p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()},
            refused_observations=[dict(case=list(key), reasons=reasons) for key, reasons in sorted(parsed['refused'].items())])
        requested = {tuple(record['case']) for figure in details.values() for record in figure['observations']}
        provenance['qualified_cases_outside_requested_panels'] = [list(key) for key in sorted(parsed['qualified']) if key not in requested]
        (output/'plot-provenance.json').write_text(json.dumps(provenance, indent=2, allow_nan=False)+'\n')
        return provenance
    finally:
        for _, figure, _ in figures:
            plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing figures are never overwritten')
    parser.add_argument('--primary-variant')
    parser.add_argument('--dpi', type=int, default=180)
    args = parser.parse_args(argv)
    result = render(args.report, args.output, primary_variant=args.primary_variant, dpi=args.dpi)
    print(json.dumps({stem: record['status'] for stem, record in result['figures'].items()}, indent=2))


if __name__ == '__main__':
    main()
