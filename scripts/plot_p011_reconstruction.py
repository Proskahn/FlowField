#!/usr/bin/env python3
"""Plot the audited P011 reconstruction report as standalone PNG/PDF figures.

Example:
    .venv/bin/python scripts/plot_p011_reconstruction.py \
        --report path/to/report.json --output path/to/new-plot-directory

Only completed observations in the report are plotted. Missing CFC/IGA grid
cases or declared coarse closure variants remain visibly missing; they are
never interpolated, substituted or represented as zero-valued measurements.
No CFD is executed and the report is not modified.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import textwrap

# Keep font caches writable on local macOS and batch Linux installations.
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'flowfield-p011-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


DESIGNS = ('CFC', 'IGA')
MESHES = ('coarse', 'medium', 'fine')
COLORS = {'CFC': '#176B91', 'IGA': '#C25435'}
MARKERS = {'CFC': 'o', 'IGA': 's'}
SOURCE_DOI = '10.1016/j.renene.2026.125531'
CURRENT = 'current_density_A_cm2'
PRESSURE = 'pressure_drop_Pa'
WATER = 'cathode_channel_max_water_concentration_mol_m3'
OXYGEN = 'cathode_channel_min_oxygen_concentration_mol_m3'
# Figure 7(f) at 0.4 V and Figure 10(a,d) with the adjoining section 5.2 text.
# Current/pressure values in each report are checked against these references.
# Water is a reported holdout with an unresolved phase interpretation.
PUBLISHED = {
    'CFC': {CURRENT: 1.2021, PRESSURE: 14.23, WATER: 18.497, OXYGEN: 1.441},
    'IGA': {CURRENT: 1.4307, PRESSURE: 16.05, WATER: 18.512, OXYGEN: 1.093},
}
VARIANT_LABELS = {
    'default': 'Default\nwet PEM only',
    'all-wet-conductivity': 'Wet conductivity\nPEM + CL',
    'ideal-wet-net0': 'Ideal wet vapor\nnet H₂O/H⁺ = 0',
    'ideal-wet-net02': 'Ideal wet vapor\nnet H₂O/H⁺ = 0.2',
}
VARIANT_ORDER = ('all-wet-conductivity', 'ideal-wet-net0', 'ideal-wet-net02')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_report(path):
    report = json.loads(path.read_text())
    observations = report.get('observations')
    if not isinstance(observations, list):
        raise ValueError('The report must contain an observations list')
    index = {}
    for row in observations:
        key = (row['variant'], row['design'], row['mesh'])
        if key in index:
            raise ValueError(f'Duplicate variant/design/mesh observation: {key}')
        if row.get('numerical_audit_passed') is not True:
            raise ValueError(f'Cannot plot an unqualified case as a computed result: {key}')
        for metric in (CURRENT, PRESSURE, WATER, OXYGEN):
            value = row.get(metric)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{key}: missing, nonfinite or negative {metric}')
        if row['design'] in DESIGNS:
            comparison = row.get('published_comparison', {})
            for metric in (CURRENT, PRESSURE):
                reference = comparison.get(metric, {}).get('published')
                if reference is not None and not math.isclose(reference, PUBLISHED[row['design']][metric], rel_tol=1e-10):
                    raise ValueError(f'{key}: report reference differs from Li2026 {metric}')
        index[key] = row
    return report, index


def style_axis(ax):
    ax.set_facecolor('white')
    ax.grid(axis='y', color='#E5E9ED', linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#A9B2BB')
    ax.tick_params(colors='#34424E', labelsize=10)
    ax.margins(x=.08)


def reference_lines(ax, metric):
    for design in DESIGNS:
        ax.axhline(PUBLISHED[design][metric], color=COLORS[design], linestyle=(0, (5, 3)),
                   linewidth=1.35, alpha=.9, zorder=1)


def legend_handles():
    return [Line2D([], [], color=COLORS[d], marker=MARKERS[d], linewidth=1.5,
                   markersize=6, label=f'{d} computed') for d in DESIGNS] + [
        Line2D([], [], color=COLORS[d], linestyle=(0, (5, 3)), linewidth=1.35,
               label=f'{d} paper value') for d in DESIGNS]


def annotate_point(ax, x, y, design, digits):
    offset = -17 if design == 'CFC' else 8
    ax.annotate(f'{y:.{digits}f}', (x, y), xytext=(0, offset), textcoords='offset points',
                ha='center', va='center', fontsize=9, color=COLORS[design],
                bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=.5))


def missing_point(ax, x, design):
    # Axis-relative y places missing-data symbols below the frame, never at a
    # numerical data value. This position is independent of the metric scale.
    ax.plot(x, -.035, marker='x', color=COLORS[design], markersize=5,
            transform=ax.get_xaxis_transform(), clip_on=False, linestyle='none', alpha=.8)


def extent(values, metric):
    maximum = max([*values, *(PUBLISHED[d][metric] for d in DESIGNS)], default=1)
    return 0., maximum*1.21


def availability(keys, index):
    missing = [key for key in keys if key not in index]
    completed = len(keys)-len(missing)
    return missing, (f'INCOMPLETE — {completed}/{len(keys)} cases available' if missing
                     else f'All {len(keys)} plotted cases available')


def save_figure(fig, output, stem, dpi):
    for suffix in ('png', 'pdf'):
        fig.savefig(output/f'{stem}.{suffix}', dpi=dpi, facecolor='white',
                    metadata={'Creator': 'FlowField P011 reconstruction plotter'})
    plt.close(fig)


def refinement_figure(index, output, default_variant, dpi, study=None):
    study = study or {}
    keys = [(default_variant, design, mesh) for design in DESIGNS for mesh in MESHES]
    missing, status = availability(keys, index)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.1))
    fig.subplots_adjust(left=.085, right=.965, bottom=.23, top=.73, wspace=.28)
    fig.suptitle(study.get('plot_title', 'P011 default model: mesh refinement and paper comparison'),
                 x=.085, y=.965, ha='left', fontsize=17, fontweight='bold', color='#172C3C')
    fig.text(.085, .904, f'0.4 V  ·  CFC and IGA reference designs  ·  {status}',
             fontsize=10.5, color='#9A5A10' if missing else '#506371')
    fig.legend(handles=legend_handles(), loc='upper left', bbox_to_anchor=(.075, .865),
               ncol=4, frameon=False, fontsize=10, handlelength=2.3, columnspacing=2.)
    for ax, metric, ylabel, title in zip(axes, (CURRENT, PRESSURE),
            ('Current density (A cm$^{-2}$)', 'Cathode pressure drop (Pa)'),
            ('(a) Current density', '(b) Port-mean static pressure difference')):
        style_axis(ax)
        reference_lines(ax, metric)
        available = []
        for design in DESIGNS:
            ys = np.array([index[(default_variant, design, mesh)][metric]
                           if (default_variant, design, mesh) in index else np.nan for mesh in MESHES])
            available.extend(ys[np.isfinite(ys)])
            ax.plot(range(3), ys, marker=MARKERS[design], markersize=6,
                    linewidth=1.6, color=COLORS[design], zorder=4)
            for x, y in enumerate(ys):
                if np.isfinite(y):
                    annotate_point(ax, x, y, design, 3 if metric == CURRENT else 2)
                else:
                    missing_point(ax, x+(-.045 if design == 'CFC' else .045), design)
        ax.set_ylim(*extent(available, metric))
        ax.set_xlim(-.25, 2.25)
        ax.set_xticks(range(3), [x.title() for x in MESHES])
        ax.tick_params(axis='x', pad=12)
        ax.set_xlabel('Mesh level', labelpad=9, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, loc='left', fontsize=12, pad=13)
        values = ' / '.join(f'{d}: {PUBLISHED[d][metric]:.4f}' if metric == CURRENT
                            else f'{d}: {PUBLISHED[d][metric]:.2f}' for d in DESIGNS)
        ax.text(.99, .97, f'Paper {values}', transform=ax.transAxes, ha='right', va='top',
                fontsize=8.5, color='#506371', bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
    fig.text(.085, .107, 'Dashed lines: Li et al. (2026), Fig. 7(f). Reference values are not uncertainty intervals.',
             fontsize=9, color='#506371')
    fig.text(.085, .071, 'Computed current uses the 40 mm² active area; pressure uses area-mean inlet minus outlet static pressure.',
             fontsize=9, color='#506371')
    fig.text(.085, .035, study.get('plot_protocol', '× below the axis denotes unavailable data. Numerical qualification and agreement with the paper are separate.'),
             fontsize=9, color='#506371')
    save_figure(fig, output, 'default-mesh-comparison', dpi)
    return dict(expected_cases=keys, missing_cases=missing, complete=not missing)


def variants_in_report(report, index, default_variant):
    declared = set(report.get('study', {}).get('diagnostic_variants', {}))
    declared.update(row['variant'] for row in report.get('study', {}).get('cases', [])
                    if row.get('mesh') == 'coarse' and row.get('design') in DESIGNS)
    declared.update(variant for variant, design, mesh in index
                    if mesh == 'coarse' and design in DESIGNS)
    declared.discard(default_variant)
    return [default_variant, *(x for x in VARIANT_ORDER if x in declared),
            *sorted(declared-set(VARIANT_ORDER))]


def closure_figure(report, index, output, default_variant, dpi):
    variants = variants_in_report(report, index, default_variant)
    keys = [(variant, design, 'coarse') for variant in variants for design in DESIGNS]
    missing, status = availability(keys, index)
    # Extra variants increase width so labels and paired observations remain
    # readable. Standard four-variant campaigns produce a 13.2-inch figure.
    width = max(13.2, 2.8*len(variants)+2.)
    fig, axes = plt.subplots(2, 2, figsize=(width, 10.1))
    fig.subplots_adjust(left=.075, right=.965, bottom=.235, top=.79, wspace=.23, hspace=.60)
    fig.suptitle('P011 coarse-grid closure comparisons and spatial holdouts',
                 x=.075, y=.975, ha='left', fontsize=17, fontweight='bold', color='#172C3C')
    fig.text(.075, .932, f'0.4 V  ·  Alternatives are diagnostic models  ·  {status}',
             fontsize=10.5, color='#9A5A10' if missing else '#506371')
    fig.legend(handles=legend_handles(), loc='upper left', bbox_to_anchor=(.065, .902),
               ncol=4, frameon=False, fontsize=10, handlelength=2.3, columnspacing=2.)
    titles = ('(a) Current density', '(b) Port-mean static pressure difference',
              '(c) Channel water maximum — phase ambiguity', '(d) Channel oxygen minimum')
    ylabels = ('Current density (A cm$^{-2}$)', 'Cathode pressure drop (Pa)',
               'Water concentration (mol m$^{-3}$)', 'Oxygen concentration (mol m$^{-3}$)')
    labels = [VARIANT_LABELS.get(v, textwrap.fill(v.replace('-', ' '), 21)) for v in variants]
    if default_variant != 'default':
        labels[0] = 'Default\n'+textwrap.fill(default_variant.replace('-', ' '), 21)
    for ax, metric, title, ylabel in zip(axes.ravel(), (CURRENT, PRESSURE, WATER, OXYGEN), titles, ylabels):
        style_axis(ax)
        ax.axvspan(-.42, .42, color='#F1F4F6', zorder=0)
        reference_lines(ax, metric)
        available = []
        for design in DESIGNS:
            offset = -.115 if design == 'CFC' else .115
            for i, variant in enumerate(variants):
                key = (variant, design, 'coarse')
                if key not in index:
                    missing_point(ax, i+offset, design)
                    continue
                value = index[key][metric]
                available.append(value)
                ax.plot(i+offset, value, marker=MARKERS[design], color=COLORS[design],
                        markersize=6, linestyle='none', zorder=4)
                annotate_point(ax, i+offset, value, design, 3 if metric == CURRENT else 2)
        ax.set_ylim(*extent(available, metric))
        ax.set_xlim(-.5, len(variants)-.5)
        ax.set_xticks(range(len(variants)), labels)
        ax.tick_params(axis='x', labelsize=9, pad=13)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(title, loc='left', fontsize=11.5, pad=13)
        paper = ' / '.join(f'{d}: {PUBLISHED[d][metric]:.3f}' for d in DESIGNS)
        ax.text(.99, .97, f'Paper {paper}', transform=ax.transAxes, ha='right', va='top',
                fontsize=8.5, color='#506371', bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
    fig.text(.075, .147, 'Water holdout: computed values are vapor concentration. The paper calls the plotted water liquid,',
             fontsize=9.5, color='#7B431B')
    fig.text(.075, .124, 'but gives no phase conversion or plotting selection. These values do not establish phase-equivalent agreement.',
             fontsize=9.5, color='#7B431B')
    fig.text(.075, .089, 'Net water/proton is the net crossover coefficient, not intrinsic electroosmotic drag. × below an axis means unavailable data.',
             fontsize=9, color='#506371')
    fig.text(.075, .063, 'Paper holdouts: Li et al. (2026), Fig. 7(f), Fig. 10(a,d) and §5.2. Dashed lines are values, not error bars or 5% uncertainty bands.',
             fontsize=9, color='#506371')
    fig.text(.075, .037, f'Source DOI: {SOURCE_DOI}. Matching one observable does not validate the full model.',
             fontsize=9, color='#506371')
    save_figure(fig, output, 'coarse-closure-comparison', dpi)
    return dict(variants=variants, expected_cases=keys, missing_cases=missing, complete=not missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True,
                        help='New directory for two PNG/PDF figures and plotting provenance')
    parser.add_argument('--default-variant', help='Defaults to study.primary_variant, or default')
    parser.add_argument('--mesh-only', action='store_true', help='Skip the coarse closure comparison')
    parser.add_argument('--dpi', type=int, default=200)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory; existing figures are not overwritten')
    if not 72 <= args.dpi <= 1200:
        parser.error('DPI must be between 72 and 1200')
    report, index = load_report(args.report)
    if args.default_variant is None:
        args.default_variant = report.get('study', {}).get('primary_variant', 'default')
    args.output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False})
    refinement = refinement_figure(index, args.output, args.default_variant, args.dpi, report.get('study'))
    closures = None if args.mesh_only else closure_figure(report, index, args.output, args.default_variant, args.dpi)
    metadata = dict(report=str(args.report.resolve()), report_sha256=sha(args.report),
                    generator=str(Path(__file__).resolve()), generator_sha256=sha(Path(__file__)),
                    python_version=platform.python_version(), matplotlib_version=matplotlib.__version__,
                    source_doi=SOURCE_DOI, published_values=PUBLISHED,
                    report_paper_validated=report.get('paper_validated'),
                    report_calibration_performed=report.get('calibration_performed'),
                    water_comparison='Computed vapor; source calls water liquid without a phase conversion. Phase equivalence is unresolved.',
                    uncertainty_bands_drawn=False, refinement_figure=refinement, closure_figure=closures,
                    figures_sha256={p.name: sha(p) for p in sorted(args.output.iterdir()) if p.is_file()},
                    excluded_observation_labels=[row['label'] for row in report['observations']
                        if row['design'] not in DESIGNS or (row['variant'] != args.default_variant
                            and (args.mesh_only or row['mesh'] != 'coarse'))])
    (args.output/'plot-provenance.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(args.output.resolve()),
                         default_matrix_complete=refinement['complete'],
                         coarse_closure_matrix_complete=None if closures is None else closures['complete']), indent=2))


if __name__ == '__main__':
    main()
