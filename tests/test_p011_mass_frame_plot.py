"""Synthetic parser/plot fixtures only: these data are never CFD evidence."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/plot_p011_mass_frame.py'
spec = importlib.util.spec_from_file_location('plot_p011_mass_frame', SCRIPT)
plot = importlib.util.module_from_spec(spec); spec.loader.exec_module(plot)


def observation(design='CFC', mesh='coarse', variant='base', qualified=True):
    # Deliberately fabricated references test data-driven behavior; these are
    # not Li2026 reference values and must never be published as final figures.
    paper = {'CFC': (1., 10.), 'GA': (1.2, 11.), 'IGA': (1.5, 12.)}[design]
    return dict(label=f'SYNTHETIC-{variant}-{design}-{mesh}', variant=variant, design=design, mesh=mesh,
        numerical_audit_passed=qualified, current_density_A_cm2=.9, pressure_drop_Pa=4.5, objective=1.234567890123,
        inlet_flow_m3_s=4e-7, active_area_m2=4e-5, cell_voltage_V=.4, objective_scale=1e5,
        published_comparison={metric: {'published': value} for metric, value in zip(plot.CORE[:2], paper)},
        regional_water_diagnostics={'regions': {
            'CCL': {'relative_humidity': {'max': 1.57, 'volume_weighted_mean': .2}},
            'ACH': {'relative_humidity': {'max': 1.11, 'volume_weighted_mean': .3}}}})


def report(rows=None):
    return dict(study={'primary_variant': 'base', 'mass_frame_plot_title': 'SYNTHETIC TEST FIXTURE — not CFD evidence',
                       'diagnostic_variants': {'alternative': 'Synthetic sensitivity fixture'},
                       'cases': [dict(variant='base', design='CFC', mesh='coarse'),
                                 dict(variant='alternative', design='CFC', mesh='coarse')]},
                observations=[observation()] if rows is None else rows,
                numerical_audits_passed=True, paper_validated=False)


class MassFramePlotParsingTests(unittest.TestCase):
    def test_exact_metrics_and_regional_maximum_are_used(self):
        data = plot.parse_report(report())
        key = ('base', 'CFC', 'coarse')
        self.assertEqual(plot.observation(data, key, 'objective')['value'], 1.234567890123)
        self.assertEqual(plot.observation(data, key, 'CCL_RH_max')['value'], 1.57)
        self.assertEqual(plot.observation(data, key, 'ACH_RH_max')['value'], 1.11)
        self.assertEqual(data['references']['CFC']['pressure_drop_Pa'], 10.)

    def test_unqualified_and_invalid_core_rows_are_refused_not_drawn(self):
        for key, value in (('numerical_audit_passed', False), ('numerical_audit_passed', 1),
                           ('current_density_A_cm2', float('nan')), ('pressure_drop_Pa', float('inf')),
                           ('objective', True), ('objective', None)):
            row = observation(); row[key] = value
            data = plot.parse_report(report([row]))
            for metric in plot.CORE:
                item = plot.observation(data, ('base', 'CFC', 'coarse'), metric)
                with self.subTest(key=key, metric=metric):
                    self.assertEqual(item['state'], 'refused')
                    self.assertIsNone(item['value'])
            self.assertNotIn(('base', 'CFC', 'coarse'), data['qualified'])

    def test_missing_regional_max_has_no_average_or_other_region_fallback(self):
        row = observation(); row['regional_water_diagnostics']['regions']['CCL']['relative_humidity']['max'] = None
        data = plot.parse_report(report([row]))
        self.assertEqual(plot.observation(data, ('base', 'CFC', 'coarse'), 'CCL_RH_max')['state'], 'missing')
        self.assertEqual(plot.observation(data, ('base', 'CFC', 'coarse'), 'ACH_RH_max')['value'], 1.11)
        self.assertEqual(plot.observation(data, ('base', 'CFC', 'fine'), 'objective')['state'], 'missing')

    def test_duplicate_rows_and_conflicting_references_are_rejected(self):
        row = observation()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            plot.parse_report(report([row, copy.deepcopy(row)]))
        other = observation(mesh='fine')
        other['published_comparison']['pressure_drop_Pa']['published'] = 999.
        with self.assertRaisesRegex(ValueError, 'conflicting published'):
            plot.parse_report(report([row, other]))
        other['published_comparison']['pressure_drop_Pa']['published'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'invalid published'):
            plot.parse_report(report([row, other]))

    def test_conditional_scalar_direction_requires_actual_common_inputs(self):
        rows = [observation(design=d) for d in plot.DESIGNS]
        data = plot.parse_report(report(rows))
        direction = plot.conditional_scalar_directions(data, 'base')[0]
        self.assertTrue(direction['applicable'])
        self.assertEqual(direction['lower_objective_order'], [['IGA'], ['GA'], ['CFC']])
        self.assertEqual(direction['source_pressure_over_current_ratios']['IGA'], 8.)
        self.assertNotIn('published_objective', direction)
        for field in plot.COMMON_INPUTS:
            changed = copy.deepcopy(rows); changed[-1][field] *= 2
            with self.subTest(field=field):
                direction = plot.conditional_scalar_directions(plot.parse_report(report(changed)), 'base')[0]
                self.assertFalse(direction['applicable'])
                self.assertEqual(direction['source_pressure_over_current_ratios'], {})
                self.assertEqual(direction['lower_objective_order'], [])
        for row in rows:
            row['cell_voltage_V'] = .8
        self.assertFalse(plot.conditional_scalar_directions(plot.parse_report(report(rows)), 'base')[0]['applicable'])

    def test_missing_reference_or_common_input_does_not_invent_direction(self):
        rows = [observation(design=d) for d in ('CFC', 'IGA')]
        del rows[1]['published_comparison']
        direction = plot.conditional_scalar_directions(plot.parse_report(report(rows)), 'base')[0]
        self.assertFalse(direction['applicable'])
        rows[1] = observation(design='IGA'); del rows[1]['inlet_flow_m3_s']
        self.assertFalse(plot.conditional_scalar_directions(plot.parse_report(report(rows)), 'base')[0]['applicable'])

    def test_only_declared_closure_variants_are_shown_and_missing_stays_missing(self):
        rows = [observation(), observation(variant='not-declared')]
        data = plot.parse_report(report(rows))
        self.assertEqual(plot.closure_variants(data, 'base'), ['base', 'alternative'])
        missing = plot.observation(data, ('alternative', 'CFC', 'coarse'), 'current_density_A_cm2')
        self.assertEqual(missing['state'], 'missing')
        self.assertIsNone(missing['value'])


class MassFramePlotRenderingTests(unittest.TestCase):
    def test_incomplete_figures_have_no_interpolated_curves_or_fake_objective_reference(self):
        data = plot.parse_report(report([observation(), observation(design='GA', qualified=False)]))
        figure, metadata = plot.refinement_figure(data, 'base')
        self.addCleanup(plot.plt.close, figure)
        self.assertFalse(metadata['status']['complete'])
        self.assertEqual(metadata['status']['qualified'], 1)
        self.assertEqual(metadata['status']['refused'], 1)
        self.assertEqual(metadata['status']['missing'], 7)
        self.assertEqual(len(figure.axes), 3)
        for ax in figure.axes:
            for line in ax.lines:
                if line.get_linestyle() == 'None':
                    self.assertEqual(len(np.atleast_1d(line.get_ydata())), 1)
        self.assertTrue(all(line.get_linestyle() == 'None' for line in figure.axes[2].lines))
        self.assertEqual(sum(r['state'] == 'plotted' for r in metadata['observations']), 3)
        self.assertTrue(any(t.get_text() == '!' for ax in figure.axes for t in ax.texts))
        self.assertTrue(any(t.get_text() == '×' for ax in figure.axes for t in ax.texts))

    def test_empty_report_still_yields_visibly_incomplete_figures(self):
        data = plot.parse_report(report([]))
        figure, metadata = plot.refinement_figure(data, 'base')
        self.addCleanup(plot.plt.close, figure)
        self.assertEqual(metadata['status']['missing'], 9)
        self.assertEqual(metadata['paper_references'], [])
        self.assertTrue(all(not ax.lines for ax in figure.axes))

    def test_missing_regional_metrics_prevent_complete_closure_figure(self):
        rows = [observation(), observation(variant='alternative')]
        del rows[-1]['regional_water_diagnostics']
        figure, metadata = plot.closure_figure(plot.parse_report(report(rows)), 'base')
        self.addCleanup(plot.plt.close, figure)
        self.assertEqual(metadata['status']['qualified'], 2)
        self.assertEqual(metadata['status']['missing'], 0)
        self.assertEqual(metadata['status']['missing_metric_values'], 2)
        self.assertFalse(metadata['status']['complete'])

    def test_standalone_files_provenance_hashes_and_exact_sidecar_values(self):
        with tempfile.TemporaryDirectory(prefix='p011-synthetic-plot-test-') as tmp:
            root = Path(tmp); source = root/'SYNTHETIC-report.json'; output = root/'temporary-figures'
            source.write_text(json.dumps(report()))
            info = plot.render(source, output, dpi=72)
            for stem in ('mass-frame-mesh-comparison', 'mass-frame-closure-sensitivity'):
                self.assertTrue((output/f'{stem}.png').read_bytes().startswith(b'\x89PNG'))
                self.assertTrue((output/f'{stem}.pdf').read_bytes().startswith(b'%PDF'))
            self.assertEqual(info['report_sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(info['generator_sha256'], hashlib.sha256(SCRIPT.read_bytes()).hexdigest())
            for name, digest in info['files_sha256'].items():
                self.assertEqual(digest, hashlib.sha256((output/name).read_bytes()).hexdigest())
            mesh = info['figures']['mass-frame-mesh-comparison']
            scalar = next(x for x in mesh['observations'] if x['state'] == 'plotted' and x['metric'] == 'objective')
            self.assertEqual(scalar['value'], 1.234567890123)
            self.assertFalse(info['interpolation_performed'])
            self.assertFalse(info['fitting_performed'])
            self.assertFalse(info['uncertainty_bands_drawn'])
            self.assertEqual(info, json.loads((output/'plot-provenance.json').read_text()))
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            with self.assertRaises(FileExistsError):
                plot.render(source, output, dpi=72)
            self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})


if __name__ == '__main__':
    unittest.main()
