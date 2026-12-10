"""P003 uses explicit constraints and never projects optimizer proposals."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from flowfield import P003Problem, TopologyConfig
from flowfield.optimization import main, optimize
from flowfield.optimization.registry import resolve_optimizer
from flowfield.optimization.state import ResumeError
from test_random_search import VolumeProblem


class RepairProblem(VolumeProblem):
    """External synthetic repair fixture retained for generic budget tests."""
    def evaluate_raw(self,x):
        result=super().evaluate_raw(x)
        loss=sum((v-.01)**2 for v in x)
        result.update(objective=loss,unpenalized_objective=loss,
                      objectives={'loss':loss,'other_loss':sum((v-.02)**2 for v in x)})
        return result


class ConstrainedP003(P003Problem):
    """Actual P003 geometry with synthetic physical observations, including infeasible ones."""
    def __init__(self):
        super().__init__(config=TopologyConfig(design_nx=4,design_ny=4,filter_radius_m=.004))
        self.calls=[]

    def evaluate_raw(self,x):
        self.calls.append(list(x))
        volume=self.decode(x)['volume_fraction']
        mean=sum(x)/len(x)
        return dict(status='ok',objective=-mean,
                    objectives={'negative_mean':-mean,'spread':sum((v-mean)**2 for v in x)},
                    constraints={'channel_volume':volume-self.config.volume_limit})


class P003ConstraintTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)

    def run_problem(self,problem,folder='run',**options):
        return optimize(problem,optimizer='nsga2',output=self.root/folder,
                        **(dict(budget=6,seed=42,population=4,with_ioh=False)|options))

    def rows(self,folder='run'):
        return [json.loads(line) for line in (self.root/folder/'evaluations.jsonl').read_text().splitlines()]

    def test_unconstrained_optimizers_reject_p003_before_evaluation(self):
        for method in ('random','cmaes','lqcmaes','bo','turbo','pso','de'):
            problem=ConstrainedP003()
            with self.subTest(method=method),self.assertRaisesRegex(ValueError,'constraint'):
                optimize(problem,optimizer=method,output=self.root/method,budget=2,with_ioh=False)
            self.assertFalse(problem.calls)
            self.assertFalse((self.root/method).exists())
        for method in ('scbo','qnei','nsga2','qlognehvi','qlognparego'):
            self.assertEqual(resolve_optimizer(ConstrainedP003(),method),method)

    def test_nsga2_keeps_infeasible_coordinates_and_feasible_archive_separate(self):
        problem=ConstrainedP003();summary=self.run_problem(problem)
        rows=self.rows()
        self.assertEqual(problem.calls,[row['x'] for row in rows])
        self.assertTrue(any(row['result']['constraints']['channel_volume']>0 for row in rows))
        self.assertTrue(any(not row['feasible'] for row in rows))
        self.assertTrue(all(not row.get('proposal') for row in rows))
        self.assertEqual(summary['best_feasible_design'],problem.initial_design())
        manifest=json.loads((self.root/'run/experiment.json').read_text())
        self.assertNotIn('+candidate-repair',manifest['optimizer_revision'])
        self.assertIsNone(manifest.get('optimizer_settings',{}).get('candidate_repair'))

    def test_partial_population_extension_replays_exact_submitted_coordinates(self):
        first=ConstrainedP003();self.run_problem(first)
        prefix=(self.root/'run/evaluations.jsonl').read_bytes()
        after=ConstrainedP003();summary=self.run_problem(after,resume=True,extend_budget=14)
        reference=ConstrainedP003();self.run_problem(reference,'reference',budget=14)
        self.assertEqual(first.calls+after.calls,reference.calls)
        self.assertEqual(summary['new_attempts'],8)
        self.assertTrue((self.root/'run/evaluations.jsonl').read_bytes().startswith(prefix))
        self.assertEqual([row['x'] for row in self.rows()],[row['x'] for row in self.rows('reference')])

    def test_old_objective_identity_cannot_resume(self):
        self.run_problem(ConstrainedP003())
        path=self.root/'run/experiment.json';saved=json.loads(path.read_text())
        saved['problem_name']=saved['problem_name'].replace('v2-constrained','v1')
        path.write_text(json.dumps(saved))
        problem=ConstrainedP003()
        with self.assertRaises(ResumeError):self.run_problem(problem,resume=True)
        self.assertFalse(problem.calls)

    def test_dry_runs_accept_constrained_samplers_without_creating_output(self):
        for method in ('scbo','qnei'):
            stream=io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(main(['--problem','P003','--optimizer',method,'--budget','5',
                                       '--dry-run','--output',str(self.root/method)]),0)
            entry=json.loads(stream.getvalue())['problems'][0]
            self.assertEqual(entry['dimension'],2145)
            self.assertIsNone(entry.get('candidate_repair'))
            self.assertFalse((self.root/method).exists())


if __name__=='__main__':unittest.main()
