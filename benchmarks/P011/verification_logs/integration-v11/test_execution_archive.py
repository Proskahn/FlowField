import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('execution_archive',HERE/'archive_execution.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class ExecutionDiscoveryTests(unittest.TestCase):
    def test_discovery_is_read_only_and_marks_partial_matrix_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);root=repo/'run';root.mkdir();cases=[]
            for i in range(19):
                case=root/f'case-{i}';case.mkdir();(case/'case.json').write_text('{}')
                cases.append(dict(label=f'case-{i}',directory=f'run/case-{i}'))
                if i<18:
                    (case/'result.json').write_text('{"status":"ok"}')
                    status=case/'postProcessing/p011/status.json';status.parent.mkdir(parents=True)
                    status.write_text('{"converged":true,"iteration":123}')
            (root/'study.json').write_text(json.dumps(dict(cases=cases,excluded_trials=[dict(directory='run/'+x,reason=x) for x in m.EXCLUDED])))
            before={str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            with patch.object(m,'sha',side_effect=AssertionError('Discovery must not hash fields')):
                observed=m.discover(root,repo)
            self.assertEqual(observed['completed_case_count'],18)
            self.assertFalse(observed['complete']);self.assertFalse(observed['queue_summary_present'])
            after={str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            self.assertEqual(before,after)

    def test_ambiguous_case_resolution_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'case.json').write_text('{}');child=root/'P011-second';child.mkdir()
            (child/'case.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'exactly one'):m.resolve(root)

    def queue_fixture(self,repo):
        old=repo/'sorption-100-CFC-coarse';new=repo/'sorption-100-long-CFC-coarse';other=repo/'other'
        for p in (old,new,other):p.mkdir();(p/'case.json').write_text('{}')
        study=dict(cases=[dict(label=old.name,directory=new.name),dict(label='other',directory='other')],
                   excluded_trials=[dict(directory=old.name,reason='intentionally stopped for insufficient ceiling')])
        resources=[dict(action='intentional_stop_superseded_trial',case=old.name,directory=old.name,
                        replacement_directory=new.name,utc='2026-12-04T22:14:59+00:00',reason='Stopped and superseded')]
        queue=dict(local_cpu_only=True,actual_benchmarks_launched=False,events=[
            dict(action='started',case=old.name,command=['python','run','--case',str(old)]),
            dict(action='completed',case=old.name,status='failed',exit_code=1),
            dict(action='started',case='other',command=['python','run','--case',str(other)]),
            dict(action='completed',case='other',status='ok',exit_code=0)])
        return queue,study,resources

    def test_exact_documented_superseded_queue_trial_is_retained_as_intentional_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);queue,study,resources=self.queue_fixture(repo)
            accepted=m.validate_queue(queue,study,resources,repo)
            self.assertEqual(len(accepted),1)
            self.assertEqual(accepted[0]['original_case'],str((repo/'sorption-100-CFC-coarse').resolve()))
            self.assertEqual(accepted[0]['queue_completed']['status'],'failed')
            self.assertEqual(accepted[0]['replacement_case'],str((repo/'sorption-100-long-CFC-coarse').resolve()))

    def test_missing_event_wrong_original_and_unrelated_failure_are_not_exempted(self):
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);queue,study,resources=self.queue_fixture(repo)
            with self.assertRaisesRegex(ValueError,'resource event'):m.validate_queue(queue,study,[],repo)
            changed=copy.deepcopy(resources);changed[0]['directory']='other'
            with self.assertRaisesRegex(ValueError,'exact original'):m.validate_queue(queue,study,changed,repo)
            changed=copy.deepcopy(queue);changed['events'][0]['command'][-1]=str(repo/'sorption-100-long-CFC-coarse')
            with self.assertRaisesRegex(ValueError,'documented superseded original'):m.validate_queue(changed,study,resources,repo)
            changed=copy.deepcopy(queue);changed['events'][-1].update(status='failed',exit_code=1)
            with self.assertRaisesRegex(ValueError,'documented superseded original'):m.validate_queue(changed,study,resources,repo)

    def test_hash_metadata_records_source_time_without_changing_source(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'log';p.write_text('retained bytes')
            before=p.stat().st_mtime_ns;record=m.file_record(p)
            self.assertEqual(record['sha256'],m.sha(p));self.assertEqual(record['source_mtime_ns'],before)
            self.assertEqual(p.stat().st_mtime_ns,before)


if __name__=='__main__':unittest.main()
