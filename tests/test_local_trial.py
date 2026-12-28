"""The two local engines must see exactly the same new questions in the same order."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest import TestCase

from bench import study
from tools import local_trial as trial, reasoning_eval, reasoning_field


class LocalTrial(TestCase):
    def test_sample_needs_no_labels_and_excludes_duplicates(self):
        rows = [dict(task=label, input=f'{label} {i}', mini=i == 0) for label in 'ab' for i in range(6)]
        rows.extend([dict(rows[0], mini=False), dict(rows[1]), dict(rows[4])])
        groups = trial.select(rows, {1, 7}, ['a', 'b'], size=2)
        picked = [rows[i]['input'] for ids in groups.values() for i in ids]
        self.assertEqual(len(picked), len(set(picked)))
        self.assertEqual(set(picked), {f'{k} {i}' for i in range(2, 6) for k in 'ab'})
        self.assertEqual(groups, trial.select(rows, {1, 7}, ['a', 'b'], size=2))
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            trial.select(rows, {1, 7}, ['a', 'b'], size=3)

    def test_original_splits_are_disjoint_and_program_is_pinned(self):
        import json
        old = json.loads((reasoning_eval.STUDY/'reasoning-split.json').read_bytes())
        used = {i for group in old['groups'].values() for i in group}
        used.update(int(q['id'].split('-')[1]) for q in reasoning_field.sampling()['questions'])
        plan = study._read(trial.DATA/'protocol.json')
        self.assertEqual(plan['program'], reasoning_eval._sha(Path(trial.__file__)))
        self.assertEqual(plan['baseline'], study._read(reasoning_eval.STUDY/'engine.json')['id'])
        self.assertEqual(plan['strata'], old['strata'])
        for name in trial.ROUNDS:
            picked = set(plan['groups'][name])
            self.assertEqual(len(picked), 368)
            self.assertFalse(picked & used)
            used.update(picked)

    def test_abstentions_errors_and_failures_remain_in_denominator(self):
        plan = dict(id='a'*64, groups=dict(first=[1, 2], second=[3, 4]), strata=['a', 'b'],
                    per_stratum=1, baseline=trial.BASE)

        def result(engine, values):
            runs = {}
            for i, group in enumerate(trial.ROUNDS):
                records = [dict(task=f'bbeh-{2*i+j+1}', stratum=s, outcome=values[2*i+j])
                           for j, s in enumerate(plan['strata'])]
                counts = Counter(dict.fromkeys(trial.OUTCOMES, 0))
                counts.update(r['outcome'] for r in records)
                runs[group] = dict(summary=dict(total=2, local=counts['correct']+counts['incorrect'],
                                                outcomes=dict(counts)), records=records)
            return dict(schema=1, kind='local-coverage-result', plan=plan['id'], engine=engine, runs=runs)
        a = result(trial.BASE, ['correct', 'needs_model', 'error', 'incorrect'])
        b = result('x', ['needs_model', 'correct', 'correct', 'incorrect'])
        stats = trial.compare(plan, a, b)
        self.assertEqual((stats['wins'], stats['losses'], stats['ties'], stats['total']), (2, 1, 1, 4))
        self.assertEqual(stats['delta_points'], 25)
        self.assertEqual(stats['two_sided_p'], 1)
        for field in ('order', 'group', 'counts', 'duplicate', 'engine'):
            tampered = deepcopy(b)
            item = tampered['runs']['second']
            if field == 'order':
                item['records'].reverse()
            elif field == 'group':
                item['records'][0]['stratum'] = 'b'
            elif field == 'counts':
                item['summary']['local'] = 0
            elif field == 'duplicate':
                item['records'][0]['task'] = 'bbeh-1'
            else:
                tampered['engine'] = trial.BASE
            with self.subTest(field=field), self.assertRaises(ValueError):
                trial.compare(plan, a, tampered)
