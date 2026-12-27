"""Offline measurement controls and report integrity."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from tools import context_compare as study


class RequestStudyTests(unittest.TestCase):
    def test_unique_scripted_cases_and_total_calls(self):
        cases = list(study.cases())
        self.assertEqual(len(set(c.name for c in cases)), len(cases))
        self.assertEqual(len(cases), 13)
        self.assertEqual(sum(1 + len(case.actions) for case in cases), 49)
        self.assertTrue(any(not c.execute for c in cases))

    def test_real_transport_and_check_in_temporary_copy(self):
        cases = [c for c in study.cases() if c.name in ('csv-940', 'same-page', 'files')]
        # Both checkouts intentionally point at this tree for the A/A control.
        with patch.object(study, 'cases', return_value=cases):
            report = study.compare(study.ROOT)
        self.assertEqual(report['baseline'], report['current'])
        self.assertEqual(report['totals']['before'], report['totals']['after'])
        self.assertGreater(report['totals']['before'], 0)
        self.assertEqual(report['totals']['calls'], 12)
        self.assertEqual(len(report['scenarios']), 3)
        self.assertFalse(any(k.startswith('_context_study_') for k in sys.modules))
        self.assertNotIn(str(Path.home()), json.dumps(report))

    def test_round_trip_checks_character_bounds_and_content(self):
        source = 'Ж😺\r\nΩ'
        def page(a, b):
            return {'output': json.dumps(dict(ok=True, join='pieces', text_parts=[
                'q', {'read_result': 'earlier', 'text_slice': [a, b]}, '!']))}
        earlier = {'earlier': {'text': source}}
        self.assertEqual(study.expanded(page(1, 4), earlier)['text'], 'q😺\r\n!')
        for a, b in [(-1, 1), (0, 9), (2, 2), (3, 2)]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                study.expanded(page(a, b), earlier)
        with self.assertRaises(KeyError):
            study.expanded(page(0, 1), {})

    def test_altered_missing_and_duplicate_observations_are_rejected(self):
        case = study.Scenario('one', {'x': 'abc'}, (('read', {'path': 'x', 'offset': 0}),), 'read')
        call = dict(type='function_call', name='read', call_id='tool-1', arguments=json.dumps(case.actions[0][1]))
        reply = dict(type='function_call_output', call_id='tool-1',
                     output=json.dumps(dict(ok=True, text='abc', next_offset=None)))
        self.assertEqual(study.check_inputs(case, dict(input=[call, reply]))['tool-1']['text'], 'abc')
        for items in [[call], [reply], [call, call, reply], [call, reply, reply],
                      [dict(call, arguments='{}'), reply], [call, dict(reply, output=reply['output'].replace('abc', 'ab'))]]:
            with self.subTest(items=items), self.assertRaises(ValueError):
                study.check_inputs(case, dict(input=items))

    def test_different_action_results_states_and_missing_scenarios_stop_comparison(self):
        row = dict(calls=1, observations='digest', verified=False, bytes=1500)
        for changed in [{}, {'case': dict(row, calls=2)}, {'case': dict(row, observations='other')},
                        {'case': dict(row, verified=True)}, {'case': row, 'extra': row}]:
            with self.subTest(changed=changed), patch.object(study, 'measure', side_effect=[
                    ('a', {'case': row}), ('b', changed)]), self.assertRaises(ValueError):
                study.compare(study.ROOT)

    def test_review_reconstructs_both_tables_and_rejects_missing_or_invalid_lines(self):
        case = next(c for c in study.cases() if c.name == 'review')
        with patch.object(study, 'cases', return_value=[case]):
            data = study.compare(study.ROOT)
        self.assertEqual(data['totals']['calls'], 3)
        self.assertEqual(data['totals']['before'], data['totals']['after'])
        snapshot = dict(revision=1, changed=list(case.edits), contents=case.edits, diffs={})
        with self.assertRaisesRegex(ValueError, 'Missing review diff'):
            study.review_data(case, snapshot, {})
        for bad, message in [(dict(parts=[dict(added_lines=[0, 228])]), 'Invalid line span'),
                             ('--- original\n', 'Review diff changed')]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                study.review_data(case, dict(snapshot, diffs=dict.fromkeys(case.edits, bad)), {})
        for contents in [None, {'other': 'x'}]:
            with self.assertRaisesRegex(ValueError, 'Invalid draft reference'):
                study.expanded({'output': '{"whole_file_in_snapshot_contents":"report"}'}, {}, contents)

    def test_checkout_cleans_up_after_an_error(self):
        label = '_context_study_broken'
        with self.assertRaisesRegex(RuntimeError, 'interrupted'), study.checkout(study.ROOT, label):
            self.assertIn(label + '.agent', sys.modules)
            raise RuntimeError('interrupted')
        self.assertFalse(any(k.startswith(label) for k in sys.modules))
