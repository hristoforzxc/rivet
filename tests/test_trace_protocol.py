"""Rebuild an output-prediction plan without solving or inspecting any evaluation task."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from bench import study
from tools import trace_protocol as trace


class OutputPredictionProtocol(TestCase):
    def test_recursive_types_and_unordered_values(self):
        for left, right in [("{'x': [1, False], 'y': (2,)}", "{'y': (2,), 'x':[1,False]}"),
                            ('{4, 2, 8}', '{8, 4, 2}'), ('None', 'None'), ('set()', 'set()'),
                            ("b'abc'", 'b"abc"'), ('-3.25', '-3.250'), ('0x10', '16')]:
            self.assertTrue(trace.grade(left, right))
        for left, right in [('1', 'True'), ('1.0', '1'), ('(1,)', '[1]'), ('{1}', '{1.0}'),
                            ('{0: True}', '{False: 1}'), ('[1, 2]', '[2, 1]'), ('[1]', '[True]'),
                            ('1e500', '1e500'), ('[1]*2', '[1,1]'), ('sum([3])', '3'), (4, '4'),
                            ('3', 'not a literal'), ('3\n4', '4'), ('...', '...'), ('0'*17000, '0')]:
            self.assertFalse(trace.grade(left, right))

    def test_checksum_order_and_label_blindness(self):
        rows = [dict(id=f'sample_{i}', code='def f(x): return x', input=repr(i), output='hidden') for i in range(3)]
        def install(data):
            raw = b'\n'.join(map(study._bytes, data))
            path.write_bytes(raw)
            return {'crux': dict(name=path.name, size=len(raw), sha256=sha256(raw).hexdigest(), rows=3, distinct=3)}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'crux.jsonl'
            with patch.dict(trace.SOURCES, install(rows), clear=True):
                tasks = list(trace.inventory(root))
                plan = trace.protocol(tasks)
                self.assertTrue(all(q.reference is None for q in tasks))
                self.assertEqual([q.reference for q in trace.inventory(root, labels=True)], ['hidden'] * 3)
                self.assertIn('f(1)', tasks[1].prompt)
                self.assertNotIn('sample_', tasks[1].prompt)
                for private in ('hidden', 'def f('):
                    self.assertNotIn(private, json.dumps(plan))
                plan_path = root / 'plan.json'
                study._write(plan_path, plan)
                self.assertEqual(trace.check(root, plan_path), plan)
                plan_path.write_bytes(plan_path.read_bytes() + b' ')
                with self.assertRaisesRegex(ValueError, 'protocol'):
                    trace.check(root, plan_path)
                path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    list(trace.inventory(root))
            with patch.dict(trace.SOURCES, install(list(reversed(rows))), clear=True):
                with self.assertRaisesRegex(ValueError, 'order'):
                    list(trace.inventory(root))

    def test_complete_question_index(self):
        plan = study._read(trace.PATH)
        self.assertEqual(plan['program'], sha256(Path(trace.__file__).read_bytes()).hexdigest())
        self.assertEqual(plan['sources'], trace.SOURCES)
        self.assertEqual(Counter(q['suite'] for q in plan['questions']), {'crux': 800, 'execution': 479})
        self.assertEqual(len(set(q['id'] for q in plan['questions'])), 1279)
        for name, count in [('crux', 800), ('execution', 478)]:
            self.assertEqual(len({q['sha256'] for q in plan['questions'] if q['suite'] == name}), count)
        self.assertTrue(all(set(q) == {'id', 'suite', 'sha256'} for q in plan['questions']))

    @skipUnless(os.getenv('RIVET_TRACE_SOURCE'), 'needs both pinned releases')
    def test_original_files_reproduce_every_question_hash(self):
        self.assertEqual(trace.check(Path(os.environ['RIVET_TRACE_SOURCE'])), study._read(trace.PATH))
