"""Verify the published microbenchmark without using timing thresholds in CI."""

from copy import deepcopy
import json
from unittest import TestCase

from rivet.python_trace import Trace
from tools import trace_profile as profile


class ProfileTests(TestCase):
    def test_published_summary_and_current_results(self):
        data = json.loads((profile.ROOT / 'benchmarks/016/trace-profile.json').read_bytes())
        summary = profile.summarize(data)
        self.assertEqual(set(summary), set(profile.CASES))
        self.assertEqual(data['rounds'], 10)
        for case in profile.CASES:
            program, expected = profile.program(case)
            self.assertEqual(Trace().run(program), expected)
        changed = deepcopy(data)
        changed['nanoseconds']['control'][profile.BEFORE].pop()
        with self.assertRaises(ValueError):
            profile.summarize(changed)
        changed = deepcopy(data)
        changed['median_speedup']['read'] += 1
        with self.assertRaises(ValueError):
            profile.summarize(changed)
        changed = deepcopy(data)
        changed['cases']['read'] = 'edited'
        with self.assertRaises(ValueError):
            profile.summarize(changed)
