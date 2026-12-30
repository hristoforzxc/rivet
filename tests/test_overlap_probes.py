"""Probe periodic inputs only after a separate reference validates the domain."""
from pathlib import Path
import tempfile
import unittest

from rivet import agent, evidence, reference, scaling
from rivet.workspace import Workspace
from test_scaling import SOURCE, TASK


PROMPT = TASK + '''
Examples:
locate("abcd", "bc") == [1]
locate("ababa", "bb") == []
'''
REF = '''
def reference(text, needle):
    return [i for i in range(len(text)) if text.startswith(needle, i)]

def cases():
    yield ('cabd', 'ca')
'''
DOMAIN = '''
def valid_case(text, needle):
    return 1 <= len(needle) <= len(text) <= 16 and set(text + needle) <= set('abcd')
'''


class OverlapCases(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace(Path(self.enterContext(tempfile.TemporaryDirectory())))
        self.subject = evidence.collect(PROMPT, agent._requested_api(self.ws, PROMPT))
        self.assertTrue(reference.eligible(self.subject, PROMPT))

    def test_discover_overlaps_even_when_all_handwritten_examples_are_disjoint(self):
        original = reference.predict(self.subject, REF, 3)
        extended = reference.predict(self.subject, REF + DOMAIN, 3)
        self.assertEqual(extended.cases[:len(original.cases)], original.cases)
        self.assertLessEqual(len(extended.cases), 96)
        self.assertTrue(any(len(expected) >= 3 and len(args[1]) > 1 for args, _, expected in extended.cases))
        self.assertTrue(any(len(set(args[1])) > 1 and len(expected) >= 2
                            and expected[1] - expected[0] < len(args[1]) for args, _, expected in extended.cases))
        self.ws.write('scan.py', SOURCE.replace('i + 1', 'i + len(needle)'))
        for trial in (self.subject, original):
            self.assertFalse(trial.run(self.ws, 3, observe=True)['mismatches'])
        self.assertTrue(extended.run(self.ws, 3, observe=True)['mismatches'])
        self.ws.write('scan.py', SOURCE)
        self.assertFalse(extended.run(self.ws, 3, observe=True)['mismatches'])

    def test_no_expansion_past_domain_or_without_authorization(self):
        original = reference.predict(self.subject, REF, 3)
        self.assertEqual(len(original.cases), 1)
        for validator in ('False', 'len(text) <= 5 and len(needle) == 2'):
            trial = reference.predict(self.subject, REF + DOMAIN.rstrip() + ' and ' + validator, 3)
            for (data, needle), _, _ in trial.cases:
                self.assertLessEqual(len(data), 5)
                self.assertEqual(len(needle), 2)

    def test_counted_stdin_proposals_include_periodic_pairs_and_near_misses(self):
        from rivet import streams
        for prefix in ('', '4 2\n', '1\n4 2\n'):
            seed = prefix + 'cabd\nca\n'
            proposed = streams._proposals([seed], [seed])
            self.assertLessEqual(len(proposed), 64)
            periodic = []
            for item in proposed:
                lines = item.splitlines()
                if len(lines) != len(seed.splitlines()):
                    continue
                text, needle = lines[-2:]
                if len(needle) < 2 or len(text) < 4 or not text.isalpha() or not needle.isalpha():
                    continue
                starts = [i for i in range(len(text)) if text.startswith(needle, i)]
                if len(starts) > 1 and starts[1] - starts[0] < len(needle):
                    periodic.append(item)
                    if prefix:
                        self.assertEqual(lines[-3], f'{len(text)} {len(needle)}')
                    if prefix.startswith('1'):
                        self.assertEqual(lines[0], '1')
            self.assertTrue(periodic)

    def test_unequal_and_equal_pairs_preserve_shape_alphabet_and_prior_proposals(self):
        from rivet import streams
        from itertools import zip_longest

        for words in ('abba ba', 'aa a', 'жжя ж'):
            left, right = words.split()
            seed = f'1\n{len(left)}\t{len(right)}\n{words}\n'
            pairs = list(streams._strings(seed))
            self.assertTrue(pairs)
            self.assertEqual(len(pairs), len(set(pairs)))
            for candidate in pairs:
                count, lengths, row = candidate.splitlines()
                self.assertEqual(count, '1')
                self.assertEqual([int(x) for x in lengths.split()], list(map(len, row.split())))
                self.assertTrue(set(row) <= set(words))
            self.assertEqual(list(streams._strings(seed.replace('1\n', '2\n', 1))), [])
        for bad in ('', 'a', 'ab cd ef', '8 2\nabc\na', 'a' * 33 + ' b', 'a !', '1\n1 1\nq\nx\ny'):
            self.assertEqual(list(streams._strings(bad)), [])
        for numeric in ('2 1\n1 2\n', '3 5 5 2\n', '1\n2 2\n4 3\n2 1\n'):
            former = zip_longest(streams._resized(numeric), streams._edge_lists(numeric),
                                 streams._numeric_edits(numeric))
            self.assertEqual(list(streams._alternatives(numeric)), [v for row in former for v in row if v])

    def test_scale_warning_explains_a_concrete_family_without_claiming_a_timeout(self):
        for change in ('find', 'index'):
            hint, = scaling.questions(SOURCE.replace('find', change))
            self.assertIn('m+1', hint['question'])
            self.assertIn('overlapping', hint['question'])
            self.assertIn('prefix', hint['question'])
            self.assertEqual(hint['line'], 6)
        for advance in ('i + len(needle)', 'i + 2', 'other + 1'):
            hint, = scaling.questions(SOURCE.replace('i + 1', advance))
            self.assertNotIn('m+1', hint['question'])
        self.assertFalse(scaling.questions('x = s.find(p, x + 1)'))
