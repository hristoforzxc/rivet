"""Properties of rule search, independent of external data or a provider."""

import itertools
import random
import unittest
from unittest.mock import patch

from rivet import rewrites
from rivet.rewrites import Rule, apply, learn


class RewriteTests(unittest.TestCase):
    def test_neighbours_are_from_step_start_and_never_cross_words(self):
        self.assertEqual(apply('aaaaa', [Rule('a', 'b', 'a', 'a')]), 'abbba')
        self.assertEqual(apply('abbbc', [Rule('b', ''), Rule('a', 'q', '', 'c')]), 'qc')
        self.assertEqual(apply('xy', [Rule('y', 'z', 'x'), Rule('z', 'e')]), 'xe')
        self.assertEqual(apply('aaa', [Rule('a', 'q', '', 'vowels')], {'vowels': 'ae'}), 'qqa')
        self.assertEqual(apply('ae', [Rule('a', 'x', 'vowels')], {'vowels': 'ae'}), 'ae')

    def test_mask_interpreter_vs_plain_strings_at_every_step(self):
        rng = random.Random(337)
        groups = {'letters': 'āβδε', 'narrow': 'βδ', 'other': 'x2'}
        symbols = 'āβδεx2'
        inputs = {''.join(rng.choices(symbols, k=rng.randrange(1, 17))) for _ in range(150)}
        inputs.update(['ā', 'x', 'xβββā', 'δδδδ', 'εβ' * 12])
        pairs = [(x, x) for x in sorted(inputs)]
        c = rewrites._Corpus(pairs, dict(pairs), groups)
        state = c.initial
        current = [a for a, _ in pairs]
        choices = list(groups) + list(symbols) + ['']*4
        candidates = [Rule('β', ''), Rule('x', 'ε', '', 'ā'), Rule('δ', ''), Rule('ε', 'δ', 'letters')]
        candidates += [Rule(rng.choice(symbols), rng.choice(symbols + '  ').strip(), rng.choice(choices),
                            rng.choice(choices)) for _ in range(100)]
        for rule in candidates:
            state = c.replay([rule], state)
            current = [apply(x, [rule], groups) for x in current]
            self.assertEqual([''.join(x) for x in c.split(state)], current, rule)
            self.assertEqual(sum(state[k] for k in c.symbols), c.full)
            for group, chars in groups.items():
                self.assertEqual(state[group], sum(state[k] for k in chars))

    def test_unseen_inputs_class_switches_deletion_and_overlapping_rules(self):
        groups = {'V': 'ae', 'C': 'bcdt'}
        words = [''.join(chars) for chars in itertools.product('abcdet', repeat=3)]
        random.Random(44).shuffle(words)
        for program in [
            [Rule('a', 'b'), Rule('b', 'c')],
            [Rule('a', 'e', 'C', 'C')],
            [Rule('b', '', 'V'), Rule('a', 'e', '', 'c')],
            [Rule('b', 'd', 'V', 'V'), Rule('b', 't'), Rule('a', 'e', 'C')],
            [Rule('e', '', 'C', 'C'), Rule('c', 't', 'b'), Rule('t', 'a', '', 'd')],
        ]:
            with self.subTest(program=program):
                pairs = [(word, apply(word, program, groups)) for word in words]
                fit = learn(pairs[:165], groups)
                self.assertEqual((fit.exact, fit.total, fit.limited, fit.mismatches), (165, 165, False, ()))
                self.assertEqual(fit, learn(list(reversed(pairs[:165])), groups))
                self.assertLessEqual(len(fit.rules), len(program))
                for a, b in pairs[165:]:
                    self.assertEqual(apply(a, fit.rules, groups), b)

    def test_literal_neighbour_when_no_alphabet_was_declared(self):
        data = [(s, s.replace('βx', 'βq')) for s in map(''.join, itertools.product('βxyz', repeat=4))]
        fit = learn(data)
        self.assertEqual(fit.exact, len(data))
        self.assertEqual(apply('xβxβxx', fit.rules), 'xβqβqx')

    def test_identity_all_deletions_and_duplicate_examples(self):
        same = [('a', 'a'), ('b', 'b'), ('c', 'c'), ('b', 'b')]
        fitted = learn(same)
        self.assertEqual((fitted.rules, fitted.total, fitted.exact), ((), 3, 3))
        removed = learn([('ab', ''), ('ba', ''), ('baba', ''), ('aa', '')])
        self.assertEqual(removed.exact, 4)
        self.assertEqual(apply('aabaa', removed.rules), '')

    def test_time_and_cancellation_report_actual_partial_fit(self):
        pairs = [('a'*i, 'b'*i) for i in range(1, 12)] + [('b', 'b')]
        with patch.object(rewrites, 'monotonic', side_effect=[100., 101.]):
            fit = learn(pairs, seconds=.1)
        self.assertEqual(fit, learn(pairs, cancelled=lambda: True))
        self.assertEqual((fit.rules, fit.limited, fit.exact, fit.total), ((), True, 1, len(pairs)))
        self.assertEqual(len(fit.mismatches), 6)
        for a, expected, observed in fit.mismatches:
            self.assertEqual(apply(a, fit.rules), observed)
            self.assertNotEqual(expected, observed)

    def test_cannot_certify_unrepresentable_interactions(self):
        pairs = [('a'*n, 'a'*(n-1)+'x' if n % 2 else 'a'*n) for n in range(1, 18)]
        fit = learn(pairs)
        self.assertLess(fit.exact, len(pairs))
        self.assertEqual(fit.exact, sum(apply(a, fit.rules) == b for a, b in pairs))

    def test_limits_ambiguous_and_unsupported_pairs(self):
        base = [('a', 'a'), ('b', 'b'), ('c', 'c')]
        for extra in [[('a', 'x')], [('q', 'qq')], [('', '')], [('a\n', 'b')], [('a'*49, 'b')],
                      [[None, 0]], ['aa'], [('aa', 'b', 'c')], [('f', '')]*2048,
                      [(chr(ord('a') + i), 'q') for i in range(51)]]:
            with self.subTest(first=extra[0]), self.assertRaises(ValueError):
                learn(base + extra)
        for groups in [{'a': 'a'}, {'': 'ab'}, {'letters': ''}, {'X': 4}, {'letters': 'a'*129}, ['a']]:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                learn(base, groups)
        for seconds in [0, -1, True, '1', float('nan'), float('inf'), 180]:
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                learn(base, seconds=seconds)
        with self.assertRaises(ValueError):
            learn(base[:2])
