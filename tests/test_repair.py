import ast
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from rivet import calculation, repair


class ExampleRepairTests(unittest.TestCase):
    def test_doubled_cost_does_not_discard_computed_fee_at_a_coincidental_equality(self):
        src = 'def total(base, fee): return base + fee + (fee + 5) / 2'
        s = repair.suggest(src, 'assert total(20, 5) == 25')
        self.assertIsNotNone(s.source)
        independent = 'assert total(10, 9) == 17\nassert total(2, 1) == 5'
        self.assertEqual(repair.suggest(s.source, independent).status, 'passing')

    def test_slice_direction_bounds_and_open_end(self):
        for wrong, right in [('xs[b:a]', 'xs[a:b]'), ('xs[a:b]', 'xs[a:]'), ('xs[::2]', 'xs[::-2]')]:
            src = 'def section(xs, a, b): return ' + wrong
            cases = [('abcdefg', 2, 5), ('xyz', 1, 2), ('', 0, 0), ('rstuvwxyz', 0, 1)]
            expected = {'xs[a:b]': lambda x, a, b: x[a:b], 'xs[a:]': lambda x, a, b: x[a:],
                        'xs[::-2]': lambda x, a, b: x[::-2]}[right]
            checks = '\n'.join(f'assert section{args!r} == {expected(*args)!r}' for args in cases)
            proposal = repair.suggest(src, checks)
            self.assertIsNotNone(proposal.source, wrong)
            self.assertEqual(repair.suggest(proposal.source, checks).status, 'passing')

    def test_comparison_boundary_and_explicit_wrapper(self):
        source = 'def allowed(age):\n    return age > 18  # inclusive\n'
        examples = ('def check(candidate):\n'
                    '    assert candidate(18), "boundary"\n'
                    '    assert not candidate(17)\n'
                    '    assert candidate(19)\n'
                    'check(allowed)\n')
        suggestion = repair.suggest(source, examples)
        self.assertEqual(suggestion.status, 'suggested')
        self.assertEqual((suggestion.checked, suggestion.failed), (3, (2,)))
        self.assertEqual(suggestion.source, source.replace('> 18', '>= 18'))
        self.assertEqual(suggestion.line, 2)
        self.assertLessEqual(suggestion.tried, 512)
        self.assertEqual(suggestion, repair.suggest(source, examples))

    def test_no_positive_signal_means_no_patch(self):
        source = 'def double(x): return x * 2'
        for text, status in (('assert double(3)==6', 'passing'), ('', 'no_examples'),
                             ('assert True', 'no_examples'), ('assert True or double(1) == 4', 'unsupported'),
                             ('assert double(3)==7\nassert double(3)==9', 'no_match')):
            result = repair.suggest(source, text)
            self.assertEqual(result.status, status, text)
            self.assertIsNone(result.source)

    def test_preserves_nonascii_tabs_newlines_and_multiline_parentheses(self):
        source = ('# Чек\r\ndef разница(левый, правый):\r\n'
                  '\treturn (левый  # цена до скидки\r\n\t        + правый)\r\n')
        for method in ('guided', 'simple'):
            result = repair.suggest(source, 'assert разница(7, 4) == 3\nassert разница(2, 4)==-2', method=method)
            self.assertEqual(result.source, source.replace('+ правый', '- правый'))

    def test_range_endpoint_covers_empty_and_singleton(self):
        source = 'def indices(n):\n    return list(range(1, n))\n'
        tests = 'assert indices(4)==[1,2,3,4]\nassert indices(1)==[1]\nassert indices(0)==[]'
        result = repair.suggest(source, tests)
        self.assertEqual(result.status, 'suggested')
        self.assertIn('n + 1', result.source)
        self.assertEqual(repair.suggest(result.source, tests).status, 'passing')
        self.assertNotEqual(repair.suggest(source, tests, method='simple').status, 'suggested')

    def test_expressions_comments_and_signature_have_separate_boundaries(self):
        source = ('def distance(x: float, y: float=1.0) -> float:\n'
                  '    """Return the distance."""\n'
                  '    return x - y  # unsigned\n')
        tests = 'assert distance(1,5)==4\nassert distance(10)==9\nassert distance(2,2)==0'
        result = repair.suggest(source, tests)
        self.assertEqual(result.source, source.replace('x - y', 'abs(x - y)'))
        self.assertEqual((result.checked, result.failed), (3, (1,)))

    def test_scope_is_fresh_for_every_assert_and_every_candidate(self):
        source = 'def take(x, out=[]):\n    out.append(x-1)\n    return out'
        examples = 'assert take(1)==[2]\nassert take(5)==[6]'
        self.assertEqual(repair.suggest(source, examples).source, source.replace('x-1', 'x+1'))

    def test_bad_or_mixed_input_never_executes_or_silently_loses_a_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            note = Path(tmp, 'marker')
            unsafe = f'open({str(note)!r}, "w").write("data")'
            valid = 'def f(x): return x - 1'
            examples = 'assert f(1) == 2'
            for src, text in ((f'def f(x): return {unsafe}', examples),
                              ('import os\n' + valid, examples), (valid, examples + '\n' + unsafe),
                              (valid, examples + '\nassert g(3)'), (valid, examples + '\nassert ' + unsafe),
                              (valid, 'if True: assert f(1) == 2'), (valid, 'assert f(2).__class__ == int'),
                              (valid, 'def check(f):\n    assert f(1)==2\ncheck(g)'),
                              (valid, 'assert f(3)==1\nassert False'), ('def f(:', examples)):
                with self.subTest(src=src, text=text):
                    self.assertEqual(repair.suggest(src, text).status, 'unsupported')
            self.assertFalse(note.exists())

    def test_deadlines_and_outer_context_are_respected_and_restored(self):
        src, tests = 'def f(n): return n-1', 'assert f(5)==6'
        stop = threading.Event()
        stop.set()
        self.assertEqual(repair.suggest(src, tests, cancel=stop).status, 'timeout')
        self.assertEqual(repair.suggest(src, tests, seconds=0).status, 'timeout')
        with mock.patch.object(calculation, 'checkpoint', side_effect=TimeoutError):
            self.assertEqual(repair.suggest(src, tests).status, 'timeout')
        self.assertIsNone(calculation._limit.get())
        with self.assertRaises(ValueError):
            repair.suggest(src, tests, method='other')

    def test_reuses_filtered_input_not_the_expected_answer(self):
        src = 'def odds(seq):\n    out = [x for x in seq if x%2]\n    return seq'
        text = 'def test_odds():\n    assert odds([1,2,3])==[1,3]\n    assert odds([4,6])==[]'
        result = repair.suggest(src, text)
        self.assertEqual(result.source, src.replace('return seq', 'return out'))
        self.assertEqual(ast.dump(ast.parse(src).body[0].args), ast.dump(ast.parse(result.source).body[0].args))

    def test_bad_expressions_do_not_turn_into_evidence_by_guessing(self):
        examples = 'assert f(2) == 3'
        for body in ('input()', 'foo(x)', 'getattr(x, "real")', 'x.__class__', 'x + unknown'):
            with self.subTest(body=body):
                self.assertEqual(repair.suggest('def f(x): return ' + body, examples).status, 'unsupported')

    def test_missing_complement_and_fraction_denominator(self):
        examples = 'assert mean([4,6])==5\nassert mean([2,3,4])==3\nassert mean([3])==3'
        source = 'def mean(xs): return sum(x for x in xs) / 3'
        self.assertEqual(repair.suggest(source, examples).source, source.replace('/ 3', '/ len(xs)'))
        source = 'def ok(v): return v > 0\ndef reject(x): return ok(x)'
        tests = 'assert reject(0) is True\nassert reject(2) is False\nassert reject(-1) is True\nassert ok(5)'
        proposal = repair.suggest(source, tests)
        self.assertEqual(proposal.status, 'suggested')
        self.assertIn('not ok(x)', proposal.source)

    def test_sequence_index_from_loop_and_key_using_its_argument(self):
        source = ('def mismatches(a, b):\n    total = 0\n    for i in range(len(a)):\n'
                  '        if total != b[i]:\n            total += 1\n    return total')
        tests = ('assert mismatches([8,2],[8,2]) == 0\nassert mismatches([1,2],[1,4]) == 1\n'
                 'assert mismatches([5,3],[4,6]) == 2\nassert mismatches([],[]) == 0')
        self.assertEqual(repair.suggest(source, tests).source, source.replace('total !=', 'a[i] !='))
        source = 'def letters(xs): return sorted(xs, key=lambda c: xs.count("a"))'
        result = repair.suggest(source, 'assert letters(["aa","b","ta"])==["b","ta","aa"]\n'
                                       'assert letters(["b","a"])==["b","a"]')
        self.assertIn('c.count("a")', result.source)

    def test_guard_against_signature_and_annotation_edits(self):
        src = 'def f(x, cb=lambda n: n+1):\n    return cb(x)'
        tests = 'assert f(1)==0\nassert f(2)==1'
        result = repair.suggest(src, tests)
        if result.source is not None:
            self.assertEqual(result.source.splitlines()[0], src.splitlines()[0])

    def test_composing_root_then_round_then_power(self):
        source = 'def exact(n): return round(n ** (1/2)) == n'
        checks = 'assert exact(4)\nassert exact(9)\nassert not exact(5)\nassert not exact(8)\nassert exact(0)'
        patch = repair.suggest(source, checks)
        self.assertEqual(patch.status, 'suggested')
        self.assertEqual(repair.suggest(patch.source, 'assert exact(81)\nassert not exact(30)').status, 'passing')

    def test_unpack_order_and_limited_data_handlers(self):
        src = ('def ratio(text):\n    try:\n        divisor, dividend = text.split("/")\n'
               '        return int(dividend) // int(divisor)\n    except:\n        return None')
        checks = ('assert ratio("8/2") == 4\nassert ratio("18/3") == 6\n'
                  'assert ratio("2/0") is None\nassert ratio("oops") is None')
        proposal = repair.suggest(src, checks)
        self.assertEqual(proposal.source, src.replace('divisor, dividend', 'dividend, divisor'))
        self.assertEqual(proposal.failed, (1, 2, 3))
        for value in ('open(text)', 'list(range(2049))', 'unknown', 'text.__class__'):
            bad = 'def parse(text):\n    try: return ' + value + '\n    except: return None'
            self.assertEqual(repair.suggest(bad, 'assert parse("4") is None').status, 'unsupported')

    def test_range_streaming_only_allocates_inside_normal_bounds(self):
        src = ('def count(n):\n    total = 0\n    for i in range(n):\n'
               '        if i % 2 == 1: total += 1\n    return total')
        self.assertEqual(repair.suggest(src, 'assert count(10001)==5000').status, 'passing')
        for wrong in ('assert count(40000)==20000', 'assert count(10 ** 60)==0'):
            self.assertEqual(repair.suggest(src, wrong).status, 'unsupported')
        local = 'def g(range):\n    out=[]\n    for i in range(3): out.append(i)\n    return out'
        self.assertEqual(repair.suggest(local, 'assert g(9)==[0,1,2]').status, 'unsupported')
        self.assertEqual(repair.suggest('def f(n): return list(range(n))', 'assert f(9000) == []').status,
                         'unsupported')

    def test_loop_input_priority_and_unchanged_callback_signature(self):
        src = ('def positive(x): return x > 0\n'
               'def count(numbers):\n    ans=0\n    for number in numbers:\n'
               '        if positive(numbers): ans += 1\n    return ans')
        proposal = repair.suggest(src, 'assert count([2,-3,1]) == 2\nassert count([-2]) == 0')
        self.assertEqual(proposal.source, src.replace('positive(numbers)', 'positive(number)'))
        self.assertEqual(proposal.operation, 'loop-input')

    def test_repeated_guard_and_parity_keep_input_dependence(self):
        src = ('def bucket(n):\n    if n % 6 == 0: return "left"\n'
               '    elif n % 6 != 0: return "center"\n    else: return "right"')
        tests = ('assert bucket(6)=="left"\nassert bucket(5)=="center"\n'
                 'assert bucket(2)=="right"\nassert bucket(7)=="right"\nassert bucket(30)=="left"')
        result = repair.suggest(src, tests)
        self.assertEqual(result.source, src.replace('n % 6 != 0', 'n % 5 == 0'))
        src = 'def bounce(xs): return (-1) ** 3 * len(xs)'
        tests = 'assert bounce([])==1\nassert bounce([2])==-1\nassert bounce([1, 3])==1'
        result = repair.suggest(src, tests)
        self.assertEqual(result.operation, 'power-exponent')
        self.assertEqual(repair.suggest(result.source, 'assert bounce([1,2,3])==-1').status, 'passing')

    def test_scope_validation_rejects_invalid_unreached_code(self):
        invalid = ('break', 'continue', 'nonlocal missing', 'return f(x, x=2, x=4)')
        for stmt in invalid:
            with self.subTest(stmt=stmt):
                src = 'def f(x):\n    if False:\n        ' + stmt + '\n    return x+1'
                self.assertEqual(repair.suggest(src, 'assert f(1)==2').status, 'unsupported')

    def test_enclosing_edits_cannot_remove_a_signature_or_annotation(self):
        src = ('def f(x):\n    y: int = 10\n    assert x > 0\n'
               '    return x + (lambda n=1: n)()')
        protected = repair._contracts(ast.parse(src))
        checks = repair._examples('assert f(3)==4', {'f'})
        self.assertTrue(repair._passes(src, checks, protected))
        for old, new in ((' + (lambda n=1: n)()', ' + 1'), (': int', ': float'),
                         ('assert x > 0', 'pass'), ('f(x)', 'f(x=99)')):
            self.assertFalse(repair._passes(src.replace(old, new), checks, protected))
        for value in (float('nan'), float('inf'), None, True):
            with self.assertRaises(ValueError):
                repair.suggest(src, '', seconds=value)
