"""Offline checks for the pinned MathML reproducer and its static review boundary."""

import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

from tools import swe_check as check, swe_verified as adapter


ARCHIVE = adapter.ROOT / 'swe-input-01/base.tar.gz'
FILE = 'sympy/printing/mathml.py'
SUB = '<msub><mi>x</mi><mi>2</mi></msub>'
EXAMPLE = ('<mrow><msup><mrow><mfenced>{}</mfenced></mrow><mn>3</mn></msup>'
           '<mo>+</mo><mrow>{}<mo>&InvisibleTimes;</mo><mi>z</mi></mrow></mrow>')


class ObservationTests(unittest.TestCase):
    def test_visible_subscript_in_both_terms(self):
        for sub in (SUB, '<mrow>' + SUB + '</mrow>', SUB.replace('<mi>2</mi>', '<mn>2</mn>')):
            with self.subTest(sub=sub):
                self.assertTrue(check.example(EXAMPLE.format(sub, sub)))

    def test_missing_wrong_or_nested_operand_in_either_term_fails(self):
        for sub in ('', '<mi>x</mi>', '<mi>' + SUB + '</mi>', SUB.replace('2', '3')):
            with self.subTest(sub=sub):
                self.assertFalse(check.example(EXAMPLE.format(sub, SUB)))
                self.assertFalse(check.example(EXAMPLE.format(SUB, sub)))
        self.assertFalse(check.example(EXAMPLE.format(SUB, SUB).replace('>z<', '>y<')))
        self.assertFalse(check.example(EXAMPLE.format(SUB, SUB).replace('>3<', '>4<')))

    def test_one_bounded_record_for_the_exact_instance(self):
        row = dict(instance_id=adapter.SYM.instance_id, model_name_or_path='fixture', model_patch='abc')
        raw = json.dumps(row).encode()
        self.assertEqual(check.parse_prediction(raw + b'\n'), b'abc')
        for bad in (b'', b'{', raw + b'\n' + raw, raw.replace(b'15976', b'99999'),
                    raw.replace(b'"abc"', b'null'), raw.replace(b'abc', b''),
                    raw.replace(b'abc', b'x' * 70000), raw[:-1] + b',"model_patch":"d"}'):
            with self.subTest(length=len(bad)), self.assertRaises(adapter.Invalid):
                check.parse_prediction(bad)


@unittest.skipUnless(ARCHIVE.is_file(), 'pinned public input unavailable')
class StaticReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tarfile.open(ARCHIVE) as tar:
            cls.source = tar.extractfile(adapter._prefix(adapter.SYM) + '/' + FILE).read().decode()

    def test_direct_subscript_only_reports_partial_change_and_lost_style(self):
        after = self.source.replace('x.appendChild(msub)', 'return msub')
        result = check.review_source(self.source, after)
        self.assertEqual(result['wrappers']['msub'], 'direct')
        self.assertTrue(result['x2_outside_mi'])
        self.assertFalse(result['all_scripts_outside_mi'])
        self.assertFalse(result['bold_subscript_preserved'])
        self.assertTrue(result['plain_mi_preserved'])
        self.assertIn('test_presentation_symbol', result['legacy_conflicts'])

    def test_global_row_wrapper_breaks_plain_symbols(self):
        start = self.source.index("def _print_Symbol(self, sym, style='plain')")
        after = self.source[:start] + self.source[start:].replace(
            "x = self.dom.createElement('mi')", "x = self.dom.createElement('mrow')", 1)
        result = check.review_source(self.source, after)
        self.assertTrue(result['x2_outside_mi'])
        self.assertFalse(result['plain_mi_preserved'])

    def test_static_scope_rejects_unrelated_or_unrecognized_edits(self):
        for after in (self.source, self.source.replace('mml:mi', 'mml:mn', 1),
                      self.source.replace('x.appendChild(msub)', 'return another(msub)'),
                      self.source.replace('x.appendChild(msub)', 'return msup'),
                      self.source.replace('x.appendChild(msubsup)', 'return msubsup\n        extra()'),
                      self.source.replace('x.appendChild(msub)', 'return msub') + '\nextra = 1\n',
                      self.source.replace('x.appendChild(msub)', 'return (')):
            with self.assertRaises(adapter.Invalid):
                check.review_source(self.source, after)

    def test_conditional_row_only_after_split(self):
        header = "    def _print_Symbol(self, sym, style='plain'):\n"
        top, body = self.source.split(header)
        split = '        name, supers, subs = split_super_sub(sym.name)\n'
        change = body.replace("createElement('mi')", "createElement('mrow' if supers or subs else 'mi')", 1)
        result = check.review_source(self.source, top + header + split + change.replace(split, '', 1))
        self.assertTrue(result['all_scripts_outside_mi'])
        self.assertTrue(result['plain_mi_preserved'])
        self.assertTrue(result['bold_plain_preserved'])
        self.assertFalse(result['bold_subscript_preserved'])
        with self.assertRaises(adapter.Invalid):
            check.review_source(self.source, top + header + change)

    def test_script_bold_requires_styled_base_identifier(self):
        name = "        mname = self.dom.createElement('mi')\n"
        for wrapper, source in (
            ('mrow', self.source.replace(name, "        if subs or supers:\n"
                                               "            x = self.dom.createElement('mrow')\n"
                                               "            if style == 'bold':\n"
                                               "                x.setAttribute('mathvariant', 'bold')\n" + name)),
            ('direct', self.source.replace('x.appendChild(msub)', 'return msub')),
        ):
            styled = source.replace(name, name + "        if style == 'bold':\n"
                                                 "            mname.setAttribute('mathvariant', 'bold')\n")
            for candidate, expected in ((source, False), (styled, True)):
                with self.subTest(wrapper=wrapper, bold_base=expected):
                    review = check.review_source(self.source, candidate)
                    self.assertEqual(review['wrappers']['msub'], wrapper)
                    self.assertIs(review['bold_subscript_preserved'], expected)

    def early_source(self, *, keep_wrapper=False, condition='len(supers) == 0'):
        # Exercise the public API on a synthetic refactor of the pinned printer.
        header = "    def _print_Symbol(self, sym, style='plain'):\n"
        top, body = self.source.split(header)
        start = 0 if keep_wrapper else body.index('        def join(items):')
        helpers = body[start:body.index("        mname = self.dom.createElement('mi')")]
        rest = body.split('        return x\n', 1)[1]
        return top + header + helpers + f"""        mname = self.dom.createElement('mi')
        if style == 'bold':
            mname.setAttribute('mathvariant', 'bold')
        mname.appendChild(self.dom.createTextNode(name))
        if {condition}:
            if len(subs) == 0:
                return mname
            msub = self.dom.createElement('msub')
            msub.appendChild(mname)
            msub.appendChild(join(subs))
            return msub
        if len(subs) == 0:
            msup = self.dom.createElement('msup')
            msup.appendChild(mname)
            msup.appendChild(join(supers))
            return msup
        msubsup = self.dom.createElement('msubsup')
        msubsup.appendChild(mname)
        msubsup.appendChild(join(subs))
        msubsup.appendChild(join(supers))
        return msubsup
""" + rest

    def test_early_returns_preserve_styled_identifiers_with_or_without_unused_wrapper(self):
        for keep in (False, True):
            for condition in ('len(supers) == 0', 'not supers'):
                with self.subTest(keep=keep, condition=condition):
                    candidate = self.early_source(keep_wrapper=keep, condition=condition)
                    result = check.review_source(self.source, candidate)
                    self.assertEqual(result['wrappers'], dict(msub='direct', msup='direct', msubsup='direct'))
                    self.assertTrue(result['plain_mi_preserved'])
                    self.assertTrue(result['bold_plain_preserved'])
                    self.assertTrue(result['bold_subscript_preserved'])
                    self.assertTrue(result['all_scripts_outside_mi'])
                    self.assertEqual(result['legacy_conflicts'], ['test_presentation_symbol'])

    def test_early_returns_without_bold_style_report_a_mismatch(self):
        candidate = self.early_source(keep_wrapper=True).replace(
            "        if style == 'bold':\n            mname.setAttribute('mathvariant', 'bold')\n", '')
        result = check.review_source(self.source, candidate)
        self.assertFalse(result['bold_plain_preserved'])
        self.assertFalse(result['bold_subscript_preserved'])

    def test_early_returns_reject_fallthrough_extra_operations_and_wrong_scripts(self):
        header = "    def _print_Symbol(self, sym, style='plain'):\n"
        prefix, body = self.early_source().split(header)
        for old, new in (
            ('return mname', 'x = mname'),
            ('return msub\n', 'x = msub\n'),
            ('return msup\n', 'x = msup\n'),
            ('return msubsup', 'return msub'),
            ('return msub\n', 'return other(msub)\n'),
            ('msub.appendChild(join(subs))', 'msub.appendChild(join(supers))'),
            ('if len(supers) == 0:', 'if not supers or extra():'),
            ('if len(subs) == 0:', 'if not supers:'),
            ('return mname', 'extra(); return mname'),
            ('return msub\n', 'return msub\n        extra()\n'),
            ('return msup\n', 'return msup\n            extra()\n'),
            ('return msubsup', 'return msubsup; extra()'),
            ('def join(items):', 'def join(items):\n            extra()'),
        ):
            with self.subTest(change=new):
                self.assertIn(old, body)
                changed = body.replace(old, new, 1)
                if new.startswith('x = '):
                    # A final return x legitimizes assignments only in terminal branches.
                    changed = changed.replace('return msubsup', 'return msubsup\n        return x', 1)
                with self.assertRaises(adapter.Invalid):
                    check.review_source(self.source, prefix + header + changed)

    def test_reject_unknown_file_mode_and_second_diff_before_git(self):
        diff = self.make_diff()
        for bad in (diff.replace(b'mathml.py', b'other.py'), diff + diff,
                    diff.replace(b'100644', b'100755'), diff.replace(b'index ', b'bad ')):
            with self.assertRaises(adapter.Invalid):
                check.validate_format(bad)

    @classmethod
    def make_diff(cls):
        # Generate a synthetic Git diff from two blobs. Only the CLI needs a full checkout.
        new = cls.source.replace("        mname = self.dom.createElement('mi')",
                                 "        if subs or supers:\n"
                                 "            x = self.dom.createElement('mrow')\n"
                                 "        mname = self.dom.createElement('mi')\n"
                                 "        if style == 'bold':\n"
                                 "            mname.setAttribute('mathvariant', 'bold')")
        with tempfile.TemporaryDirectory(dir=adapter.ROOT) as tmp:
            home = Path(tmp)
            (home / 'src').mkdir()
            adapter._git(home, 'init', '-q', '--template=')

            def stage(text, path=FILE):
                blob = adapter._git(home, 'hash-object', '-w', '--stdin', data=text.encode())
                adapter._git(home, 'update-index', '--add', '--cacheinfo', '100644', blob.strip().decode(), path)

            # Match the pinned tree's Python diff driver for the @@ function context.
            stage('*.py diff=python\n', '.gitattributes')
            stage(cls.source)
            tree = adapter._git(home, 'write-tree').strip().decode()
            stage(new)
            return adapter._git(home, 'diff', '--cached', '--full-index', tree)

    @unittest.skipUnless((adapter.ROOT / '.venv-swe').is_dir(), 'optional local dependencies missing')
    def test_cli_checks_exact_original_on_verified_base_and_only_reviews_patch(self):
        row = dict(instance_id=adapter.SYM.instance_id, model_name_or_path='fixture',
                   model_patch=self.make_diff().decode())
        proc = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', 'tools.swe_check',
                               '--prediction', '-'], input=json.dumps(row).encode(),
                               cwd=adapter.ROOT, capture_output=True, timeout=240)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(proc.stdout)
        self.assertIsNone(report['official_score'])
        self.assertEqual(report['tree'], adapter.SYM.tree)
        base = report['base']
        self.assertEqual(base['mathml_tests'], {'passed': 39, 'total': 39, 'failed': {}})
        self.assertEqual(base['regression'], {'x2': False, 'x2*z+x2**3': False})
        self.assertEqual(base['controls'], {'x': True, 'x*z+x**3': True, 'bold_A': True, 'content_x2': True})
        self.assertEqual(base['observed']['x2*z+x2**3'].count('<mi><msub>'), 2)
        self.assertFalse(report['prediction']['executed'])
        self.assertEqual(report['status'], 'static_match')


if __name__ == '__main__':
    unittest.main()
