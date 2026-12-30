"""Small, deterministic text operations on independently generated strings."""

from random import Random
import re
from unittest import TestCase
from unittest.mock import patch

from tests.test_trace_collections import trace


class Patterns(TestCase):
    def test_capture_values_and_offsets(self):
        code = r'''import re
pattern = re.compile(r'([a-z]+)-(\d\d)')
m = pattern.search(a)
if not m:
    return None
return (m.group(), m.groups(), m.group(2,1), m[1], m.start(), m.end(1), m.span(2))'''
        self.assertEqual(trace(code, 'xx, green-39.'), repr(('green-39', ('green', '39'), ('39','green'),
                                                           'green', 4, 9, (10, 12))))
        self.assertEqual(trace(code, 'green-3'), 'None')
        self.assertEqual(trace(r'''from re import match, fullmatch
return match(r'\w+', a) is not None, bool(fullmatch(r'\w+', a))''', 'été est'), '(True, False)')
        self.assertEqual(trace(r'''import re as rx
return rx.search(r'(.)(.)', a).group(1)''', '🐦x'), repr('🐦'))

    def test_tokenize_and_replace_in_one_pass(self):
        code = r'''import re as text
words = text.compile(r'\w+')
return (words.findall(a), text.split(r'[,; ]+',a,maxsplit=3), text.subn(r'\d+', '#', a),
        text.sub(r'([A-Z])', r'[\1]', a, 1), text.escape(a))'''
        rng = Random(91336)
        for i in range(165):
            s = ''.join(rng.choices('οοßtr0a73  \nё,;ABÍt.??', k=i % 70))
            expected = (re.findall(r'\w+', s), re.split(r'[,; ]+', s, maxsplit=3), re.subn(r'\d+', '#', s),
                        re.sub(r'([A-Z])', r'[\1]', s, 1), re.escape(s))
            self.assertEqual(trace(code, s), repr(expected))

    def test_literals_fixed_width_and_zero_width(self):
        for pattern in (r'\b', r'[a-z]{2}', r'(\d+)', r'\s*', r'[,;]', r'\W', r'\.', r'[A-Z]|[a-z]',
                        r'^.', r'\S+$', r'[^.]+', r'(..)(.)', r'[\[\]]', r'\d{1,3}', r'\w+?', ''):
            s = 'Ab.w[ö]22  154328 | abc; ; '\
                '⊆\n'
            body = f'import re\np = {pattern!r}\nreturn re.findall(p,a), re.split(p,a), re.sub(p,"~",a)'
            with self.subTest(pattern=pattern):
                self.assertEqual(trace(body, s), repr((re.findall(pattern, s), re.split(pattern, s), re.sub(pattern,'~',s))))

    def test_no_host_imports_patterns_with_excess_work_or_unsupported_features(self):
        for pattern in (r'(ab)+', r'[a-z]*\d*', r'(?i)abc', r'(?=X)', r'(.)\1', r'a{100000}',
                        r'[', r'abc)', r'(?P<x>z)', 'a'*240, r'(?:x)', '[a' + ']' * 200):
            code = f'import re\ntry: return re.findall({pattern!r}, a)\nexcept ValueError: return 5'
            with self.subTest(pattern=pattern):
                self.assertIsNone(trace(code, 'a'*800))
        for expr in ('re.purge()', 're.compile("x").flags', 're.match("x", a).string', 're.match("x", a)',
                     're.sub(".", "t"*500, a)', 're.findall(".", "a" * 6000)', 're.split("x", a, flags=7)',
                     're.search("x", a, 1)', 're.findall(b".", b"x")', 're.findall(".*", 5)',
                     're.compile("abc").search(a, -1)', 're.sub(".", lambda m: 42, a)',
                     're.compile("x").sub("y", a, count=4, junk=2)'):
            with self.subTest(expr=expr):
                self.assertIsNone(trace('import re\nreturn ' + expr, 'x' * 100))
        with (patch('subprocess.Popen', side_effect=AssertionError('subprocess')),
              patch('socket.socket.connect', side_effect=AssertionError('socket'))):
            self.assertEqual(trace(r'''import re
return re.findall(r'[A-Za-z]+',a)''', 'hi, Ted'), "['hi', 'Ted']")
