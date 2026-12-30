"""Exercise the model fallback through the public question route."""

from unittest import TestCase
from unittest.mock import patch

from rivet import answer, python_trace
from tests.test_answer import Client, text
from tests.test_python_trace import request


class TraceSkill(TestCase):
    def test_model_fallback_is_scoped_to_the_users_literal_request(self):
        # Sending a value into a suspended generator is outside the local language.
        task = request('def f(x):\n    def pieces(): yield x\n    return [pieces().send(None)]', 'f("7")')
        client = Client(text('~~~python\n["7"]\n~~~'))
        with patch('subprocess.Popen', side_effect=AssertionError('Never run the question')):
            result = answer.answer(task, local_first=True, client=client)
        self.assertEqual(answer.choose_skill(task), 'trace-python')
        self.assertEqual((result['answer'], result['skill']), ('["7"]', 'trace-python'))
        self.assertEqual(result['format_warnings'], [])
        self.assertEqual(result['usage']['calls'], 1)
        self.assertIn('Python literal', client.calls[0]['instructions'])
        self.assertNotIn('tools', client.calls[0])
        self.assertEqual(answer.choose_skill(task, True), 'read-chart')
        self.assertNotEqual(answer.choose_skill(task + '\nAlso explain.'), 'trace-python')

    def test_correct_shape_but_wrong_type_triggers_one_review(self):
        task = request('def f(s): return {"args": (s, True)}', 'f("7")', russian=True)
        client = Client(text("{'args': ('7', 1)}"), text("{'args': ('7', True)}"))
        result = answer.answer(task, client=client, compute=True, limit=4)
        self.assertEqual(result['answer'], "{'args': ('7', True)}")
        self.assertEqual(result['format_warnings'], [])
        self.assertEqual(result['usage']['calls'], 2)
        self.assertIn('type', client.calls[1]['input'][-1]['content'])
        client = Client(text('7'))
        result = answer.answer(request('def f(s): return str(s)', 'f(7)'), client=client, compute=True, limit=1)
        self.assertEqual(result['answer'], '7')  # Never silently substitute a different answer.
        self.assertTrue(result['format_warnings'])

    def test_order_of_sets_and_mappings_does_not_trigger_review(self):
        task = request('def f(x): return {"x": x, "seen": set(x)}', 'f([3,2,4])')
        client = Client(text("{'seen': {4, 2, 3}, 'x': [3,2,4]}"))
        result = answer.answer(task, compute=True, client=client)
        self.assertEqual(result['usage']['calls'], 1)
        self.assertFalse(result['format_warnings'])

    def test_only_one_literal_and_one_optional_wrapper(self):
        fence = chr(96) * 3
        for src in ("'7'", '7', '7.', 'None', 'set()', '{3, False}', '[1, (2,)]', 'b"x"', "'a#b'", '"a\\nb"'):
            for wrapped in (src, fence + 'python\r\n' + src + '\r\n' + fence):
                with self.subTest(value=wrapped):
                    self.assertEqual(python_trace.review_reply(wrapped, None), (src, []))
        for bad in ('', 'Result: 2', 'x', '1e500', '[[1e999]]', '1 or 2', '[3]*200', 'f(2)', '3 # answer',
                    '~~~python\n3\n~~~\n~~~python\n5\n~~~', '2\n3', '[1,'*2200 + '0' + ']'*2200, '2'*18000):
            with self.subTest(value=bad[:60]):
                raw, issues = python_trace.review_reply(bad, None)
                self.assertTrue(issues)
                self.assertEqual(raw, bad)

    def test_exhausted_parser_abstains_or_requests_repair(self):
        task = request('def f(n): return n', 'f(3)')
        with patch.object(python_trace.ast, 'parse', side_effect=MemoryError('Parser stack overflowed')):
            self.assertIsNone(python_trace.check(task))
        client = Client(text('[1,' * 2200 + '0' + ']' * 2200), text('3'))
        result = answer.answer(task, client=client, compute=False, limit=3)
        self.assertFalse(result['format_warnings'])
        self.assertEqual((result['answer'], result['usage']['calls']), ('3', 2))

    def test_explicit_skill_does_not_override_other_formats_or_refusals(self):
        other = 'Explain how two lists can share storage.'
        client = Client(text('Assignments preserve identity.'))
        result = answer.answer(other, skill='trace-python', client=client)
        self.assertEqual(result['format_warnings'], [])
        client = Client(text('No', kind='refusal'))
        task = request('def f(z): return z', 'f(1)')
        self.assertEqual(answer.answer(task, client=client)['answer'], 'No')
        self.assertEqual(len(client.calls), 1)

    def test_local_answer_still_makes_no_requests(self):
        for ru in (True, False):
            task = request('def f(k): return str(k)', 'f(7)', russian=ru)
            result = answer.answer(task, local_first=True, client=Client())
            self.assertEqual(result['answer'], "'7'")
            self.assertEqual(result['skill'], 'trace-python')
            self.assertEqual(result['usage']['calls'], 0)
