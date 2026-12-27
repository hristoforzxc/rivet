"""Budgeted arithmetic checks for substantial data supplied in the question."""
import json
from unittest import TestCase
from unittest.mock import patch

from rivet import answer, evidence
from tests.test_answer import Client, call, text


TABLE = 'Calculate the sum of units in the table.\n| Product | units |\n' + ''.join(
    f'| product {idx:02d} | {idx} |\n' for idx in range(1, 15))
SUM = '''rows = [x for x in question.splitlines() if x.startswith('|')][1:]
assert len(rows) == 14
print(sum(int(x.split('|')[2]) for x in rows))'''


class CalculationReview(TestCase):
    def test_computation_uses_original_data_without_the_earlier_claim(self):
        client = Client(text('blind guess'), call(SUM), text('105'))
        events = []
        result = answer.answer(TABLE, compute=True, limit=3, client=client, emit=events.append)
        self.assertEqual(result['answer'], '105')
        self.assertEqual(result['usage'], dict(calls=3, input_tokens=24, output_tokens=6, computations=1))
        self.assertEqual(events, [dict(kind='compute_review'), dict(kind='compute', ok=True)])
        first, review, final = client.calls
        self.assertEqual(first['input'], review['input'])
        self.assertIn('Check row widths', first['instructions'])
        self.assertIn('Independently', review['instructions'])
        self.assertNotIn('blind guess', str(client.calls))
        self.assertEqual(json.loads(final['input'][-1]['output']), dict(ok=True, output='105\n'))
        self.assertNotIn('tools', final)
        self.assertNotIn('Use compute', final['instructions'])

    def test_one_request_for_evidence_at_most_and_no_retry_after_a_real_check(self):
        for script, expected in [([text('101'), text('105')], 0), ([call(SUM), text('105')], 1)]:
            result = answer.answer(TABLE, compute=True, limit=10, client=Client(*script))
            self.assertEqual(result['usage']['calls'], 2)
            self.assertEqual(result['usage']['computations'], expected)
            self.assertEqual(result['answer'], '105')

    def test_format_deadline_refusal_and_permission_take_priority(self):
        client = Client(text('many'), text('105'))
        result = answer.answer(TABLE + '\nReturn only an integer.', compute=True, client=client)
        self.assertEqual(result['format_warnings'], [])
        self.assertNotIn('tools', client.calls[1])
        self.assertIn('conflicts', str(client.calls[1]))
        for options in (dict(limit=2), dict(seconds=40), dict(compute=False), dict(limit=1),
                        dict(image=b'\x89PNG\r\n\x1a\nimage'), dict(skill='constrained-writing')):
            client = Client(text('105'))
            answer.answer(TABLE, client=client, **{'compute': True, **options})
            self.assertEqual(len(client.calls), 1)
        client = Client(text('no', 'refusal'))
        self.assertEqual(answer.answer(TABLE, client=client, compute=True)['answer'], 'no')
        self.assertEqual(len(client.calls), 1)

    def test_no_tools_when_user_explicitly_forbids_them(self):
        for instruction in ('Compute without Python.', 'Do not use any tools.', 'No calculator.',
                            'Не используй инструменты.', 'Ответь без использования Python.',
                            'Реши без калькулятора.', 'Don’t run Python.', 'No execution.'):
            with self.subTest(request=instruction), patch.object(answer, '_compute', side_effect=AssertionError):
                client = Client(text('105'))
                answer.answer(TABLE + '\n' + instruction, client=client, compute=True)
                self.assertNotIn('tools', client.calls[0])
        for data in ('Explain “do not use tools” in French.', '> No calculator.',
                     '~~~\nНе используй Python.\n~~~', 'Explain Python without tooltips.'):
            self.assertFalse(evidence.execution_excluded(data), data)

    def test_focus_requires_both_structure_and_a_matching_task(self):
        verify = 'В какой строке ошибка?\n' + ''.join(f'Шаг {i}: взять ещё два билета.\n' for i in range(10))
        ordered = 'Infer the order.\n' + ' '.join(f'({i}) blue unit' for i in range(22))
        logic = 'Check which expression is true. ' + '(not (True or False)) and ' * 14 + 'True'
        coords = 'What is the length of the path? ' + ' '.join(f'{i}.00, -2.50' for i in range(28))
        for question, fragment in [(TABLE, 'row widths'), (verify, 'transition'), (ordered, 'pairwise'),
                                   (logic, 'precedence'), (coords, 'coordinate pairs')]:
            self.assertIn(fragment, answer._compute_focus(question))
        for question in ('What is the sum of 1 and 2?', 'Why would a person do this? ' * 55,
                         'What did the narrator mean? ' * 50, ordered.replace('order', 'tone'),
                         'List the names of the products.\n' + TABLE.partition('\n')[2],
                         'Summarize the evidence.\n~~~\n' + TABLE + '\n~~~'):
            client = Client(text('OK'))
            answer.answer(question, client=client, compute=True)
            self.assertNotIn('Use compute', client.calls[0]['instructions'])
