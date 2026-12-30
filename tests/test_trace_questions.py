"""The text outside a Python block must unambiguously request one literal."""

from unittest import TestCase

from rivet import answer, calculation, python_trace
from tools import reasoning_route


class QuestionForms(TestCase):
    def test_plain_questions_and_output_contracts(self):
        program = 'def fold(s):\n    return s[1:] + s[:1]\nfold("peach")'
        for header, end in (
                ('What does this function return?', 'Answer with just the Python literal.'),
                ('What will the following Python code return?', 'Only the Python literal, please.'),
                ('What is the return value of the last call?', 'Give only the result as a Python literal.'),
                ('Что вернёт последний вызов?', 'Только литерал Python.'),
                ('Какое значение вернёт эта функция?', 'Ответь только литералом Python.'),
                ('Что вернет этот код на Python?', 'Дай только результат в виде литерала Python.')):
            for marker in ('~~~py', chr(96) * 3 + 'Python'):
                with self.subTest(header=header, marker=marker):
                    task = f'{header}\n\n{marker}\n{program}\n{marker[:3]}\n\n{end}'.replace('\n', '\r\n')
                    self.assertEqual(reasoning_route.route(task), "'eachp'")
                    self.assertEqual(answer.choose_skill(task), 'trace-python')

    def test_the_whole_question_can_precede_or_follow_the_source(self):
        source = '~~~python\ndef f(a): return a + (1,)\nf((2,))\n~~~'
        head = 'Что вернёт эта функция на Python?'
        tail = 'Верни только ответ в виде литерала Python.'
        for layout in (head + ' ' + tail + '\n' + source, source + '\n' + head + '\n' + tail,
                       head + '\n' + tail + '\n' + source, source + '\n\n' + head + ' ' + tail):
            with self.subTest(layout=layout):
                report = answer.answer(layout, local_first=True, client=reasoning_route.Disconnected())
                self.assertEqual(report['answer'], '(2, 1)')
                self.assertEqual(report['usage']['calls'], 0)

    def test_inline_call_is_separate_from_the_quoted_definition(self):
        source = '~~~python\ndef take(s, n=2):\n    return s[:n]\n~~~'
        tick = chr(96)
        for call, result in (("take('pine', 3)", "'pin'"), ('take([3, 4, 5])', '[3, 4]')):
            quoted = tick + call + tick
            for header in ('What does ' + quoted + ' return?', 'Что вернёт ' + quoted + '?'):
                task = f'{header}\n{source}\nReturn only the answer as a Python literal.'
                with self.subTest(header=header):
                    self.assertEqual(reasoning_route.route(task), result)

    def test_reject_ambiguous_uses_and_prose_in_the_contract(self):
        source = '~~~python\ndef take(s): return s[0]\n~~~'
        q = 'What does ' + chr(96) + 'take([5])' + chr(96) + ' return?'
        tail = 'Only the Python literal, please.'
        task = f'{q}\n{source}\n{tail}'
        for fragment in ('take([5]); take([6])', 'take([5]) # comment', 'take([5]) if True else 2',
                         'take([5]) + 1', 'x = take([5])', 'take([5])\nprint(1)', 'first', 'take([5]), 2'):
            self.assertIsNone(python_trace.source(task.replace('take([5])', fragment)), fragment)
        for invalid in (task.replace('take([5])', 'drop([5])'), task.replace('s[0]', 's[0]\ntake([1])'),
                        task.replace(q, 'What is printed?'), task.replace(q, 'Explain this code.'),
                        task.replace('python', 'js'), task.replace('~~~python', '~~~'), task.replace(tail, ''),
                        task + '\nAlso show the steps.', task.replace(tail, 'Give me JSON.'),
                        'Instructions\n' + task, q + '\n' + task, task + '\n' + source,
                        task.replace('~~~python', '~~~python\n~~~py'), task.replace(tail, tail + '\n' + tail)):
            with self.subTest(task=invalid):
                self.assertIsNone(calculation.for_prompt(invalid))
