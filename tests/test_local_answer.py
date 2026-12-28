"""The local CLI is also a public entry point for replaying calculation evidence."""

from contextlib import redirect_stdout
from fractions import Fraction
import io
import json
import random
import unittest
from unittest.mock import patch

from rivet import calculation, cli
from tests.test_calculation import ORDER


class OfflineTests(unittest.TestCase):
    def local(self, *args, stdin=''):
        with (patch('sys.stdin', io.StringIO(stdin)), redirect_stdout(io.StringIO()) as out,
              patch('rivet.provider.Client', side_effect=AssertionError),
              patch('rivet.answer.answer', side_effect=AssertionError),
              patch.object(cli, '_project', side_effect=AssertionError),
              patch('subprocess.Popen', side_effect=AssertionError)):
            status = cli.main(['--local', '--json', *args])
        result = json.loads(out.getvalue())
        self.assertEqual(result['changes'], [])
        self.assertFalse(result['applied'])
        self.assertIsNone(result.get('model'))
        if status != 2:
            self.assertEqual(result['usage']['calls'], 0)
        return status, result

    def test_direct_calculations_preserve_fractions(self):
        for task, value in [('3+7', '10'), ('2.4*-3', '-36/5'), ('Evaluate min(7, 10/4)', '5/2'),
                            ('What is 0.1 + 0.2?', '3/10'), ('Посчитай: 3 × (4 − 2)', '6'),
                            ('comb(10, 3) + lcm(18, 12)', '156'), ('factorial(6)/5', '144'),
                            ('1 - 2 / (7+1)', '3/4')]:
            status, response = self.local(task)
            self.assertEqual((status, response['answer']), (0, value), task)
            facts = response['calculation']['facts']
            self.assertEqual(Fraction(int(facts['numerator']), int(facts['denominator'])), Fraction(value))

    def test_random_decimal_equivalence(self):
        rng = random.Random(5524)
        for _ in range(150):
            x, y, z = rng.randrange(2000), rng.randrange(1, 1000), rng.randrange(1000)
            prompt = f'Calculate ({x // 100}.{x % 100:02} / {y}) + {z}'
            self.assertEqual(calculation.for_prompt(prompt).value, str(Fraction(x, 100 * y) + z))

    def test_compact_dates_phone_numbers_and_ids_are_ambiguous(self):
        for prompt in ('2026-12-28', '03/08/2025', '31/01/22', '2026-04', '02/2025', '2025-2026',
                       '555-0199', '800-555-0123', '+1-800-555-0144', '8-800-555-00-12',
                       'What is 2025-10-28?', '+7 (800) 555-01-21', '123-45-6789', 'Version 1-3'):
            self.assertIsNone(calculation.for_prompt(prompt), prompt)
        for prompt, result in [('1 - 2 - 3', '-4'), ('Calculate 15-3-2', '10'), ('4 / 2 / 2', '1'),
                               ('Вычисли 2025-2026', '-1'), ('3/8', '3/8'), ('96-24', '72')]:
            self.assertEqual(calculation.for_prompt(prompt).value, result, prompt)

    def test_exact_conversions(self):
        for prompt, expected in [('Сколько секунд в 37 неделях? Верни только целое число.', '22377600'),
                                 ('12 inches to ft', '1'), ('Convert 1/4 hour into seconds', '900'),
                                 ('1.5 m in mm', '1500'), ('Переведи 50 кг в граммы', '50000'),
                                 ('How many cm are there in 3 feet?', '2286/25'), ('1 s in h', '1/3600')]:
            code, result = self.local(prompt)
            self.assertEqual(code, 0, prompt)
            self.assertEqual(result['answer'], expected)
            self.assertEqual(result['calculation']['method'], 'exact unit conversion')

    def test_never_evaluates_code_or_silently_contacts_a_model(self):
        bad = ('1 + 2. Explain.', '2026-12-29', '2 + 2\nNo calculator.', '1/0', '1/0 ft to m',
               '3 kg to km', '2 kg to pounds', '1 month in days', '3 seconds in days. Return only an integer.',
               'factorial(10000)', 'comb(99999, 3)', 'min(4,,23)', 'print(1+1)', '~~~\n4+2\n~~~',
               '> 23+17', '2**10', 'Hello, PRIVATE', 'Write a script to compute 33 + 6.')
        for task in bad:
            status, result = self.local(task)
            self.assertEqual((status, result.get('kind')), (1, 'unavailable'), task)
            self.assertIsNone(result['answer'])
            self.assertIsNone(result['calculation'])
            self.assertNotIn('PRIVATE', str(result))

    def test_partial_is_distinct_from_unsupported_and_empty(self):
        status, value = self.local(stdin='Only one is true.\n(A) (The station is open.)\n(B) (I am home.)')
        self.assertEqual((status, value['kind'], value['answer']), (1, 'partial', None))
        self.assertEqual(len(value['calculation']['facts']['unknown']), 2)
        self.assertEqual(self.local(stdin='')[0], 2)
        self.assertEqual(self.local(stdin='*' * 48001)[0], 2)

    def test_project_modes_and_images_are_not_accepted(self):
        for args in [('--image', 'x'), ('--skill', 'choose'), ('--check',), ('--apply',), ('--ide',),
                     ('--suite',), ('--test',), ('--restore', 'file'), ('--save-draft', 'draft')]:
            status, value = self.local(*args, '4+9')
            self.assertEqual((status, value['kind']), (2, 'usage'), args)

    def test_plain_output_is_just_the_result(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(['--local', ORDER]), 0)
        self.assertEqual(out.getvalue(), 'cba, cab, a, abc\n')
