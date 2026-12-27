"""Language-independent contrasts in user-provided input/output examples."""
from contextlib import redirect_stdout
from io import StringIO
import json
from unittest import TestCase
from unittest.mock import patch

from rivet import answer, cli
from tests.test_answer import Client, text


PAIRS = '''Examples of word combinations:
1. mil tor | two blue boats
2. mil sar | two blue lamps
3. son tor | three blue boats
4. son sil | three blue coats

Translate into the same language: three blue lamps'''


class InferenceTest(TestCase):
    def test_routes_by_evidence_not_by_occurrence_of_word(self):
        self.assertEqual(answer.choose_skill(PAIRS), 'infer-examples')
        self.assertEqual(answer.choose_skill(PAIRS, True), 'read-chart')
        self.assertEqual(answer.choose_skill(PAIRS + '\nA. mil\nB. son\nC. sar'), 'choose')
        self.assertEqual(answer.choose_skill(PAIRS + '\nWrite exactly 12 words.'), 'constrained-writing')
        self.assertNotEqual(answer.choose_skill('Translate one word.'), 'infer-examples')
        self.assertNotEqual(answer.choose_skill(PAIRS.replace('Translate', 'Copy')), 'infer-examples')

    def test_no_model_text_in_system_instructions_and_no_extra_request(self):
        source = PAIRS.replace('coats', 'SECRETWORD')
        client = Client(text('son sar'))
        result = answer.answer(source, client=client)
        self.assertEqual((result['skill'], result['answer']), ('infer-examples', 'son sar'))
        self.assertEqual(len(client.calls), 1)
        body = client.calls[0]
        self.assertEqual(body['input'][0]['content'][0]['text'], source)
        self.assertNotIn('SECRETWORD', body['instructions'])
        self.assertIn('1/2 (right)', body['instructions'])
        self.assertIn('1/3 (right)', body['instructions'])
        self.assertNotIn('tools', body)

    def test_three_different_examples_required_in_one_block(self):
        for rows in ['a | x\nb | y', 'a | x\na | x\nb | y', 'a | x\na | y\na | z',
                     'a | x | 2\nb | y | 3\nc | z | 8', 'a | x\nb | y\n...\nc | z',
                     'a | x\nb | y\nc | z\nnext:\nd | r\ne | s\nf | t',
                     'a | x\nb | y\nc | ' + 'z' * 480,
                     '\n'.join(f'{i} | x{i}' for i in range(97))]:
            with self.subTest(rows=rows[:60]):
                self.assertFalse(answer._paired_examples(rows + '\nDecode a new item.'))
        self.assertEqual(answer._contrast([]), '')
        self.assertEqual(answer._contrast(answer._paired_examples('a | x\nb | y\nc | z\nPredict.')), '')

    def test_induction_in_russian_and_unicode_with_fences_and_blockquotes(self):
        for sep in ['→', '=>', '->', '↔', '|']:
            prompt = f'Переведи новую фразу.\n- ö k {sep} да\n- ü k {sep} нет\n- ü m {sep} может быть'
            self.assertEqual(answer.choose_skill(prompt), 'infer-examples')
            self.assertIn('1/2 (left)', answer._contrast(answer._paired_examples(prompt)))
            for sample in ['~~~\n' + prompt + '\n~~~', '\n'.join('> ' + x for x in prompt.splitlines())]:
                client = Client(text('Справка'))
                result = answer.answer(sample + '\nSummarize.', client=client)
                self.assertNotEqual(result['skill'], 'infer-examples')

    def test_cli_explicit_skill(self):
        out = StringIO()
        with patch.object(answer, 'Client', return_value=Client(text('son sar'))), redirect_stdout(out):
            self.assertEqual(cli.main(['--answer', '--skill', 'infer-examples', '--json', PAIRS]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result['skill'], 'infer-examples')
        self.assertEqual(result['answer'], 'son sar')
