"""Character boundaries, incomplete paradigms and ambiguity in language examples."""

import json
import random
from unittest import TestCase

from rivet import analogies, answer, calculation
from tests.test_answer import Client, text
from tests.test_infer_examples import PAIRS


class LanguageExamples(TestCase):
    def test_graphemes_and_repeated_anchors(self):
        self.assertEqual(analogies._units('a\u0304ö\u0303'), ('a\u0304', 'ö\u0303'))
        self.assertEqual(analogies._transfer('ra\u0304', 're', 'ta\u0304'), 'te')
        self.assertEqual(analogies._transfer('mañana', 'remañana', 'día'), 'redía')
        self.assertIsNone(analogies._transfer('cat', 'cut', 'banana'))
        self.assertIsNone(analogies._transfer('abc', 'xyz', 'axc'))
        self.assertIsNone(analogies._transfer('abc', 'abdc', 'efg'))

    def test_either_column_can_be_the_source(self):
        original = analogies.translate(PAIRS)
        target = original.facts['hypotheses'][0]
        self.assertEqual(target['source_column'], 2)
        self.assertEqual(target['candidate'], 'son sar')
        self.assertEqual(target['support'], 1)
        self.assertIsNone(original.value)
        reverse = analogies.translate(PAIRS.replace('three blue lamps', 'son sar'))
        self.assertEqual(reverse.facts['hypotheses'][0]['source_column'], 1)
        self.assertEqual(reverse.facts['hypotheses'][0]['candidate'], 'three blue lamps')

    def test_compositional_analogies_preserve_unknown_vocabulary(self):
        rng = random.Random(474)
        for n in range(40):
            left, right = rng.sample(['so', 'tü', 'bī', 'ša', 'o\u0304', 'ʔa'], 2)
            a, b = rng.sample(['ka', 'per', 'la', 'zo', 'te'], 2)
            rows = [('big car', left + a), ('big house', left + b), ('new car', right + a)]
            rng.shuffle(rows)
            with self.subTest(n=n):
                self.assertEqual(set(analogies._propose(rows, 'new house')), {right + b})

    def test_no_contrast_for_duplicate_source_unpaired_lists_or_other_questions(self):
        self.assertFalse(analogies._propose([('big car', 'ca'), ('big car', 'da'), ('small car', 'ci')], 'new car'))
        self.assertIsNone(analogies.translate(PAIRS + '\nTranslate again: boats'))
        self.assertIsNone(analogies.translate(PAIRS + '\nExplain the rule in Russian.'))
        self.assertIsNone(analogies.translate('In arbitrary order:\n' + PAIRS))
        self.assertFalse(analogies._propose([('one two', 'xy'), ('one three', 'xz')], 'one two'))

    def test_spans_must_be_exclusive_and_not_unique_to_one_example(self):
        entries = [('I go', 'kant'), ('I sleep', 'katu'), ('you sleep', 'bitu'), ('he goes', 'zan')]
        self.assertEqual(analogies._anchors(entries, 'I go'), [{'token': 'i', 'shared_span': 'ka', 'rows': [1, 2]}])
        self.assertFalse(analogies._anchors([*entries, ('you eat', 'nuka')], 'I go'))

    def test_masked_table_uses_the_target_column_and_skips_glosses(self):
        task = ('word | plural | translation\ntora | toran | bowl\nkila | kilan | pen\n'
                'tori | (7) | pencil\nFind the masked cell (7).')
        result = calculation.inspect(task)
        self.assertIsNone(result.value)
        self.assertEqual(result.facts['column'], 2)
        self.assertEqual(result.facts['row_including_header'], 4)
        self.assertEqual([row['pair'] for row in result.facts['similar_rows']], [['tora', 'toran']])
        self.assertIsNone(calculation.inspect(task.replace('toran', '(7)')))
        self.assertIsNone(calculation.inspect(task.replace('kilan | pen', 'kilan')))
        self.assertIsNone(calculation.inspect(task.replace('tori', 'bau')))

    def test_no_comparisons_against_headings_or_uncertain_columns(self):
        rows = 'kipa | kapu | word\nmino | manu | word\nwora | (1) | water\nFind the missing form (1).'
        self.assertIsNone(analogies.masked('word | plural | gloss\n' + rows))
        for header in ('kili | kali | tree', 'Form | form | translation', 'Word | | gloss',
                       'Word | meaning | Form', 'Word | Related form | (1)'):
            with self.subTest(header=header):
                self.assertIsNone(analogies.masked(header + '\n' + rows.replace('wora', 'kira')))

    def test_markdown_header_separator_is_not_an_extra_row(self):
        task = ('| Stem | Inflected | Gloss |\n| :--- | ---: | --- |\n| ruta | rutan | pen |\n'
                '| pasa | pasan | cup |\n| ruti | (6) | pencil |\nFind the missing form (6).')
        result = analogies.masked(task)
        self.assertIsNone(result.value)
        self.assertEqual(result.facts['row_including_header'], 4)
        self.assertEqual(result.facts['column'], 2)
        self.assertEqual([item['table_row'] for item in result.facts['similar_rows']], [2])

    def test_unordered_and_numeral_examples_trigger_specialized_guidance(self):
        shuffled = ('English translations in arbitrary order:\n1. foo\n2. ba\n3. ro\nA. six\nB. seven\nC. eight\n'
                    'The first has one syllable. Translate into English: foo')
        numbers = 'These numerals are written here:\n1 | a\n2 | b\n3 | c\nWrite in numerals: a c'
        for message, hint in [(shuffled, 'shuffled independently'), (numbers, 'place values')]:
            client = Client(text('response'))
            result = answer.answer(message, client=client)
            self.assertEqual(result['skill'], 'infer-examples')
            self.assertIn(hint, client.calls[0]['instructions'])
            self.assertNotIn('local_checks', result['usage'])
        self.assertEqual(answer.choose_skill(shuffled, visual=True), 'read-chart')

    def test_local_observations_stay_out_of_system_instructions_and_follow_opt_in(self):
        message = PAIRS.replace('son', 'PRIVATE')
        for compute in (False, True):
            client = Client(text('response'))
            result = answer.answer(message, client=client, compute=compute, skill='infer-examples')
            self.assertEqual(result['usage'].get('local_checks', 0), int(compute))
            body, = client.calls
            self.assertNotIn('PRIVATE', body['instructions'])
            content = body['input'][0]['content']
            self.assertEqual(len(content), 1 + int(compute))
            if compute:
                self.assertNotIn('result', json.loads(content[-1]['text']))
