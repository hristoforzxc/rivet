"""Learn inflections only from the displayed forms."""

from random import Random
from unittest import TestCase

from rivet import analogies, answer, calculation, paradigms
from tests.test_answer import Client, text


ROWS = [('jar', 'ujari'), ('bín', 'ubíni'), ('suk', 'usuki'), ('roth', 'urothi'), ('a\u0303va', 'ua\u0303vai')]


def masked(rows, word, header='Singular | Plural | gloss'):
    pairs = [f'{a} | {b} | noun' for a, b in rows]
    return '\n'.join([header, *pairs, f'{word} | (7) | sample', 'Find the missing form (7).',
                      'Give only the final answer.'])


class Paradigms(TestCase):
    def test_simultaneous_replacements_with_context_and_repeated_letters(self):
        # Substitute a consonant only before r, then change all o's. Both
        # operations refer to the source, even if another operation changes r.
        rows = [('trot', 'dluṭ'), ('tron', 'dlun'), ('trop', 'dlup'), ('trotto', 'dluttu'),
                ('tot', 'tuṭ'), ('ton', 'tun'), ('top', 'tup'), ('rot', 'luṭ'),
                ('rop', 'lup'), ('ron', 'lun'), ('tor', 'tul'), ('ror', 'lul')]
        for query, expected in [('tror', 'dlul'), ('totor', 'tutul'), ('trorot', 'dluluṭ')]:
            result = paradigms.infer(rows, query)
            self.assertEqual(result['inductive_prediction'], expected)
            self.assertGreaterEqual(result['reconstructed_rows'], 4)
            self.assertEqual(result, paradigms.infer(rows[::-1], query))
        self.assertIsNone(paradigms.infer(rows, 'trou'))  # The source alphabet never contains u.

    def test_position_among_vowels_and_distant_context(self):
        rows = [('bolan', 'mulaṇ'), ('bolna', 'mulṇa'), ('botan', 'mutaṇ'), ('botna', 'mutṇa'),
                ('botal', 'butal'), ('bolta', 'bulta'), ('bolat', 'bulat'), ('botla', 'butla'),
                ('laton', 'lateṇ'), ('loton', 'luteṇ'), ('talon', 'taleṇ'), ('tolon', 'tuleṇ')]
        self.assertEqual(paradigms.infer(rows, 'bolon')['inductive_prediction'], 'muleṇ')
        # At first, every non-initial o is also followed by n. The competing
        # explanations disagree on botol until examples separate the two.
        self.assertIsNone(paradigms.infer(rows, 'botol'))
        rows.extend([('talot', 'talet'), ('tolot', 'tulet'), ('latola', 'latela')])
        self.assertEqual(paradigms.infer(rows, 'botol')['inductive_prediction'], 'butel')
        self.assertIsNone(paradigms.infer(rows + [('bonol', 'wtlel')], 'bolon'))

    def test_aligned_rules_need_independent_words_without_spurious_context(self):
        rows = [('kāa', 'qōa'), ('kāb', 'qōb'), ('kāc', 'qōc'), ('kād', 'qōd'),
                ('piāa', 'piōa'), ('piāb', 'piōb'), ('piāc', 'piōc'), ('piād', 'piōd')]
        # Every suffix occurs in at least three words so that two independent
        # witnesses remain when we take one pair out of the training examples.
        rows += [('kiā'+c, 'qiō'+c) for c in 'abcd']
        # k and ā predict simultaneous edits, including a base with a combining mark.
        def accent(s):
            return s.replace('ā', 'a\u0304').replace('ō', 'o\u0304')
        examples = [(accent(x), accent(y)) for x, y in rows]
        self.assertEqual(paradigms.infer(examples, accent('kāā'))['inductive_prediction'], accent('qōō'))
        self.assertIsNone(paradigms.infer([('aa', 'xx'), ('bb', 'yy'), ('cc', 'zz'), ('dd', 'ww')], 'ab'))
        # Two apparent rules perfectly agree in the table, then disagree on the query.
        rows = [('via'+c, 'wue'+c) for c in 'pdht'] + [('oib'+c, 'ojb'+c) for c in 'pdht']
        self.assertIsNone(paradigms.infer(rows, 'vibp'))

    def test_boundary_replacement_requires_reconstructed_rows(self):
        cases = [(ROWS, 'šeŋ', 'ušeŋi'), ([(b, a) for a, b in ROWS], 'ušeŋi', 'šeŋ'),
                 ([(a + 'o', a + 'i') for a, _ in ROWS], 'šeŋo', 'šeŋi')]
        for pairs, query, expected in cases:
            with self.subTest(first=pairs[0]):
                evidence = paradigms.infer(pairs, query)
                self.assertEqual(evidence['inductive_prediction'], expected)
                self.assertEqual(evidence['reconstructed_rows'], len(pairs))
                self.assertIn('assumption', evidence)
                self.assertEqual(evidence, paradigms.infer(pairs[::-1], query))
                self.assertIsNone(paradigms.infer(pairs[:3], query))
                self.assertIsNone(paradigms.infer(pairs + [pairs[0]], query))
                self.assertIsNone(paradigms.infer(pairs + [(pairs[0][0], 'abc')], query))
                self.assertIsNone(paradigms.infer(pairs, pairs[0][0]))

    def test_reject_divergent_stems_and_unseen_endings(self):
        self.assertIsNone(paradigms.infer([*ROWS, ('taz', 'otaz')], 'mop'))
        self.assertIsNone(paradigms.infer([(a+'o', a+'oi') for a, _ in ROWS], 'šav'))
        self.assertIsNone(paradigms.infer([(a, a) for a, _ in ROWS], 'šav'))
        for query in ('', 'a\nb', '#123', 'a'*65, '(2)', 'a b', '23', 'run()'):
            self.assertIsNone(paradigms.infer(ROWS, query))

    def test_changes_can_depend_on_the_following_letter(self):
        rows = [('dira', 'dera'), ('fir', 'fer'), ('kire', 'kere'), ('pirr', 'perr'),
                ('bilo', 'biylo'), ('nile', 'niyle'), ('sil', 'siyl'), ('mit', 'mit'),
                ('bita', 'bita'), ('xiton', 'xiton'), ('mel', 'mel')]
        for query, target in [('viru', 'veru'), ('wil', 'wiyl'), ('vit', 'vit')]:
            hypothesis = paradigms.infer(rows, query)
            self.assertEqual(hypothesis['inductive_prediction'], target)
        for query in ('vix', 'siris', 'bo', 'aix'):
            self.assertIsNone(paradigms.infer(rows, query))
        self.assertIsNone(paradigms.infer(rows + [('xir', 'xir')], 'viru'))
        self.assertIsNone(paradigms.infer(rows + [('xir', 'yarm')], 'viru'))

    def test_direction_is_selected_by_repeated_contexts_and_disagreement_abstains(self):
        pairs = [('lim', 'lom'), ('limn', 'lomn'), ('limb', 'lomb'), ('kim', 'kom'),
                 ('ria', 'ria'), ('sian', 'sian'), ('diab', 'diab'), ('bir', 'bier')]
        self.assertEqual(paradigms.infer(pairs, 'viat')['inductive_prediction'], 'viat')
        tied = [('lim'+t, 'lom'+t) for t in 'abc'] + [('rih'+t, 'rih'+t) for t in 'xyz']
        self.assertIsNone(paradigms.infer(tied, 'liha'))
        self.assertIsNone(paradigms.infer(tied, 'qima'))
        self.assertEqual(paradigms.infer(tied, 'limk')['inductive_prediction'], 'lomk')

    def test_combining_marks_are_part_of_the_letter(self):
        rows = [(a+'e\u0301', a+'ë') for a, _ in ROWS]
        self.assertEqual(paradigms.infer(rows, 'kru\u0300e\u0301')['inductive_prediction'], 'kru\u0300ë')
        self.assertIsNone(paradigms.infer(rows, 'krue'))

    def test_inductive_only_and_no_api_call(self):
        task = masked(ROWS, 'mango')
        it = calculation.for_prompt(task)
        self.assertIsNone(it.value)
        self.assertEqual(calculation.prediction(it).value, 'umangoi')
        client = Client(text('fallback'))
        result = answer.answer(task, local_first=True, client=client)
        self.assertEqual(result['answer'], 'umangoi')
        self.assertEqual(result['calculation']['method'], 'inflection by analogy')
        self.assertEqual(result['usage']['calls'], 0)
        self.assertFalse(client.calls)
        for other in (task + '\nExplain why.', task + '\nList two more examples.',
                      task.replace('Find', 'Do not find'), task.replace('Find', 'Explain'),
                      task.replace('Give only', 'Report the suffix. Give only'),
                      task.replace('jar |', 'jar (1) |'), task.replace('bín |', 'jar |'),
                      'The next word is irregular.\n'+task):
            with self.subTest(last=other[-70:]):
                it = calculation.prediction(calculation.for_prompt(other))
                self.assertFalse(it and it.value)

    def test_query_after_table_and_repeated_unknown_cells(self):
        task = masked(ROWS, 'ģu', 'Small | Large | gloss')
        source = 'Here are words and their translations:\n' + task.split('ģu |')[0]
        query = 'Give the Large forms of the following Small words:\nģu | tree\nGive only the final answer.'
        self.assertEqual(calculation.prediction(calculation.for_prompt(source + query)).value, 'uģui')
        for item in (source + query + ' In uppercase.', source + query.replace('Large', 'Enormous'),
                     task.replace('ģu |', 'ev | (1) | one\nig | (1) | two\nģu |')):
            hypothesis = calculation.prediction(calculation.for_prompt(item))
            self.assertFalse(hypothesis and hypothesis.value)

    def test_decline_incompatible_source_columns(self):
        table = ['infinitive | plural | oblique form']
        table += [f'{a} | {b} | {a}z' for a, b in ROWS]
        table += ['wul | (2) | kiz', 'Find the missing form (2).', 'Give only the final answer.']
        task = '\n'.join(table)
        self.assertIsNone(calculation.prediction(calculation.for_prompt(task)).value)
        agreed = calculation.prediction(calculation.for_prompt(task.replace('kiz', 'wulz')))
        self.assertEqual(agreed.value, 'uwuli')

    def test_column_labels_must_be_grounded(self):
        task = ('Here are words of two dialects and their English translations:\n'
                + masked(ROWS, 'veku', 'Eastern | Western | '))
        self.assertEqual(calculation.prediction(analogies.masked(task)).value, 'uvekui')
        self.assertIsNone(analogies.masked(task.replace('two dialects', 'two groups')))
        self.assertIsNone(analogies.masked(task.replace('Eastern | Western', 'Eastern | Eastern')))

    def test_random_relabelings_and_row_permutations(self):
        rng = Random(731)
        for _ in range(40):
            left, right, *letters = rng.sample(list('pocẓȳŋqatñμïnsü'), 11)
            stems = [''.join(rng.sample(letters, 5)) for _ in range(8)]
            if len(set(stems)) < len(stems):
                continue
            rows = [(key, left+key+right) for key in stems[:-1]]
            rng.shuffle(rows)
            result = paradigms.infer(rows, stems[-1])
            self.assertEqual(result['inductive_prediction'], left+stems[-1]+right)
