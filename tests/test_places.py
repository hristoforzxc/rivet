"""Reference assumptions are opt-in. The original proof remains replayable without them."""

from unittest import TestCase
from unittest.mock import patch

from rivet import calculation, places
from rivet.place_data import CITIES, CONTINENTS, COUNTRIES
from tools import build_places
from test_rule_context import shorten
from test_rule_text import prompt


FINAL = ' Give only the final answer.'


class GeographicEvidence(TestCase):
    def test_index_integrity_and_missing_information(self):
        self.assertGreater(len(CITIES), 2000)
        self.assertGreater(len(COUNTRIES), 180)
        self.assertFalse(CITIES.keys() & COUNTRIES.keys())
        self.assertTrue(set(CONTINENTS) <= {code for code, _ in CITIES.values()} | set(COUNTRIES.values()))
        for name, (code, flag) in CITIES.items():
            self.assertTrue(name and name == name.casefold())
            self.assertIn(type(flag), (bool, type(None)))
            self.assertEqual(len(code), 3)
        for statement, expected in [
            ('The capital of Austria is Vienna.', True), ('The capital of Austria is Salzburg.', False),
            ('The capital of the United States is Madrid.', None), ('The capital of Spain is Madrid.', True),
            ('The capital of Brazil is Brasilia.', True), ('The capital of Brazil is Brasília.', True),
            ('The capital of South Africa is Pretoria.', None), ('The capital of Spain is Made Up.', None),
            ('The capital of Australia used to be Canberra.', None), ('Spain has no capital.', None),
        ]:
            self.assertIs(places.capital(statement), expected, statement)

    def test_namesakes_are_excluded_even_if_the_second_place_is_tiny(self):
        def city(uid, name, population, *, capital=False, country='ZZZ'):
            return dict(ADM0_A3=country, NE_ID=uid, NAME=name, NAMEASCII=name, NAME_EN=name,
                        POP_MAX=population, ADM0CAP=int(capital),
                        FEATURECLA='Admin-0 capital' if capital else 'Populated place')
        countries = [dict(ADM0_A3='ZZZ', TYPE='Country', ADMIN='Example', NAME_EN='Example', CONTINENT='Europe')]
        towns = [city(1, 'First', 1500000, capital=True), city(2, 'Second', 100000),
                 city(3, 'First', 15, country='YYY'), city(4, 'Third', 500000, capital=True),
                 city(5, 'Example', 150000)]
        data = build_places.build(towns, countries)
        self.assertEqual(data['CITIES'], {'second': ('ZZZ', None), 'third': ('ZZZ', None)})
        self.assertEqual(data, build_places.build(towns[::-1], countries))
        with self.assertRaisesRegex(ValueError, 'Unexpected Natural Earth source'):
            with patch('pathlib.Path.read_bytes', return_value=b'bad'):
                build_places.render(build_places.ROOT)

    def test_symbolic_truth_table_and_reference_are_separate(self):
        question = ('Exactly one is true.\n(A) (The capital of Austria is Vienna.) and (2 > 1)\n'
                    '(B) not (The capital of Austria is Vienna.)\n(C) False\n' + FINAL)
        item = calculation.for_prompt(question)
        self.assertIsNone(item.value)
        self.assertEqual(item.facts['possible_sole_true'], ['A', 'B'])
        self.assertEqual(item.facts['geographic_evidence'], {'P1': True})
        self.assertEqual(calculation.prediction(item).value, '(A)')
        self.assertEqual(calculation.prediction(calculation.for_prompt(question.replace('Vienna', 'Salzburg'))).value,
                         '(B)')
        for modifier in ('Assume a fictional setting. ', 'Do not use external sources. ', 'As of 1810, ',
                         'Use only the stated facts. ', 'Suppose this happened in 1900. ',
                         'Do not rely on outside knowledge. ', 'Use the given statements alone. ',
                         'Limit yourself to facts in this prompt. ', 'Without\nany prior knowledge, ',
                         'Rely exclusively on the following text. ', 'Treat every premise as an opaque symbol. ',
                         'External information is forbidden. ', 'Без внешних знаний. ',
                         'Используй только данные из условия. '):
            self.assertIsNone(calculation.prediction(calculation.for_prompt(modifier + question)).value)
        unknown = question.replace('(2 > 1)', '(The dragon sings.)')
        self.assertIsNone(calculation.prediction(calculation.for_prompt(unknown.replace('not (The capital of Austria is Vienna.)',
                                                                                     '(The poet sleeps.)'))).value)
        conflicting = question.replace('not (The capital of Austria is Vienna.)', '(The capital of Spain is Madrid.)')
        self.assertIsNone(calculation.prediction(calculation.for_prompt(conflicting)).value)

    def test_simultaneous_location_positive_negative_and_unresolved(self):
        def decide(observed, target, suffix='', other=''):
            task = prompt(observed, [f'If Kim {target}, then Pat paints'] + ([other] if other else []), 'Pat paint')
            raw = calculation.inspect(task + suffix)
            self.assertIsNone(raw.value)
            return calculation.prediction(raw).value

        state = 'Kim is currently in Vienna'
        self.assertEqual(decide(state, 'is currently in Austria'), 'proved')
        self.assertEqual(decide(state, 'is currently in Brazil'), 'unknown')
        self.assertEqual(decide(state, 'is not currently in Brazil'), 'proved')
        self.assertEqual(decide('Kim is currently in Brazil', 'is in South America at the moment'), 'proved')
        for facts in ('Kim is currently in Zzyzx', 'Kim was in Austria before', 'Kim is not currently in Vienna',
                      'Kim is currently in Vienna. Kim is currently in Madrid', 'Pat is currently in Vienna'):
            self.assertIsNone(decide(facts, 'is currently in Austria'))
        self.assertIsNone(decide(state, 'is currently in Austria', ' Use only the stated facts.'))
        self.assertIsNone(decide(state, 'is currently in Austria', other='If Kim reads, then Kim is currently in Spain'))
        self.assertIsNone(decide('Kim is currently in Turkey', 'is in Asia at the moment'))
        self.assertIsNone(decide(state, 'is currently in Salzburg'))

    def test_context_does_not_resolve_independent_unknowns(self):
        clauses = ['If the cat is currently in Austria and the owl owns a ship, then the dog runs']
        task = prompt('The cat is currently in Vienna', clauses, 'the dog run')
        self.assertIsNone(calculation.prediction(calculation.inspect(task)).value)
        other = task.replace('Vienna', 'Madrid')
        self.assertEqual(calculation.prediction(calculation.inspect(other)).value, 'unknown')

    def test_projection_must_preserve_the_existence_and_value_of_evidence(self):
        clauses = ['If Kim is currently in Austria, then Pat paints']
        clauses.extend(f'If Alex admires the town{i}, then Alex visits the town{i}' for i in range(38))

        def query(rules):
            return prompt('Kim is currently in Vienna', rules, 'Pat paint') + FINAL

        full = query(clauses)
        compact, hint = shorten(full)
        self.assertLess(len(compact), len(full) // 2)
        self.assertEqual(calculation.prediction(hint).value, 'proved')
        for side_effect in ('If Pat smiles, then Kim is currently in Brazil',
                            'If Pat smiles, then Alex admires the fictional town'):
            task = query(clauses + [side_effect])
            self.assertIsNone(calculation.prediction(calculation.inspect(task)).value)
            self.assertEqual(shorten(task)[0], task)

    def test_local_route_discloses_the_reference_without_model_calls(self):
        from rivet import answer
        from test_answer import Client
        question = prompt('Kim is currently in Vienna', ['If Kim is in Austria at the moment, then Pat paints'],
                          'Pat paint') + FINAL
        client = Client()
        result = answer.answer(question, client=client, local_first=True)
        self.assertEqual(result['answer'], 'proved')
        self.assertEqual(result['calculation']['facts']['assumption'], places.SOURCE)
        self.assertEqual(result['usage']['calls'], 0)
        self.assertEqual(client.calls, [])
