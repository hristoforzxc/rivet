"""Check that a shorter model request preserves all signed proof alternatives."""

from threading import Event
from unittest import TestCase
from unittest.mock import patch

from rivet import answer, calculation, constraints
from tests.test_answer import Client, text
from test_rule_text import prompt


def example():
    clauses = ['If Dana works in education, then Dana travels',
               'If someone travels, then they sing',
               'If Dana paints, then Dana does not sing',
               'If Dana owns a boat, then Dana paints']
    clauses.extend(f'If Alex admires the town{i}, then Alex visits the town{i}' for i in range(35))
    return (prompt('Dana lives in Tromsø. Alex likes the sea', clauses, 'Dana sing',
                   'Rule 3 is preferred over Rule 2. Rule 11 is preferred over Rule 17.')
            + ' Give only the final answer.')


def shorten(task, **kwargs):
    rules = constraints.OutputRules(constraints.directives(task))
    return calculation.for_model(task, rules, calculation.inspect(rules.task), **kwargs)


class ProjectRules(TestCase):
    def test_keep_chain_opposing_chain_preference_and_original_spelling(self):
        task = example().replace('Rule 3: ', 'RULE 3:\n').replace('Rule 4: ', 'Rule 4:    ')
        compact, reduced = shorten(task)
        original = calculation.inspect(task)
        self.assertEqual(compact.split('Rules:')[0], task.split('Rules:')[0])
        self.assertEqual(compact.split('Query:')[1], task.split('Query:')[1])
        self.assertIn('RULE 3:\nIf Dana paints, then Dana does not sing.', compact)
        self.assertIn('Rule 4:    If Dana owns a boat, then Dana paints.', compact)
        self.assertIn('Rule 3 is preferred over Rule 2.', compact)
        self.assertNotIn('town', compact)
        self.assertNotIn('Rule 17', compact)
        self.assertEqual(reduced, calculation.inspect(compact))
        self.assertEqual(reduced.facts['rules'], 4)
        self.assertEqual(reduced.facts['priorities'], 1)
        self.assertEqual(reduced.facts['cases'], original.facts['cases'])

    def test_refresh_the_numbers_for_premises_shared_by_unrelated_rules(self):
        task = example().replace('If Alex admires the town0', 'If Dana owns a boat')
        before = calculation.inspect(task)
        self.assertIn('[4, 5]', before.message().replace(',', ', '))
        compact, reduced = shorten(task)
        self.assertIn('"premise_of_rules":[4]', reduced.message())
        self.assertNotIn('town0', compact)

    def test_grounding_removes_other_owners_and_impossible_antecedents(self):
        task = example().replace('Alex visits the town', 'Alex sings near the town')
        task = task.replace('Alex sings near the town0.', 'Alex sings.')
        task = task.replace('Alex sings near the town1.', 'Dana sings.')
        compact, result = shorten(task)
        self.assertNotIn('town', compact)
        self.assertEqual(result.facts['rules'], 4)
        self.assertEqual(result.facts['cases'], calculation.inspect(task).facts['cases'])

    def test_extra_request_in_any_part_of_the_prompt_prevents_projection(self):
        task = example()
        for change in ('Count the rules first. ' + task,
                       task.replace('Reply proved', 'Also list the premises. Reply proved'),
                       task.replace('visits the town2.', 'visits the town2. Respond in Spanish.'),
                       task.replace('visits the town2.', 'visits the town2? What is his name.'),
                       task.replace('Give only', 'Preserve every rule. Give only')):
            with self.subTest(change=change[:60]):
                self.assertEqual(shorten(change)[0], change)

    def test_abbreviations_are_not_sentences(self):
        task = example().replace('town2.', 'town2 (i.e. the valley).')
        self.assertNotIn('valley', shorten(task)[0])

    def test_do_not_shorten_contextual_requests_small_or_interrupted_work(self):
        task = example()
        for change in [' Explain why.', ' Include your proof.', '\n> Background', '\n~~~\nPrivate\n~~~',
                       ' Return JSON.', ' Give the number of rules.', ' Count the rules.']:
            with self.subTest(change=change):
                self.assertEqual(shorten(task + change)[0], task + change)
        for prompt_text in [task.replace(' Give only the final answer.', ''), '3 + 5',
                            task.replace('works in education', 'lives in Tromsø').replace('owns a boat', 'skates')]:
            self.assertEqual(shorten(prompt_text)[0], prompt_text)
        stop = Event()
        stop.set()
        self.assertEqual(shorten(task, cancel=stop)[0], task)
        self.assertEqual(shorten(task, seconds=0)[0], task)

    def test_proof_comparison_is_structural_and_failures_are_optional(self):
        task = example()
        before = calculation.inspect(task)
        rules = constraints.OutputRules(task)
        for bad in (TimeoutError(), ValueError(), RecursionError()):
            with patch('rivet.rule_text.resolve', side_effect=bad):
                self.assertEqual(calculation.for_model(task, rules, before), (task, before))
        from rivet.rulebook import resolve

        def changed(*args):
            fact, yes, no = resolve(*args)
            return (fact, no, yes) if len(args[1]) < 10 else (fact, yes, no)

        with patch('rivet.rule_text.resolve', side_effect=changed):
            self.assertEqual(calculation.for_model(task, rules, before), (task, before))

    def test_assisted_reviews_share_compact_input_and_report_character_counts_only(self):
        task = example()
        client = Client(text('proved'), text('proved'))
        events = []
        result = answer.answer(task, compute=True, client=client, emit=events.append)
        self.assertEqual(result['answer'], 'proved')
        self.assertEqual(result['usage']['calls'], 2)
        first, second = client.calls
        self.assertEqual(first['input'], second['input'])
        compact, data = first['input'][0]['content']
        self.assertLess(len(compact['text']), len(task) // 2)
        self.assertIn('"rules":4', data['text'])
        self.assertIn('original numbering', first['instructions'])
        self.assertIn('original numbering', second['instructions'])
        self.assertIn({'kind': 'reduced_rules', 'before': len(task), 'after': len(compact['text'])}, events)
        self.assertNotIn('Dana', str(events))
        self.assertNotIn('Tromsø', first['instructions'])
        for opts in ({}, {'skill': 'trace-state', 'compute': True}):
            client = Client(text('unknown'))
            answer.answer(task, client=client, **opts)
            self.assertEqual(client.calls[0]['input'][0]['content'][0]['text'], task)
