"""Counterfactuals, independent readings and conflicts with computed evidence."""

import json
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from rivet import answer, calculation, reading
from rivet.provider import Failure
from tests.test_answer import Client, call, text
from tests.test_answer_groups import LABEL, SELECT


REFERENT = ('Find the antecedent of the pronoun in this passage.\nJo met Lee after she left PRIVATE.\n'
            '(A) Jo\n(B) Lee\n(C) Ambiguous\nGive only the final answer.')


class ReadingTests(TestCase):
    def test_distinguishes_poll_and_necessity(self):
        for task, phrase in [
            ('Did the team win $50 because Maya scored? Report what most people would say.', 'human judgment'),
            ('Is rain a necessary cause for the wet grass?', 'backup'),
            ('Является ли неисправность достаточной причиной отказа?', 'sufficiency'),
        ]:
            client = Client(text('Yes'))
            result = answer.answer(task, client=client)
            self.assertEqual(result['skill'], 'trace-state')
            self.assertIn(phrase, client.calls[0]['instructions'])
        self.assertIsNone(reading.strategy('Tell a story because it is late.', 'trace-state'))

    def test_quotation_inside_choice_does_not_enable_recall(self):
        task = 'Which caption is funniest?\n(A) I do not know\n(B) Hi\n(C) Time for tea.'
        self.assertEqual(answer.choose_skill(task), 'choose')
        self.assertIn('punchline', reading.strategy(task, 'choose').advice)
        self.assertIsNone(reading.strategy(task.replace('funniest', 'shortest'), 'choose'))
        self.assertIsNone(reading.strategy(task, 'calculate'))
        self.assertIsNone(reading.strategy(REFERENT * 640, 'choose'))

    def test_independent_verdict_for_a_conditional_proof_only(self):
        task = ('Facts: Lee is currently in Tallinn. Rules: Rule 1: If Lee is in Europe, then Lee sings. '
                'Query: Does Lee sing? Reply proved, disproved or unknown. Give only the final answer.')
        client = Client(text('unknown'), text('proved'), text('proved'))
        result = answer.answer(task, compute=True, client=client)
        self.assertEqual(result['answer'], 'proved')
        self.assertEqual(len(client.calls), 3)
        first, second, verdict = client.calls
        self.assertEqual(first['input'], second['input'])
        self.assertIn('initial_sentences_about_subject', str(second['input']))
        self.assertIn('preference order', second['instructions'])
        self.assertNotIn('tools', second)
        self.assertNotIn('Tallinn', second['instructions'])
        self.assertEqual(json.loads(verdict['input'][-1]['content']), {'readings': [['proved'], ['unknown']]})
        for prompt in (task.replace('is in Europe', 'is currently in Tallinn'), task + ' Explain why.'):
            direct = answer.answer(prompt, compute=True, client=Client(text('proved')))
            self.assertEqual(direct['usage']['calls'], 1)

    def test_counterfactual_review_compares_only_requested_labels(self):
        hypothesis = 'Is the red key a necessary cause of opening the gate? Give only the final answer.'
        client = Client(text('No'), text('YES.'), text('No'))
        self.assertEqual(answer.answer(hypothesis, client=client, compute=True)['answer'], 'No')
        self.assertEqual(json.loads(client.calls[-1]['input'][-1]['content']), {'readings': [['no'], ['yes']]})
        self.assertIn('counterexample', client.calls[1]['instructions'])
        self.assertIsNone(reading.strategy(hypothesis, 'trace-state').ballot('Ambiguous'))
        poll = hypothesis + ' What would most people say? Reply Ambiguous for an even split.'
        client = Client(text('Ambiguous'), text('ambiguous.'))
        self.assertEqual(answer.answer(poll, client=client, compute=True)['answer'], 'Ambiguous')
        self.assertEqual(len(client.calls), 2)
        for prompt, answer_text in [(hypothesis, 'Maybe'), (hypothesis + ' Explain your choice.', 'Yes'),
                                    (hypothesis.replace('Give only the final answer.', ''), 'Yes')]:
            result = answer.answer(prompt, compute=True, client=Client(text(answer_text)))
            self.assertEqual(result['usage']['calls'], 1)

    def test_agreement_preserves_first_format_and_never_transmits_first_choice(self):
        client, events = Client(text('(C)'), text('C')), []
        result = answer.answer(REFERENT, compute=True, client=client, emit=events.append)
        self.assertEqual(result['answer'], '(C)')
        self.assertEqual(result['usage']['calls'], 2)
        first, second = client.calls
        self.assertEqual(first['input'], second['input'])
        self.assertNotIn('tools', second)
        self.assertIn('backward', second['instructions'])
        self.assertNotIn('PRIVATE', second['instructions'])
        self.assertEqual(events, [{'kind': 'choice_check'}, {'kind': 'choice_review', 'agreed': True}])

    def test_disagreement_is_unordered_and_may_be_resolved_by_a_third_option(self):
        for x, y in [('B', '(A)'), ('(A)', 'B')]:
            client = Client(text(x), text(y), text('C'))
            result = answer.answer(REFERENT, compute=True, client=client, limit=3)
            self.assertEqual(result['answer'], 'C')
            self.assertEqual(result['usage']['calls'], 3)
            self.assertNotIn('tools', client.calls[2])
            self.assertEqual(json.loads(client.calls[2]['input'][-1]['content']), {'readings': [['A'], ['B']]})

    def test_ineligible_answers_and_small_budgets_remain_single_pass(self):
        for options in ({'seconds': 50}, {'limit': 2}, {'compute': False}, {'skill': 'choose'},
                        {'image': b'\x89PNG\r\n\x1a\nimage'}):
            client = Client(text('C'))
            result = answer.answer(REFERENT, client=client, **{'compute': True, **options})
            self.assertEqual(result['usage']['calls'], 1)
        for q, reply in [(REFERENT, 'D'), (REFERENT, 'C and A'), (REFERENT + ' Explain the reason.', 'C'),
                         (REFERENT + ' Do not run code.', 'C'), ('Pick one.\nA. a\nB. b\nC. c', 'A')]:
            result = answer.answer(q, client=Client(text(reply)), compute=True)
            self.assertEqual(result['usage']['calls'], 1)

    def test_malformed_secondary_vote_never_replaces_a_valid_choice_or_bypasses_refusal(self):
        for answers, expected in [([text('WRONG')], 'A'), ([text('B'), text('D')], 'A'),
                                  ([text('stop', 'refusal')], 'stop'), ([text('B'), text('stop', 'refusal')], 'stop')]:
            result = answer.answer(REFERENT, compute=True, client=Client(text('A'), *answers))
            self.assertEqual(result['answer'], expected)
        with self.assertRaises(Failure):
            answer.answer(REFERENT, compute=True, client=Client(text('A'), call('print(12)')))

    def test_group_order_and_allowed_values_are_checked_before_arbitration(self):
        for task, x, y, z, expected in [(SELECT, 'AB,B', 'A,B', 'A,A', 'A,A'),
                                       (LABEL, '1,0,1', '1,1,1', '0,1,1', '1,1,1')]:
            client = Client(text(x), text(y), text(z))
            result = answer.answer(task, compute=True, client=client)
            self.assertEqual(result['answer'], expected)
            self.assertEqual(result['usage']['calls'], 3)
            extra = json.loads(client.calls[2]['input'][-1]['content'])
            self.assertEqual(extra['disputed_groups'], [1] if task == SELECT else [2])
            result = answer.answer(task, compute=True, client=Client(text(x), text(y), text('A')))
            self.assertEqual(result['answer'], x)
            self.assertFalse(result['format_warnings'])

    def test_independent_arbiter_preserves_agreement_and_layout(self):
        events = []
        client = Client(text('1,0,1'), text('0,0,1'), text('0, 1, 0'))
        result = answer.answer(LABEL, compute=True, client=client, emit=events.append)
        self.assertEqual(result['answer'], '0, 0, 1')
        self.assertEqual(events[-1], {'kind': 'preserved_agreement'})
        self.assertIn('agreed labels', client.calls[-1]['instructions'])
        joint = LABEL + '\nUse exactly one positive label.'
        client = Client(text('1,0,0'), text('0,1,0'), text('0,0,1'))
        self.assertEqual(answer.answer(joint, compute=True, client=client)['answer'], '0,0,1')
        self.assertNotIn('agreed labels', client.calls[-1]['instructions'])

    def test_transient_review_failures_keep_the_completed_answer(self):
        for middle in ([], [text('B')]):
            for kind in ('transport', 'rate', 'timeout'):
                client, events = Client(text('(A)'), *middle), []
                responses = [client.respond({}, 1) for _ in range(len(middle) + 1)]
                with patch.object(client, 'respond', side_effect=[*responses, Failure(kind, 'PRIVATE')]):
                    result = answer.answer(REFERENT, client=client, compute=True, emit=events.append)
                self.assertEqual(result['answer'], '(A)')
                self.assertEqual(result['usage']['calls'], len(responses))
                self.assertEqual(result['usage']['failed_reviews'], 1)
                self.assertEqual(events[-1], {'kind': 'review_unavailable', 'failure': kind})
                self.assertNotIn('PRIVATE', str(result))

    def test_recall_failure_respects_explicit_no_guessing(self):
        client = Client(text('1998'))
        first = client.respond({}, 1)
        task = 'When did the team win? If unsure, say "UNKNOWN". Do not guess.'
        with patch.object(client, 'respond', side_effect=[first, Failure('rate', 'http_429')]):
            self.assertEqual(answer.answer(task, client=client)['answer'], 'UNKNOWN')

    def test_optional_review_never_overrides_cancellation_deadline_or_integrity(self):
        for kind, reason in [('transport', 'certificate'), ('timeout', 'deadline'), ('auth', 'authentication'),
                             ('protocol', 'response_model'), ('cancelled', 'cancelled')]:
            client = Client(text('A'))
            first = client.respond({}, 1)
            with (patch.object(client, 'respond', side_effect=[first, Failure(kind, reason)]),
                  self.assertRaises(Failure) as caught):
                answer.answer(REFERENT, client=client, compute=True)
            self.assertEqual(caught.exception.kind, kind)

        flag = Event()
        client = Client(text('A'))

        def interrupted(body, timeout):
            if len(client.calls) == 0:
                return Client.respond(client, body, timeout)
            flag.set()
            raise Failure('transport', 'connection')

        with patch.object(client, 'respond', side_effect=interrupted), self.assertRaises(Failure) as caught:
            answer.answer(REFERENT, client=client, compute=True, cancel=flag)
        self.assertEqual(caught.exception.kind, 'cancelled')

    def test_invalid_format_and_initial_errors_have_no_backup(self):
        for responses in ([], [Client(text('bad')).respond({}, 1)]):
            client = Client()
            with (patch.object(client, 'respond', side_effect=[*responses, Failure('rate', 'http_429')]),
                  self.assertRaises(Failure) as caught):
                answer.answer('Return only an integer.', client=client)
            self.assertEqual(caught.exception.kind, 'rate')

    def test_local_conflict_prompts_one_review_without_forcing_either_answer(self):
        for revised in ('-8', '12', '15'):
            client = Client(text('12'), text(revised))
            events = []
            with patch.object(calculation, 'inspect', return_value=calculation.Calculation('count', {}, '-8')):
                result = answer.answer('Find the balance. Return only an integer.', compute=True, client=client,
                                       emit=events.append)
            self.assertEqual(result['answer'], revised)
            self.assertEqual(events[-1], {'kind': 'calculation_conflict'})
            self.assertNotIn('tools', client.calls[1])
            self.assertEqual(client.calls[1]['input'][0], client.calls[0]['input'][0])

    def test_conflict_only_for_comparable_values_and_requests(self):
        for a, b in [('A', '(A)'), ('+08', '8'), ('A', 'D'), ('unknown', 'maybe'), ('5', '5 dollars'),
                     ('ABC', 'AB'), ('yes', 'false'), ('yes', 'YES'), ('', 'A'), ('7', '1' * 180)]:
            self.assertFalse(reading.conflict(REFERENT, a, b))
        for a, b in [('A', 'B'), ('2', '3'), ('yes', 'no'), ('unknown', 'Disproved')]:
            self.assertTrue(reading.conflict(REFERENT, a, b))
            self.assertFalse(reading.conflict('Give the details.', a, b))

    def test_review_infeasible_choice_without_preferring_a_more_common_extension(self):
        task = ('These have correct adjective order:\n(1) red large box (2) large old house\n'
                'Which have correct adjective order? Return a concatenation.\n'
                '(A) old red vase\n(B) red old coat\n(C) blue wooden spoon\n(D) None of the above\n'
                'Give only the final answer.')
        calc = calculation.inspect(task)
        self.assertIsNone(calc.value)
        for selected in ['B', 'BC', 'CB', 'B,C', 'CC', 'X', 'The answer is B.']:
            self.assertFalse(reading.infeasible(task, calc, selected))
        for selected in ['A', 'AB', 'D', 'C']:
            self.assertTrue(reading.infeasible(task, calc, selected))
        self.assertFalse(reading.infeasible('Which could occur? ' + task, calc, 'C'))
        self.assertFalse(reading.infeasible(task + ' Explain why.', calc, 'D'))
        for selected in ['B', 'BC']:
            client = Client(text(selected))
            self.assertEqual(answer.answer(task, compute=True, client=client)['answer'], selected)
            self.assertIn('same order', client.calls[0]['instructions'])
            self.assertEqual(len(client.calls), 1)
        client = Client(text('AB'), text('B'))
        result = answer.answer(task, compute=True, client=client, local_first=True)
        self.assertEqual(result['answer'], 'B')
        self.assertEqual(result['usage']['calls'], 2)
        self.assertNotIn('tools', client.calls[1])

    def test_logic_check_only_eliminates_provably_impossible_choices(self):
        task = ('Only one is true.\n(A) True and False\n(B) (The gate is open.)\n'
                '(C) not (The gate is open.)\nGive only the final answer.')
        calc = calculation.inspect(task)
        self.assertIsNone(calc.value)
        self.assertTrue(reading.infeasible(task, calc, '(A)'))
        self.assertFalse(reading.infeasible(task, calc, 'B'))
        self.assertFalse(reading.infeasible(task, calc, 'C'))
        self.assertFalse(reading.infeasible(task, calc, 'Z'))
        result = answer.answer(task, compute=True, client=Client(text('(A)'), text('(C)')))
        self.assertEqual(result['answer'], '(C)')
