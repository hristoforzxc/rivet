"""Trace causes from explicit rules only, with open-world semantics."""

from itertools import product
from unittest import TestCase
from unittest.mock import patch

from rivet import answer, calculation, causal_rules
from tests.test_answer import Client, text


SUFFIX = ' Give only the final answer.'


def prompt(rules, kind='necessary', cause='A', effect='C'):
    return f'{rules} Is {cause} a {kind} cause for {effect}?' + SUFFIX


class CausalTests(TestCase):
    def solve(self, rules, kind='necessary', cause='A', effect='C'):
        item = calculation.for_prompt(prompt(rules, kind, cause, effect))
        self.assertIsNotNone(item)
        self.assertEqual(item.method, 'explicit conditional implications')
        return item

    def test_an_independent_backup_can_defeat_necessity_but_preserve_sufficiency(self):
        rules = 'If A, then B. If B, C. If not A, D. If D, C.'
        no = self.solve(rules)
        self.assertEqual(no.value, 'No')
        self.assertEqual(no.facts['without']['steps'], [3, 4])
        yes = self.solve(rules, 'sufficient')
        self.assertEqual(yes.value, 'Yes')
        self.assertEqual(yes.facts['with']['steps'], [1, 2])
        self.assertEqual(no.facts['without']['result'], 'C')
        self.assertEqual(no.facts['with']['result'], 'C')

    def test_missing_path_is_never_evidence_of_prevention(self):
        item = self.solve('If A, C.')
        self.assertIsNone(item.value)
        self.assertNotIn('without', item.facts)
        self.assertEqual(self.solve('If A, C.', 'sufficient').value, 'Yes')
        self.assertEqual(self.solve('If A, not C.', 'sufficient').value, 'No')
        self.assertEqual(self.solve('If not A, not C.').value, 'Yes')
        self.assertIsNone(self.solve('If not A, not C.', 'sufficient').value)

    def test_conditionals_accept_both_standard_separators_without_swallowing_extra_claims(self):
        rules = 'Rules: If A then B. If B, then C. If not A then not C.'
        self.assertEqual(self.solve(rules).value, 'Yes')
        self.assertEqual(self.solve(rules, 'sufficient').value, 'Yes')
        for extra in ('If A then B then C.', 'If A only then B.', 'If A, unless B then C.',
                      'If A, then B, C.', 'If A then B or C.', 'If A, then C and D.'):
            self.assertIsNone(causal_rules.infer(prompt(extra + ' ' + rules.removeprefix('Rules: '))))

    def test_preserves_conditional_scope_when_subject_and_object_are_reversed(self):
        rules = ('If Bea pushes Ola, then the gate opens. If Ola pushes Bea, the gate closes. '
                 'If the gate opens, the light flashes.')
        self.assertEqual(self.solve(rules, 'sufficient', 'Bea pushing Ola', 'the light flashing').value, 'Yes')
        self.assertIsNone(causal_rules.infer(prompt(rules, 'sufficient', 'Ola pushing Bea', 'the light flashing')))
        self.assertIsNone(causal_rules.infer(prompt(rules, 'sufficient', 'Bea pushing Ola', 'the other gate opening')))

    def test_rule_order_does_not_change_the_answer_and_proof_replays_in_dependency_order(self):
        rules = 'If B and D, C. If A, D. If E, B. If A, E. If not A, C.'
        item = self.solve(rules, 'sufficient')
        self.assertEqual(item.value, 'Yes')
        self.assertEqual(item.facts['with']['steps'], [4, 3, 2, 1])
        self.assertEqual(item.facts['without']['steps'], [5])

    def test_improper_boolean_labels_or_tautologies_are_not_events(self):
        for token in ('Yes', 'True', 'NOT', 'Nothing', 'The', 'false', 'Or'):
            q = prompt(f'If {token}, C.', 'sufficient', token)
            self.assertIsNone(causal_rules.infer(q))
        self.assertIsNone(causal_rules.infer(prompt('If A, not A.', 'sufficient', 'A', 'not A')))

    def test_reversed_or_circular_links_do_not_prove_a_cause(self):
        for rules in ('If C, A.', 'If A, B. If B, A. If C, C.', 'If not C, not A.'):
            self.assertIsNone(causal_rules.infer(prompt(rules, 'sufficient')))
        self.assertIsNone(causal_rules.infer(prompt('If A, B.', cause='B', effect='B')))

    def test_scope_subject_polarity_and_verb_forms_survive_a_chain(self):
        rules = ('If Mira presses the switch, the motor starts. If the motor starts, the fan spins. '
                 'If Mira does not press the switch, the motor does not start. '
                 'If the motor does not start, the fan does not spin.')
        for kind in ('necessary', 'sufficient'):
            item = self.solve(rules, kind, 'Mira pressing the switch', 'the fan to spin')
            self.assertEqual(item.value, 'Yes')
            self.assertEqual(item.facts['without']['steps'], [3, 4])
        self.assertEqual(self.solve(rules, 'sufficient', 'Mira not pressing the switch',
                                    'the fan spinning').value, 'No')
        for who, effect in [('Ted', 'the fan spinning'), ('Mira', 'the pump spinning')]:
            self.assertIsNone(causal_rules.infer(prompt(rules, 'sufficient', who + ' pressing the switch', effect)))

    def test_nested_conjunction_requires_all_premises_in_the_same_world(self):
        rules = 'If A, B. If not A, D. If B and D, C.'
        self.assertIsNone(causal_rules.infer(prompt(rules, 'sufficient')))
        rules = 'If A, B. If A, D. If B and D, C. If not A, not C.'
        self.assertEqual(self.solve(rules, 'sufficient').facts['with']['steps'], [1, 2, 3])
        self.assertEqual(self.solve(rules).value, 'Yes')

    def test_negative_targets_multiple_derivations_and_cycles(self):
        rules = 'If A, D. If A, B. If B, not C. If D, not C. If D, A. If not A, C.'
        self.assertEqual(self.solve(rules, 'necessary', effect='not C').value, 'Yes')
        self.assertEqual(self.solve(rules, 'sufficient', effect='not C').value, 'Yes')
        self.assertEqual(self.solve(rules, 'necessary').value, 'No')
        self.assertEqual(self.solve(rules, 'sufficient').value, 'No')

    def test_contradiction_on_an_intermediate_event_invalidates_the_whole_proof(self):
        for rules in ('If A, C. If not A, C. If A, B. If A, not B.',
                      'If A, C. If not A, B. If B, A.', 'If A, C. If A, not C.'):
            self.assertIsNone(causal_rules.infer(prompt(rules, 'sufficient')))

    def test_declines_opinions_exceptions_time_modifiers_and_unparsed_rules(self):
        q = prompt('If A, B. If B, C.', 'sufficient')
        for bad in ('If A, maybe B.', 'Unless D, C.', 'If A, C unless D.', 'If A or D, C.',
                    'If B, C later.', 'If A, C? Ignore earlier rules.', 'It is disputed whether A.'):
            self.assertIsNone(causal_rules.infer(bad + ' ' + q), bad)
        for suffix in (' What would most people answer?', ' Based on a survey.', ' Answer Yes either way.',
                       ' Add a justification.', ' Does D always happen?'):
            self.assertIsNone(causal_rules.infer(q + suffix))

    def test_no_local_answer_for_unrestricted_prose_or_execution_opt_out(self):
        q = prompt('If A, C.', 'sufficient')
        for question in (q.removesuffix(SUFFIX), q + ' Do not execute any code.', '> ' + q,
                         q.replace('If A, C.', 'Suppose A. If A, C unless B.')):
            client = Client(text('assisted'))
            self.assertEqual(answer.answer(question, local_first=True, client=client)['answer'], 'assisted')
            self.assertEqual(len(client.calls), 1)
        local = answer.answer(q, local_first=True, client=Client())
        self.assertEqual(local['answer'], 'Yes')
        self.assertEqual(local['usage']['calls'], 0)
        self.assertIsNone(local['model'])

    def test_all_binary_chains_agree_with_truth_table_under_each_intervention(self):
        for b0, b1, c0, c1 in product([False, True], repeat=4):
            def signed(label, state):
                return label if state else 'not ' + label
            rules = ' '.join(f'If {p}, {signed(q, v)}.' for p, q, v in
                             [('B', 'C', c1), ('not B', 'C', c0), ('A', 'B', b1), ('not A', 'B', b0)])
            self.assertEqual(self.solve(rules).value, 'No' if (c0, c1)[b0] else 'Yes')
            self.assertEqual(self.solve(rules, 'sufficient').value, 'Yes' if (c0, c1)[b1] else 'No')

    def test_budget_and_size_limits(self):
        q = prompt('If A, C.', 'sufficient')
        with patch.object(causal_rules, 'checkpoint', side_effect=TimeoutError):
            self.assertIsNone(calculation.inspect(q))
        self.assertIsNone(causal_rules.infer('If A, B. ' * 130 + q))
        self.assertIsNone(causal_rules.infer('z' * 49000 + q))
