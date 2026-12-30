"""Event identity, observed outcomes, alternatives and provenance in causal questions."""

from itertools import product
from unittest import TestCase

from rivet import calculation, causal_rules
from tools.reasoning_route import NeedsModel, route


def ask(lines, cause='Zoe hitting the panel', effect='the panel shattering', kind='necessary'):
    return f'{lines} Is {cause} a {kind} cause for {effect}? Give only the final answer.'


class StoryTests(TestCase):
    def test_backup_chain_keeps_target_and_marks_only_conditional_evidence_as_steps(self):
        story = ('Zoe fires a ball at the panel (ZF). If Zoe hits the panel (ZH), the panel shatters (PS). '
                 'If Zoe does not hit the panel, Rue launches a ball at the panel (RL), '
                 'striking it (RS) leading to its shattering.')
        item = calculation.for_prompt(ask(story))
        self.assertEqual(route(ask(story)), 'No')
        self.assertEqual(route(ask(story, kind='sufficient')), 'Yes')
        self.assertEqual(item.facts['without']['steps'], [2, 3, 4])
        self.assertEqual(item.facts['with']['steps'], [1])
        self.assertEqual(item.facts['source_sentences'], [2, 3, 3, 3])
        self.assertEqual(item.facts['observations'], 1)
        self.assertEqual(item.facts['without']['result'], 'the panel shatter')
        self.assertEqual(item.facts['with']['result'], 'the panel shatter')
        for change in (('at the panel (RL)', 'at the screen (RL)'), ('Rue launches', 'Rue may launch'),
                       ('striking it', 'almost striking it'), ('leading to', 'possibly leading to'),
                       ('shattering.', 'moving.'), ('(RL)', '(ZH)'), ('(ZH)', '(unless blocked)')):
            with self.subTest(change=change), self.assertRaises(NeedsModel):
                route(ask(story.replace(*change)))

    def test_explicit_alternatives_in_the_past_and_negated_consequences(self):
        for past, now, gerund in [('pressed', 'presses', 'pressing'), ('pushed', 'pushes', 'pushing'),
                                  ('hit', 'hits', 'hitting'), ('struck', 'strikes', 'striking')]:
            for negative, kind in product((False, True), ('necessary', 'sufficient')):
                line = (f'If Mara {now} the button, the door opens. If Mara had not {past} the button, '
                        f'the door would {"not " if negative else ""}have opened.')
                question = ask(line, f'Mara {gerund} the button', 'the door opening', kind)
                self.assertEqual(route(question), 'Yes' if negative or kind == 'sufficient' else 'No')
                for bad in ('would probably have', 'might have', 'would never have', 'would also have'):
                    with self.assertRaises(NeedsModel):
                        route(question.replace('would have', bad).replace('would not have', bad))

    def test_plain_consequence_of_an_action_and_prevention(self):
        story = ('Mara pushing the lever causes the door to open. '
                 'The door opening prevents the motor from starting.')
        item = causal_rules.infer(ask(story, 'Mara pushing the lever', 'the motor starting', 'sufficient'))
        self.assertEqual(item.value, 'No')
        self.assertEqual(item.facts['with']['steps'], [1, 2])
        self.assertEqual(route(ask(story, 'Mara pushing the lever', 'the motor not starting', 'sufficient')), 'Yes')
        for bad in ('might prevent', 'does not prevent', 'rarely prevents', 'no longer prevents'):
            self.assertIsNone(causal_rules.infer(ask(story.replace('prevents', bad), 'Mara pushing the lever',
                                                   'the motor starting', 'sufficient')))

    def test_observations_are_not_conditional_rules_or_counterfactuals(self):
        prefix = 'Zoe hits the panel. The panel shatters.'
        for story in (prefix, prefix+' If Zoe hits the panel, the panel shatters.',
                      'The panel shatters. If Zoe hits the panel, the door opens.'):
            with self.assertRaises(NeedsModel):
                route(ask(story))
        story = 'The panel shatters. If Zoe hits the panel, the panel does not shatter.'
        self.assertIsNone(causal_rules.infer(ask(story, kind='sufficient')))
        story = 'The panel does not shatter. If Zoe hits the panel, the panel shatters.'
        # An observed outcome cannot silently supply a causal premise.
        self.assertIsNone(causal_rules.infer(ask(story, kind='sufficient')))
        for bad in ('No one knows.', 'Zoe almost hits the panel.', 'A.', 'If B then C unless D.'):
            self.assertIsNone(causal_rules.infer(ask(bad+' If Zoe hits the panel, the panel shatters.', kind='sufficient')))

    def test_contradiction_in_an_observed_intermediate_or_an_alternative_blocks_prediction(self):
        story = ('Zoe hits the panel. The gate opens. If Zoe hits the panel, the gate does not open. '
                 'If the gate does not open, the panel shatters.')
        self.assertIsNone(causal_rules.infer(ask(story, kind='sufficient')))
        story = ('If Zoe hits the panel, the panel shatters. '
                 'If Zoe had not hit the panel, the panel would not have shattered. '
                 'If Zoe does not hit the panel, the panel shatters.')
        self.assertIsNone(causal_rules.infer(ask(story)))

    def test_annotation_cannot_be_used_as_a_new_label(self):
        for extra in ('If ZH, C.', 'If PS, C.', 'If ZH, not PS.'):
            line = 'If Zoe hits the panel (ZH), the panel shatters (PS). '+extra
            self.assertIsNone(causal_rules.infer(ask(line, kind='sufficient')))

    def test_double_negative_and_poll_qualifiers_never_match_by_substring(self):
        line = 'If Zoe hits the panel, the panel shatters (PS).'
        for bad in ('If Zoe does not not hit the panel, the panel shatters.',
                    'If Zoe hits the panel, the panel shatters (PS) probably.',
                    'If Zoe hits the panel, the panel shatters (PS) (PS).',
                    'If Zoe hits the panel, the panel shatters (unless protected).'):
            self.assertIsNone(causal_rules.infer(ask(bad, kind='sufficient')))
        self.assertIsNone(causal_rules.infer(ask(line, kind='sufficient').replace(
            'Give only', 'What would a majority say? Give only')))
