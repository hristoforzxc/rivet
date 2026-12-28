"""Separate observations about a speaker from their actual claims."""

from random import Random
from unittest import TestCase

from rivet import calculation


class SpeakerContext(TestCase):
    header = 'Each person always tells the truth or always lies. '

    def test_neutral_narration_never_changes_an_answer(self):
        rng = Random(291)
        people = ['Sam', 'June', 'Lex', 'Eliza', 'Noor', 'Charlie']
        for _ in range(100):
            truth = {name: rng.choice((True, False)) for name in people}
            lines = [people[0] + (' tells the truth.' if truth[people[0]] else ' lies.')]
            for a, b in zip(people, people[1:]):
                lines.append(f'{b} says {a} ' + ('tells the truth.' if truth[a] == truth[b] else 'lies.'))
            rng.shuffle(people)
            expected = ', '.join('yes' if truth[n] else 'no' for n in people)
            questions = ' '.join(f'Does {n} tell the truth?' for n in people)
            lines.extend([f'{people[0]} saw a ferry.', f'{people[1]} thinks their friend is lying.',
                          f'{people[2]} suspects that {people[0]} is telling the truth.'])
            rng.shuffle(lines)
            result = calculation.inspect(self.header + ' '.join(lines) + ' ' + questions)
            self.assertEqual(result.value, expected)
            self.assertEqual(result.facts['observations'], 3)

    def test_do_not_swallow_quotes_or_mixed_assertions(self):
        for extra in ('Alex says that Kim saw a ferry', 'Alex thinks Sam is lying and lies',
                      'Alex may tell the truth', 'Alex saw a plane and tells the truth'):
            self.assertIsNone(calculation.inspect(self.header + 'Alex lies. ' + extra + '. Does Alex tell the truth?'))
        self.assertIsNone(calculation.inspect(self.header + 'Alex saw a train. Does Alex tell the truth?'))
