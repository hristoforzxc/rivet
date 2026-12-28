"""Inflection, ambiguity and ownership in mixed inventories."""

from collections import Counter
from random import Random
from unittest import TestCase

from rivet import quantities


class QuantityWords(TestCase):
    def test_variants_and_ambiguous_compounds(self):
        for name in ('cod', 'seahorses', 'rhinoceroses', 'walruses', 'mice', 'oxen', 'wolves', 'geese',
                     'butterflies', 'aardvarks', 'harbor seals', 'sea snails', 'octopi', 'hummingbirds'):
            self.assertEqual(quantities.category(name), 'animals/insects', name)
        for name in ('guzhengs', 'sarods', 'flugelhorns', 'cor anglais', 'violins, cellos'):
            self.assertEqual(quantities.category(name), 'musical instruments', name)
        self.assertEqual(quantities.category('Ford Model T cars'), 'cars')
        for name in ('bass', 'rubber seals', 'stuffed parrots', 'toy horses', 'imitation apples', 'model cars',
                     'seals, mandarins', 'cod oil', 'mice, keyboards', 'wax seal', 'unknowns'):
            self.assertIsNone(quantities.category(name), name)

    def test_mixed_inventories_keep_noun_counts_and_owners_separate(self):
        random = Random(916)
        nouns = {'fruits': ['lychees', 'persimmons', 'cherries'],
                 'musical instruments': ['guzhengs', 'oboes', 'bass guitars'],
                 'animals/insects': ['mallards', 'cobras', 'newts', 'kingsnakes', 'donkeys', 'tortoises',
                                     'macaws', 'narwhals', 'sloths', 'seals', 'snails', 'fish']}
        for _ in range(100):
            rows, totals = [], Counter()
            for i in range(24):
                kind = random.choice(list(nouns))
                count = random.randrange(1, 500)
                owner = 'My friend has' if i % 4 == 0 else 'I have'
                rows.append(f'{owner} {count} {random.choice(nouns[kind])}.')
                if owner == 'I have':
                    totals[kind] += count
            a, b = random.sample(list(nouns), 2)
            rows.append(f'What is the absolute difference between the number of {a} and {b} that I have?')
            item = quantities.holdings(' '.join(rows))
            self.assertEqual(item.facts['subtotals'], dict(totals))
            self.assertEqual(item.value, str(abs(totals[a] - totals[b])))
