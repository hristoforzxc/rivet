"""Test shuffled word alignments against independent exhaustive permutation searches."""

from collections import Counter, defaultdict
from itertools import permutations
from random import Random
from unittest import TestCase

from rivet import analogies, calculation, lexicon


PROMPT = '''These phrases and their translations are in arbitrary order:
1. kal rö
2. den rö
3. kal mö
4. kal
A. house red
B. blue
C. house blue
D. car blue
Translate into English: den mö'''


def exhaustive(left, right):
    first = sorted({x for row in left for x in row})
    second = sorted({x for row in right for x in row})
    answers = defaultdict(set)
    for values in permutations(second):
        mapping = dict(zip(first, values, strict=True))
        candidate = Counter(tuple(sorted(mapping[x] for x in row)) for row in left)
        if candidate == Counter(tuple(sorted(row)) for row in right):
            for k, v in mapping.items():
                answers[k].add(v)
    return dict(answers) or None


class LexiconTests(TestCase):
    def test_both_query_directions_and_reordered_phrases(self):
        for query in ['den mö', 'red car']:
            result = calculation.inspect(PROMPT.replace('den mö', query))
            self.assertIsNone(result.value)
            self.assertEqual(result.facts['correspondences'], [
                {'numbered': 'den', 'possible_in_lettered': ['red']},
                {'numbered': 'mö', 'possible_in_lettered': ['car']},
            ])

    def test_exhaustive_small_graphs_preserve_ambiguity_and_repetitions(self):
        rng = Random(91)
        for _ in range(80):
            n = rng.randint(2, 5)
            left = [(x,) for x in range(n)]
            left += [tuple(rng.randrange(n) for _ in range(rng.randrange(1, 4))) for _ in range(rng.randrange(6))]
            right = [tuple(map(str, reversed(row))) for row in left]
            if rng.getrandbits(1) and len(right) > n:
                right[-1] = tuple('0' for _ in right[-1])
            rng.shuffle(right)
            self.assertEqual(lexicon.correspondences(left, right), exhaustive(left, right))

    def test_incomplete_search_is_inconclusive_even_after_first_solution(self):
        a, b = [('x',), ('y',), ('z',)], [('a',), ('b',), ('c',)]
        self.assertEqual(lexicon.correspondences(a, b), dict.fromkeys('xyz', set('abc')))
        self.assertIsNone(lexicon.correspondences(a, b, limit=3))
        self.assertIsNone(lexicon.correspondences(a, b[:2]))
        self.assertIsNone(lexicon.correspondences(a, b + [('c',)]))

    def test_no_alignment_for_incomplete_labels_or_extra_requests(self):
        for task in [PROMPT.replace('3.', '2.'), PROMPT.replace('D.', 'E.'), PROMPT + '\nExplain the answer.',
                     PROMPT + '\nTranslate back: red car', PROMPT.replace('1. kal rö', '1. ' + 'x ' * 13)]:
            self.assertIsNone(analogies.translate(task))

    def test_query_parts_are_observations_only(self):
        result = calculation.inspect(PROMPT.replace('kal rö', 'kälina').replace('den mö', 'kälitä'))
        self.assertIsNone(result.value)
        self.assertEqual(result.facts['query_parts'], [{'prefix': 'käli', 'labels': ['1']}])
        task = ('Translations:\n1. maga | I come\n2. mapara | I walk\n3. tuga | you come\n'
                'The symbol ʔ is a stop.\nTranslate into English: bagapara')
        self.assertEqual(analogies.translate(task).facts['by_column']['1'], [['apara', [2]]])
        self.assertIsNone(analogies.translate(task.replace('Translate', 'foga | he comes\nTranslate')))

    def test_conditional_letter_evidence_excludes_glosses_and_disagreements(self):
        task = ('Word | Related form | Gloss\nkiw | kaw | hen\nnik | nak | book\n'
                'yik | (3) | root\nFind the missing form (3).')
        result = analogies.masked(task)
        changes, = result.facts['equal_length_correspondences']
        self.assertEqual(changes['changes'], [{'position': 2, 'from': 'i', 'to': 'a', 'supporting_rows': [2, 3]}])
        self.assertIsNone(result.value)
        self.assertNotIn('equal_length_correspondences', analogies.masked(task.replace('nak', 'nuk')).facts)
