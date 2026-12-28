"""Unlabelled glosses, repeated headers, separate requests and independent lists."""

from unittest import TestCase

from rivet import analogies, calculation, lexicon


class ExtendedTables(TestCase):
    def test_separate_query_requires_matching_named_columns(self):
        task = ('Here are words and translations:\nSmall | Large |\nani | anni | sun\n'
                'bro | brro | wind\nrit | riit | hill\nGive the Large forms of the following Small words:\n'
                'aka | private gloss\nGive only the final answer.')
        item = calculation.inspect(task)
        self.assertIsNone(item.value)
        self.assertTrue(item.facts['query_after_table'])
        self.assertEqual(item.facts['column'], 2)
        self.assertEqual(item.facts['similar_rows'][0]['pair'], ['ani', 'anni'])
        self.assertNotIn('private', item.message())
        for change in [task.replace('the Large', 'the Huge'), task.replace('the Large', 'the Small'),
                       task.replace('aka', 'ani'), task + '\nAlso provide a story.', task.replace('aka', 'a b')]:
            self.assertIsNone(analogies.masked(change))

    def test_repeated_headers_and_inferred_base_require_spelling_support(self):
        header = '| | Left dialect | Right dialect\n'
        body = 'tala | he cooks | tatala | talala\nkao | you walk | kakao | kaoo\nviu | we see | viviu | viuu\n'
        task = header + body + 'Find the missing form (1).\n' + header + 'talo | she cooks | (1) | (2)'
        item = analogies.masked(task)
        self.assertIsNone(item.value)
        self.assertIn('assumption', item.facts)
        self.assertEqual(item.facts['row_including_header'], 5)
        self.assertEqual([r['pair'] for r in item.facts['similar_rows']], [['tala', 'tatala']])
        for change in [task.replace('viuu', 'ook'), header + task, task.replace('talo |', 'talo pol |'),
                       task.replace(' | viuu', ''), task.replace('Left dialect', 'Own form')]:
            self.assertIsNone(analogies.masked(change))

    def test_nearby_internal_pairs_retain_combining_marks(self):
        task = ('word | plural | translation\nžāmnu | žamni | cat\npelo | pelon | tree\n'
                'kāmre | (3) | bird\nFind the missing form (3).')
        item = analogies.masked(task)
        self.assertIsNone(item.value)
        self.assertEqual(item.facts['similar_rows'][0]['shared_segments'], ['ām'])
        self.assertIsNone(analogies.masked(task.replace('kāmre', 'kamre')))

    def test_shuffled_blocks_constrain_the_entire_alignment(self):
        left = [('a',), ('b',), ('c',), ('d',)]
        right = [('one',), ('two',), ('three',), ('four',)]
        self.assertEqual(lexicon.correspondences(left, right, blocks=[0, 0, 1, 1]),
                         dict(a={'one', 'two'}, b={'one', 'two'}, c={'three', 'four'}, d={'three', 'four'}))
        self.assertIsNone(lexicon.correspondences(left, right, blocks=[0]))
        self.assertIsNone(lexicon.correspondences([('x',), ('x',), ('y',), ('z',)],
                                                  [('a',), ('b',), ('a',), ('c',)], blocks=[0, 0, 1, 1]))
        task = ('Translations in arbitrary order:\n1. a\n2. b\nA. one\nB. two\nMore in arbitrary order:\n'
                '3. c\n4. d\nC. three\nD. four\nTranslate into English: b c')
        item = calculation.inspect(task)
        self.assertIsNone(item.value)
        self.assertEqual(item.facts['paired_blocks'][1], dict(numbers=['3', '4'], letters=['C', 'D']))
        self.assertEqual(item.facts['correspondences'][0]['possible_in_lettered'], ['one', 'two'])
        for invalid in [task.replace('C.', 'A.'), task.replace('2. b\n', ''), task.replace('4. d', '5. d')]:
            self.assertIsNone(analogies.translate(invalid))
