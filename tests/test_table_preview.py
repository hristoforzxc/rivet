"""Incomplete physical lines, quoted records and schema drift in short previews."""

from unittest import TestCase
from unittest.mock import patch

from rivet import agent, table_preview as table


class TabularSampleTests(TestCase):
    def test_quotes_multiple_lines_blank_rows_and_column_numbers(self):
        rows = '\ufeffid;value;description\r\n001;3;"a\r\nb"\r\n1;;plain\r\n\r\n0;0\r\n'
        self.assertEqual(table.sample('rows.CSV', rows), {
            'delimiter': ';', 'first_width': 3, 'following_width_counts': {0: 1, 2: 1, 3: 2},
            'multiline': True, 'blank_columns_1based': [2], 'leading_zero_columns_1based': [1],
        })
        self.assertEqual(table.sample('a.tsv', 'aa\taa\n"1,2"\t3\n'), {
            'delimiter': '\t', 'first_width': 2, 'following_width_counts': {2: 1}, 'repeated_first_fields': True})

    def test_straddling_crlf_or_multiline_quote_never_adds_a_partial_row(self):
        base = 'id,text\r\n1,some\r\n'
        rows = base + '2,"two\r\nlines"\r\n3,a\r\n'
        for end in range(len(base), len(rows) - len('3,a\r\n')):
            with self.subTest(end=end), patch.object(table, '_WINDOW', end):
                self.assertEqual(table.sample('a.csv', rows)['following_width_counts'], {2: 1})
        self.assertEqual(table.sample('a.csv', rows.rstrip())['following_width_counts'], {2: 3})

    def test_json_shapes_only_and_explicit_nulls(self):
        source = '{"a":null,"b":1}\n{"b":2,"a":[]}\n{"secret":{"PRIVATE":"a"}}\n'
        self.assertEqual(table.sample('x.jsonl', source), {
            'objects': 3, 'different_keys_from_first': 1, 'with_nested_values': 2, 'with_null': 1})
        for extra in ['{}x', '[]', '{"x":Infinity}', '{"x":0,"x":2}', '{"deep":{"a":1,"a":1}}', '[' * 2000]:
            self.assertIsNone(table.sample('x.ndjson', source + extra))
        self.assertEqual(table.sample('x.ndjson', source * 300)['objects'], 128)

    def test_unknown_formats_and_unsafe_dialect_guesses(self):
        for source in ['one\ntwo', 'x,y;z\n1,2;3\n', 'a,b\n', ','.join('x'*97) + '\n1,2', '"unclosed,quote']:
            self.assertIsNone(table.sample('a.csv', source))
        self.assertIsNone(table.sample('a.txt', 'id,data\n1,2'))
        self.assertIsNone(table.sample('a.jsonl', 'x' * 1_000_000))

    def test_snapshot_bounds_and_no_raw_values_beyond_the_original_prefix(self):
        body = 'id,category,note\n' + '123,x,-\n' * 4 + '007,PRIVATE,\n' * 800
        snap = {'contents': {}}
        space = agent._PRELOAD_CHARS
        for i in range(10):
            space = agent._load_text(snap, f'{i}.csv', body, space, preview_data=True)
        self.assertNotIn('PRIVATE', agent._json(snap))
        self.assertEqual(len(snap['data_previews']), 4)
        for preview in snap['data_previews'].values():
            self.assertEqual(preview['sample']['following_width_counts'], {3: 128})
            self.assertEqual(preview['sample']['leading_zero_columns_1based'], [1])
            self.assertEqual(preview['sample']['blank_columns_1based'], [3])
        self.assertLessEqual(len(agent._json(snap['data_previews'])), agent._PRELOAD_CHARS - space)
        self.assertLessEqual(agent._PRELOAD_CHARS - space, 4000)
