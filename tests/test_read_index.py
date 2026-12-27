"""Replay references must be reversible in every transmitted window."""

from copy import deepcopy
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from rivet import agent
from rivet.workspace import Workspace
from test_agent import call, outputs, Script


def reply(call, **result):
    return [call, dict(type='function_call_output', call_id=call['call_id'], output=agent._json(dict(ok=True, **result)))]


def read(number, source, start=0, path='src/анализ.py'):
    end = start + agent._PAGE_CHARS
    return reply(call(number, 'read', path=path, offset=start), text=source[start:end],
                 next_offset=end if end < len(source) else None)


def expand(data, previous):
    item = data.copy()
    if 'text_parts' in item:
        pieces = []
        for part in item.pop('text_parts'):
            if isinstance(part, str):
                pieces.append(part)
            else:
                a, b = part['text_slice']
                source = previous[part['read_result']]['text']
                if not 0 <= a < b <= len(source):
                    raise ValueError('Not a valid read slice')
                pieces.append(source[a:b])
        item.pop('join')
        item['text'] = ''.join(pieces)
    for ref, field in [('whole_file_in_read_result', 'text'), ('matches_in_result', 'matches'),
                       ('files_in_result', 'files')]:
        if ref in item:
            item[field] = previous[item.pop(ref)][field]
    return item


class ReadIndexTests(unittest.TestCase):
    source = ''.join(f'номер {i}: line Ω "🌿"\r\n' for i in range(2400))
    context = [dict(role='user', content='Initial workspace snapshot:\n{}'), dict(role='user', content='Inspect')]

    def project(self, turns):
        before = deepcopy(turns)
        context, replay = agent._request_history(deepcopy(self.context), turns)
        self.assertEqual(self.context, context)
        self.assertEqual(turns, before)
        previous = {}
        flat = [item for turn in turns for item in turn]
        for item, original in zip(replay, flat, strict=True):
            if item['type'] != 'function_call_output':
                self.assertEqual(item, original)
                continue
            self.assertEqual(item['call_id'], original['call_id'])
            value = json.loads(item['output'])
            self.assertEqual(expand(value, previous), json.loads(original['output']))
            previous[item['call_id']] = value
        return previous

    def test_left_right_contained_and_boundary_sharing(self):
        for offsets in [(0, 600), (1775, 5), (50, 50), (33500, 35500)]:
            with self.subTest(offsets=offsets):
                data = self.project([read(i, self.source, offset) for i, offset in enumerate(offsets)])
                self.assertIn('text', data['call_0'])
                self.assertIn('text_parts', data['call_1'])
        self.assertIn('text', self.project([read(0, self.source), read(1, self.source, 16000)])['call_1'])

    def test_short_tail_excerpts_are_kept_literal(self):
        starts = (len(self.source) - 1250, len(self.source) - 1140)
        replies = self.project([read(i, self.source, offset) for i, offset in enumerate(starts)])
        for i, offset in enumerate(starts):
            self.assertEqual(replies[f'call_{i}']['text'], self.source[offset:])

    def test_changed_text_and_different_paths_have_independent_copies(self):
        changed = self.source[:501] + 'x' + self.source[502:]
        data = self.project([read(1, self.source, 100), read(2, changed, 100),
                             read(3, changed, 100, 'second.py'), read(4, changed, 110)])
        self.assertTrue(all('text' in data['call_' + str(i)] for i in (1, 2, 3)))
        self.assertEqual(data['call_4']['text_parts'][0]['read_result'], 'call_2')

    def test_no_missing_references_after_eviction_or_changed_pages(self):
        rng = Random(101)
        for _ in range(15):
            turns = []
            for i in range(9):
                value = self.source
                if i % 3 == 0:
                    k = rng.randrange(len(value))
                    value = value[:k] + 'α' + value[k+1:]
                turns.append(read(i, value, rng.randrange(len(value))))
            for start in range(len(turns)):
                self.project(turns[start:])

    def test_duplicate_ids_are_never_used_as_references(self):
        turns = [read(i, self.source) for i in (1, 2, 1)]
        _, replay = agent._request_history(self.context, turns)
        self.assertEqual(replay, sum(turns, []))

    def test_search_and_listing_require_same_query_offset_and_result(self):
        for action, field in [('files', 'files'), ('search', 'matches')]:
            def listing(n, query='a', offset=0, suffix=''):
                entries = [f'abcd_{i}.py{suffix}' for i in range(100)]
                if field == 'matches':
                    entries = [dict(line=1, text='a', path=p, read_offset=0) for p in entries]
                return reply(call(n, action, query=query, offset=offset), **{field: entries}, next_offset=100)
            rows = self.project([listing(1), listing(2), listing(3, offset=20), listing(4, query='b'),
                                 listing(5, suffix='x'), listing(6, suffix='x')])
            self.assertEqual(rows['call_2'][field + '_in_result'], 'call_1')
            self.assertEqual(rows['call_6'][field + '_in_result'], 'call_5')
            self.assertTrue(all(field in rows['call_' + str(k)] for k in [1, 3, 4, 5]))

    def test_real_tool_budget_and_untrusted_data_remain_intact(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'text.txt'
            path.write_bytes(self.source.encode())
            turns = [[call(i, 'read', path=path.name, offset=i * 100)] for i in range(1, 8)]
            client = Script(*turns, 'OK')
            result = agent.solve(Workspace(Path(tmp)), 'Inspect.', client=client, limit=8)
            self.assertEqual(result['calls'], 8)
            last = client.requests[-1]
            self.assertIn('Older tool rounds were omitted', last['instructions'])
            out = outputs(last)
            uncompressed = deepcopy(last)
            self.assertNotIn('call_1', out)
            previous = {}
            for key, data in out.items():
                start = int(key.split('_')[-1]) * 100
                self.assertEqual(expand(data, previous)['text'], self.source[start:start+agent._PAGE_CHARS])
                previous[key] = data
            for item in uncompressed['input']:
                if item.get('type') == 'function_call_output':
                    item['output'] = agent._json(expand(json.loads(item['output']), out))
            self.assertLess(len(agent._json(last)), len(agent._json(uncompressed)) // 2)
            self.assertEqual(path.read_bytes(), self.source.encode())
