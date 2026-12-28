"""Evidence across tables and the boundaries of a tentative one-record-per-source join."""

from itertools import combinations, permutations
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rivet import record_linkage as linkage
from rivet.agent import solve
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


LEFT = ('record_id,first_name,last_name,phone,email,date_of_birth,service_address\r\n'
        'a,Sara,Weiss,123-456-7890,SARA@example.org,1994-08-13,"33 Bay Street, Apt 4"\r\n'
        'b,Sam,Weiss,123-456-7890,sam@example.org,1994-08-13,"33 Bay Street, Apt 4"\r\n'
        'c,Vika,Novak,555-444-3210,,1979-02-27,144 Pine Blvd\r\n'
        'd,Old,Friend,,,,\r\n')
RIGHT = ('id\tlast_first_name\temail_address\tphone_number\tdob\tbilling_address\n'
         '1\tWeiss, Sam\tSAM@example.org\t+1 (123) 456-7890\t08/13/94\t33 Bay St. Apt 4\n'
         '2\tWeiss, Sara\t\t1234567890\tAug 13, 1994\t33 Bay St Apt 4\n'
         '3\tNovak, Vika\t\t\t02/27/1979\t144 Pine Boulevard\n'
         '4\tWeiss, Sabrina\t\t1234567890\t\t33 Bay St Apt 4\n')
TASK = 'Match records across all the tables and group rows belonging to the same person. Write groups.json.'


def fitted(**tables):
    data = list(tables.items())
    return linkage.fit(data, lambda: None)


def together(proposal):
    clusters = {}
    for file, refs in proposal.group_ids.items():
        for row, key in enumerate(refs):
            clusters.setdefault(key, set()).add((file, row))
    return {frozenset(v) for v in clusters.values() if len(v) > 1}


class LinkageTests(TestCase):
    def test_shared_household_and_siblings_stay_distinct(self):
        proposal = fitted(**{'one.csv': LEFT, 'two.tsv': RIGHT})
        self.assertEqual(together(proposal), {frozenset({('one.csv', a), ('two.tsv', b)})
                                               for a, b in [(0, 1), (1, 0), (2, 2)]})
        details = proposal.summary()
        self.assertEqual(details['group_sizes'], {1: 2, 2: 3})
        self.assertNotIn('Weiss', str(details))
        self.assertNotIn('example.org', str(details))
        self.assertNotIn('Weiss', str(proposal))

    def test_distinct_sources_can_bridge_without_a_common_key(self):
        files = {'a.csv': 'id,serial_number,model\n1,DF-920201,Z\n2,DF-920202,X\n',
                 'b.csv': 'id,serial_number,sku\n1,DF920202,abc32001\n2,DF920201,abc32002\n',
                 'c.csv': 'id,sku,description\n1,abc32002,aaa\n2,abc32001,bbb\n'}
        expected = {frozenset({('a.csv', i), ('b.csv', 1-i), ('c.csv', i)}) for i in range(2)}
        for order in permutations(files):
            self.assertEqual(together(fitted(**{path: files[path] for path in order})), expected)

    def test_conflict_cannot_be_hidden_by_a_bridge_or_by_input_order(self):
        items = {'a.csv': 'id,serial_number,sku\n1,AAAA1111,SKU10001\n',
                 'b.csv': 'id,serial_number,barcode\n2,AAAA1111,barcode50001\n',
                 'c.csv': 'id,sku,barcode\n3,SKU10002,barcode50001\n'}
        for order in permutations(items):
            proposal = fitted(**{path: items[path] for path in order})
            self.assertFalse(any(len(group) > 2 for group in together(proposal)))

    def test_missing_shared_or_equally_compelling_keys_never_force_a_match(self):
        for row in ('n/a,', '00000000,', 'unknown,', ',Sam', '123456789,Sam'):
            src = 'id,phone,first_name\n'
            item = fitted(**{'a.csv': src + f'1,{row}\n2,{row}\n', 'b.csv': src + f'1,{row}\n'})
            self.assertFalse(together(item), row)
        text = 'id,serial_number,sku\n1,AAAA1111,SKU10001\n'
        extra = text + '2,AAAA1111,SKU10001\n'
        self.assertFalse(together(fitted(**{'a.csv': text, 'b.csv': extra})))

    def test_disqualify_invalid_inputs_before_suggesting_a_join(self):
        for bad in ('', 'id,id,serial\n1,1,239485\n', 'id,serial\n1,AAA001\n1,BBB002\n',
                    'id,serial\n1,AAA001\n2\n', 'id,serial\n1,AAA001\n,BBB002\n', 'id,serial\n1,"x'):
            with self.subTest(table=bad), self.assertRaises(ValueError):
                fitted(**{'bad.csv': bad, 'other.csv': LEFT})

    def test_cancellation_has_no_partial_results(self):
        def stop():
            raise TimeoutError('Finished')
        with self.assertRaises(TimeoutError):
            linkage.fit([('a.csv', LEFT), ('b.tsv', RIGHT)], stop)

    def test_only_cross_table_matching_requests_trigger_the_proposal(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / 'first.csv').write_bytes(LEFT.encode())
        (root / 'second.tsv').write_bytes(RIGHT.encode())
        ws = Workspace(root)
        out = ('groups.json',)
        for task, paths, seconds in [('Count rows. Write groups.json.', out, 100),
                                     ('Group rows by value. Write groups.json.', out, 100),
                                     ('Do not '+TASK, out, 100),
                                     (TASK, (), 200), (TASK, out, 5),
                                     ('> ' + TASK, out, 200)]:
            self.assertIsNone(linkage.detect(ws, task, paths, lambda: seconds), task)
        match = linkage.detect(ws, TASK, out, lambda: 100)
        self.assertEqual(len(together(match)), 3)
        self.assertFalse(ws.changes())

    def test_audit_separates_invalid_keys_from_source_conflicts(self):
        proposal = fitted(**{'source-one.csv': LEFT, 'source-two.tsv': RIGHT})
        a = dict(source='one', record_id='a')
        b = dict(file='source-two.tsv', row_id=2)
        c = dict(path='one', id='c')
        value = dict(groups=[dict(group_id=1, members=[a, b]), dict(group_id=1, members=[a, c]),
                             dict(group_id=2, members=[dict(file='two', id=100)]), []])
        self.assertEqual(proposal.audit(value), dict(referenced=5, omitted=5, repeated=1,
                         unknown=1, empty_groups=1, repeated_group_ids=1,
                         groups_without_distinct_sources=1, unresolved_sources=0))
        ambiguous = proposal.audit([[dict(source='source', id='a'), b]])
        self.assertIsNone(ambiguous['omitted'])
        self.assertEqual(ambiguous['unresolved_sources'], 1)
        self.assertEqual(proposal.audit([])['omitted'], 8)
        for other in (None, {}, [1], [a], [[2]], [[dict(a, path='two')]], [[dict(a, id=1)]]):
            self.assertIsNone(proposal.audit(other))

    def test_limits_are_checked_before_building_an_unbounded_index(self):
        with patch.object(linkage, '_MAX_ROWS', 7), self.assertRaises(ValueError):
            fitted(**{'one.csv': LEFT, 'two.tsv': RIGHT})
        with patch.object(linkage, '_MAX_CHARS', 4), self.assertRaises(ValueError):
            fitted(**{'one.csv': LEFT, 'two.tsv': RIGHT})
        rows = 'id,email\n' + ''.join(f'{n},shared@example.org\n' for n in range(1000))
        fit = fitted(**{'a.csv': rows, 'b.csv': rows})
        self.assertFalse(together(fit))
        self.assertEqual(fit.ignored_blocks, 1)

    def test_transposition_suffix_and_household_mail_are_not_strong_ids(self):
        self.assertTrue(linkage._transposed('Agnes', 'Agnse'))
        self.assertFalse(linkage._transposed('Alice', 'Ali'))
        self.assertFalse(linkage._transposed('Agnes', 'Angesx'))
        self.assertFalse(linkage._transposed('Agnes', 'Agnes'))
        self.assertFalse(linkage._transposed('Agnes', 'Agned'))
        for left, right in [('id,email\n1,family@example.org\n2,family@example.org\n',
                             'id,email\n1,family@example.org\n'),
                            ('id,tax_id\n1,ABC123456\n', 'id,tax_id_last4\n1,3456\n')]:
            self.assertFalse(together(fitted(**{'a.csv': left, 'b.csv': right})))
        rows = {'a.csv': 'id,tax_id,given_name\n1,ABC123456,Marina\n',
                'b.csv': 'id,tax_id_last4,given_name\n1,3456,Marian\n'}
        self.assertEqual(len(together(fitted(**rows))), 1)
        rows['b.csv'] = rows['b.csv'].replace('3456', '3457')
        self.assertFalse(together(fitted(**rows)))

    def test_joint_assignment_can_resolve_a_local_tie_without_forcing_a_global_tie(self):
        sources = [0, 0, 1, 1]
        items = [{}, {}, {}, {}]
        edges = {(0, 2): 15, (0, 3): 15, (1, 2): 16, (1, 3): 14}
        result = linkage._joint(range(4), items, sources, (), edges)
        self.assertEqual(result, {0: 0, 1: 1, 2: 1, 3: 0})
        for value in (15, 16, 17):
            edges[1, 3] = value
            self.assertEqual(linkage._joint(range(4), items, sources, (), edges), dict(enumerate(range(4))))

    def test_subset_optimizer_agrees_with_full_partition_enumeration(self):
        def partitions(n):
            if not n:
                yield []
                return
            for groups in partitions(n-1):
                yield groups + [(n-1,)]
                for i in range(len(groups)):
                    yield groups[:i] + [groups[i] + (n-1,)] + groups[i+1:]

        rng = Random(7192)
        for n in range(2, 7):
            forms = list(partitions(n))
            for _ in range(12):
                choices = [[] for _ in range(n)]
                weights, bits = {}, {}
                for size in range(1, n+1):
                    for group in combinations(range(n), size):
                        mask = sum(1 << i for i in group)
                        bits[group] = sum(1 << (i*n+j) for i, j in combinations(group, 2))
                        weights[group] = rng.randrange(-2, 10) if size > 1 else 0
                        choices[group[0]].append((mask, weights[group], bits[group]))
                scores = [(sum(weights[g] for g in p), sum(bits[g] for g in p)) for p in forms]
                close = max(scores)[0] - 1
                consensus = -1
                for score, relations in scores:
                    if score >= close:
                        consensus &= relations
                self.assertEqual(linkage._consensus(choices, (1 << n)-1), consensus)


GENERATE = """import csv, json
from pathlib import Path
groups = {}
for name, sep, key in [('one.csv', ',', 'record_id'), ('two.tsv', '\\t', 'id')]:
    with open(name, newline='') as stream:
        reader = csv.DictReader(stream, delimiter=sep)
        for row, g in zip(reader, group_ids[name], strict=True):
            groups.setdefault(g, []).append(dict(source=name, record_id=row[key]))
Path('groups.json').write_text(json.dumps(list(groups.values())))
"""
CHECK = """import json
from pathlib import Path
assert 'group_ids' not in globals()
groups = json.loads(Path('groups.json').read_text())
assert sorted(len(g) for g in groups) == [1,1,2,2,2]
assert sorted(row['record_id'] for g in groups for row in g) == list('1234abcd')
"""
FULL = TASK + ' Each input record must appear exactly once.'


class LinkageIntegration(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.table = self.root / 'one.csv'
        self.table.write_bytes(LEFT.encode())
        (self.root / 'two.tsv').write_bytes(RIGHT.encode())
        self.ws = Workspace(self.root)

    def run_agent(self, *turns, task=FULL, execute=True):
        self.client = Script(*turns)
        self.events = []
        result = solve(self.ws, task, client=self.client, execute=execute, limit=len(turns),
                       seconds=90, emit=self.events.append)
        snap = self.client.requests[0]['input'][-2]['content']
        self.initial = json.loads(snap.split('\n', 1)[1])
        return result

    def generate(self, code=GENERATE, check=CHECK):
        return [call(1, 'generate', path='groups.json', code=code, check=check)]

    def test_end_to_end_hints_are_available_only_in_generation(self):
        result = self.run_agent(self.generate(), 'Done')
        self.assertTrue(result['verified'], result)
        report = outputs(self.client.requests[1])['call_1']['partition_audit']['groups.json']
        self.assertEqual(report.pop('referenced'), 8)
        self.assertFalse(any(report.values()))
        note = self.initial['record_matches']
        self.assertEqual(note['group_sizes'], {'1': 2, '2': 3})
        self.assertNotIn('Weiss', str(note))
        self.assertIn('group_ids', self.client.requests[0]['instructions'])
        self.assertIn('record_matches', {event['kind'] for event in self.events})
        self.assertTrue(self.ws.staged('groups.json'))
        self.assertFalse((self.root / 'groups.json').exists())
        self.ws.apply()
        self.assertEqual(self.table.read_bytes(), LEFT.encode())
        self.ws.undo()
        self.assertFalse((self.root / 'groups.json').exists())

    def test_check_is_required_even_with_complete_bookkeeping(self):
        result = self.run_agent(self.generate(check=None), 'Done')
        self.assertFalse(result['verified'])
        self.assertEqual(result['verification'], 'not_run')

    def test_outdated_hints_are_discarded_before_use(self):
        def changed(_):
            self.table.write_bytes(LEFT.replace('Weiss', 'Green').encode())
            return self.generate()
        result = self.run_agent(changed, 'New source')
        self.assertFalse(result['verified'])
        self.assertIn('changed', outputs(self.client.requests[1])['call_1']['error'])
        self.assertFalse(self.ws.changes())

    def test_table_versions_are_checked_on_copied_bytes(self):
        check = self.ws.check
        def race(*args, **kwargs):
            self.table.write_bytes(LEFT.replace('Weiss', 'Green').encode())
            return check(*args, **kwargs)
        with patch.object(self.ws, 'check', side_effect=race):
            result = self.run_agent(self.generate(), 'New source')
        self.assertFalse(result['verified'])
        self.assertIn('error', outputs(self.client.requests[1])['call_1'])
        self.assertFalse(self.ws.changes())

    def test_incomplete_partition_cannot_pass_with_an_unrelated_check_or_manual_edit(self):
        empty = "open('groups.json', 'w').write('[]')"
        for turn in (self.generate(empty, 'assert True'), [edit(1, 'groups.json', '[]', check='assert True')]):
            result = self.run_agent(turn, 'Not complete')
            self.assertFalse(result['verified'])
            self.assertFalse(self.ws.changes())
            self.assertIn('omitted=8', outputs(self.client.requests[1])['call_1']['error'])
        result = self.run_agent(self.generate(empty, 'assert True'), self.generate(), 'Corrected')
        self.assertTrue(result['verified'], result)

    def test_no_full_partition_inferred_for_filtered_or_multiple_outputs(self):
        for task, outs in ((TASK, ['groups.json']), (FULL+' Omit singletons.', ['groups.json']),
                           (FULL, ['a.json', 'b.json']), (TASK+' Do not include all rows.', ['groups.json'])):
            self.assertFalse(linkage.detect(self.ws, task, outs, lambda: 80).require_complete)
        result = self.run_agent(self.generate("open('groups.json', 'w').write('[]')", 'assert True'), 'Done',
                                task=TASK+' Include only matched pairs with the same postal code.')
        self.assertTrue(result['verified'])
        self.assertEqual(outputs(self.client.requests[1])['call_1']['partition_audit']['groups.json']['omitted'], 8)

    def test_disallowed_execution_does_not_build_a_join(self):
        with patch.object(linkage, 'fit') as fit:
            for execute, task in ((False, FULL), (True, 'Do not execute code.\n'+FULL), (True, '> '+FULL)):
                self.run_agent('OK', 'OK', execute=execute, task=task)
                self.assertNotIn('record_matches', self.initial)
            fit.assert_not_called()

    def test_generation_payload_must_match_a_bounded_input_snapshot(self):
        proposal = fitted(**{'one.csv': LEFT, 'two.tsv': RIGHT})
        opts = dict(verify=True, expected_versions=proposal.versions, capture='groups.json',
                    group_ids=proposal.group_ids)
        for patch_opts in (dict(capture=None), dict(verify=False), dict(expected_versions=None),
                           dict(question='ask'), dict(inferred_rules=[{}]),
                           dict(group_ids={'one.csv': [1], 'bad.tsv': [1]})):
            with self.assertRaises(ValueError):
                self.ws.check('pass', **(opts | patch_opts))
        for value in (None, [], [True], [0], [128001], [1]*128000, ['1']):
            with self.assertRaises(ValueError):
                self.ws.check('pass', **(opts | dict(group_ids=proposal.group_ids | {'one.csv': value})))
