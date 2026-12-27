from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import paired


def digest(data):
    text = json.dumps(data, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, data):
    if path.name != 'summary.json':
        data.pop('id', None)
        data['id'] = digest(data)
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def cost(n, reruns=0):
    return dict(attempts=n, calls=n, retries=0, reruns=reruns, input=3 * n, output=n,
                seconds=1.5 * n, effort={'medium': n} if n else {})


class PairedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'study'
        self.csv = self.root.parent / 'trace.csv'
        (self.root / 'attempts').mkdir(parents=True)
        (self.root / 'scores').mkdir()
        products = ('opencode', 'freehand', 'rivet')
        # Keep plan order distinct from sorted attempt filenames.
        slots = [dict(task='workshop-cards', suite='workshop', repeat=i, product=p,
                      key=f'workshop-cards-{i}-{p}') for i in (2, 1) for p in products]
        self.plan = dict(schema=2, kind='pilot', tasks={'workshop-cards': digest('cards')}, slots=slots,
                         model='gpt-6.2-sol', sent_effort=None, observed_effort_required='medium',
                         seconds=240, calls=10, output=8192, python_sha256=digest('python'))
        write(self.root / 'plan.json', self.plan)
        # Repeat one is incomplete. Repeat two has a snapshot outage, then a valid loss.
        self.attempt('rivet', 'pass', repeat=1)
        self.attempt('rivet', 'infra', 'snapshot_io', files=None, snapshot_error='snapshot_io')
        self.attempt('rivet', 'budget', 'call_limit', 2,
                     client=dict(code=1, final=False, timeout=False, detail='budget'))
        self.attempt('opencode', 'fail', 'AssertionError at test line 2')
        self.attempt('freehand', 'pass')
        suite = dict(planned=2, matched=1, tasks=1, full_size=False, products={}, pairs={})
        for product in products:
            won = int(product == 'freehand')
            matched = cost(1, reruns=1 if product == 'rivet' else 0)
            suite['products'][product] = dict(passed=won, rate=float(won), median=1.5, p95=1.5, cost=matched)
            if product != 'rivet':
                suite['pairs'][product] = dict(wins=0, losses=won, ties=1 - won, delta=-won,
                                               delta_pp=-100.0 if won else 0.0, p=None)
        self.summary = dict(kind='pilot', id=self.plan['id'], complete=False, lead=False, valid=4,
                            planned=6, infra=1, infra_by_reason={'snapshot_io': 1}, totals=cost(5, 1),
                            costs=dict(rivet=cost(3, 1), opencode=cost(1), freehand=cost(1)),
                            suites={'workshop': suite})
        self.publish()

    def attempt(self, product, status, reason='', number=1, repeat=2, **changes):
        key = f'workshop-cards-{repeat}-{product}'
        name = f'{key}.{number:05}.json'
        event = dict(attempts=[{'http': 200}], model=self.plan['model'], effort='medium',
                     sent_effort=None, max_output_tokens=8192, completed=True, reason='', failure=None,
                     usage=dict(input_tokens=3, output_tokens=1))
        row = dict(key=key, plan=self.plan['id'], attempt=number, elapsed=1.5,
                   api=dict(input=3, output=1, events=[event], calls=1, reason='', failure=None),
                   client=dict(code=0, final=True, timeout=False, detail=''),
                   files={'solution.py': 'raise RuntimeError("Не исполнять")'})
        row.update(changes)
        write(self.root / 'attempts' / name, row)
        write(self.root / 'scores' / name, dict(submission=row['id'], status=status, reason=reason))

    def publish(self):
        write(self.root / 'summary.json', self.summary)
        write(self.root / 'audit.json', dict(plan=self.plan['id'], summary=digest(self.summary),
                                            attempts=self.summary['totals']['attempts'], valid=self.summary['valid'],
                                            at='2026-12-22T21:04:26+00:00'))

    def run_cli(self, path, expected, *, option='--csv', costs=False):
        out, err = io.StringIO(), io.StringIO()
        args = [str(self.root), option, str(path)]
        if costs:
            args.append('--costs')
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = paired.main(args)
            except SystemExit as exc:
                code = exc.code
        self.assertEqual(code, 0 if expected else 1, err.getvalue())
        if not expected:
            self.assertEqual(out.getvalue(), '')
            self.assertIn('Ошибка сверки:', err.getvalue())
        return out.getvalue()

    def check_csv(self, expected, *, costs=False):
        def snapshot():
            return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.parent.rglob('*') if p.is_file()}

        before = snapshot()
        out = self.run_cli(self.csv, expected, option='--verify-csv', costs=costs)
        self.assertEqual(snapshot(), before)
        return out

    def test_matched_only_with_all_attempt_costs_and_exclusive_export(self):
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        out = self.run_cli(self.csv, True)
        self.assertIn('15/5', out)
        loss, = [line for line in out.splitlines() if 'workshop-cards' in line]
        for text in ('повтор 2', 'budget', 'call_limit', 'FreeHand'):
            self.assertIn(text, loss)
        self.assertNotIn('OpenCode', loss)
        with self.csv.open(encoding='utf-8', newline='') as f:
            row, = csv.DictReader(f)
        self.assertEqual((row['task'], row['suite'], row['repeat']), ('workshop-cards', 'workshop', '2'))
        for product, result in [('rivet', 'budget'), ('opencode', 'fail'), ('freehand', 'pass')]:
            self.assertEqual([row[f'{product}_{k}'] for k in ('status', 'elapsed', 'input', 'output')],
                             [result, '1.5', '3', '1'])
        self.assertNotIn('RuntimeError', out + self.csv.read_text(encoding='utf-8'))
        self.csv.write_bytes(b'keep')
        self.run_cli(self.csv, False)
        self.assertEqual(self.csv.read_bytes(), b'keep')
        self.run_cli(self.root / 'new.csv', False)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_verify_csv_requires_exact_export_bytes_without_rewriting(self):
        report = self.run_cli(self.csv, True)
        data = (b'task,suite,repeat,rivet_status,rivet_elapsed,rivet_input,rivet_output,'
                b'opencode_status,opencode_elapsed,opencode_input,opencode_output,'
                b'freehand_status,freehand_elapsed,freehand_input,freehand_output\r\n'
                b'workshop-cards,workshop,2,budget,1.5,3,1,fail,1.5,3,1,pass,1.5,3,1\r\n')
        self.assertEqual(self.csv.read_bytes(), data)
        self.assertEqual(self.check_csv(True), report)
        for change, bad in [('status', data.replace(b'fail', b'pass')),
                            ('float', data.replace(b'1.5', b'1.50')),
                            ('columns', data.replace(b'task,suite', b'suite,task')),
                            ('LF', data.replace(b'\r\n', b'\n')),
                            ('BOM', b'\xef\xbb\xbf' + data), ('truncated', data[:-2]),
                            ('extra', data + b'\r\n'), ('empty', b'')]:
            with self.subTest(change=change):
                self.csv.write_bytes(bad)
                self.check_csv(False)

    def test_costs_partition_one_read_per_record_and_unchanged_csv(self):
        plain = self.run_cli(self.csv, True)
        self.assertNotIn('Расходы:', plain)
        with patch.object(paired, '_read', wraps=paired._read) as read:
            report = self.check_csv(True, costs=True)
        self.assertCountEqual([call.args[0] for call in read.call_args_list], self.root.rglob('*.json'))
        self.assertTrue(report.startswith(plain))
        self.assertIn('известные токены (вход/выход)', report)
        self.assertIn('вызовы без полного учёта токенов', report)
        for line in ('Полные тройки: 3 · 4,50 · 3 · 9/3 · 0',
                     'Зачтено вне полных троек: 1 · 1,50 · 1 · 3/1 · 0',
                     'Сбои инфраструктуры: 1 · 1,50 · 1 · 3/1 · 0',
                     '  Rivet: 0/1 · 1,50 · 1,50 · 1 · 3/1 · 0',
                     '  OpenCode: 0/1 · 1,50 · 1,50 · 1 · 3/1 · 0',
                     '  FreeHand: 1/1 · 1,50 · 1,50 · 1 · 3/1 · 0'):
            self.assertIn(line, report.splitlines())
        other = self.csv.with_name('costs.csv')
        self.assertEqual(self.run_cli(other, True, costs=True), report)
        self.assertEqual(other.read_bytes(), self.csv.read_bytes())
        self.csv.write_bytes(b'bad')
        self.check_csv(False, costs=True)

    def test_costs_count_missing_once_keep_partial_tokens_and_distinguish_zero(self):
        raw = self.root / 'attempts/workshop-cards-2-rivet.00002.json'
        event = json.loads(raw.read_bytes())['api']['events'][0]

        def failed(failure, reason, usage):
            first = dict(event, usage=dict(input_tokens=3 - usage.get('input_tokens', 0), output_tokens=1))
            last = dict(event, failure=failure, reason=reason, usage=usage, completed=False)
            if self.plan['schema'] == 1:
                del first['completed'], last['completed']
            return dict(input=3, output=1, calls=2, failure=failure, reason=reason, events=[first, last])

        for schema in (1, 2):
            with self.subTest(schema=schema):
                self.plan['schema'] = schema
                write(self.root / 'plan.json', self.plan)
                self.attempt('rivet', 'budget', 'deadline', repeat=1, elapsed=9.5,
                             api=failed('budget', 'deadline', dict(input_tokens=0, output_tokens=0)))
                self.attempt('rivet', 'infra', 'http_429', elapsed=5.5, api=failed('rate', 'http_429', {}))
                self.attempt('rivet', 'budget', 'deadline', 2, api=failed('budget', 'deadline', dict(input_tokens=3)))
                self.attempt('opencode', 'fail', 'AssertionError at test line 2')
                self.attempt('freehand', 'pass')
                self.summary.update(id=self.plan['id'], infra_by_reason={'http_429': 1})
                self.summary['costs']['rivet'].update(calls=6, seconds=16.5)
                self.summary['totals'].update(calls=8, seconds=19.5)
                self.summary['suites']['workshop']['products']['rivet']['cost']['calls'] = 2
                self.publish()
                report = self.run_cli(self.csv.with_name(f'{schema}.csv'), True, costs=True)
                for line in ('Полные тройки: 3 · 4,50 · 4 · 9/3 · 1',
                             'Зачтено вне полных троек: 1 · 9,50 · 2 · 3/1 · 0',
                             'Сбои инфраструктуры: 1 · 5,50 · 2 · 3/1 · 1',
                             '  Rivet: 0/1 · 1,50 · 1,50 · 2 · 3/1 · 1'):
                    self.assertIn(line, report.splitlines())
                summary, triples = paired.verify(self.root)
                self.assertEqual(summary, self.summary)
                self.assertEqual(set(next(iter(triples.values()))['rivet']),
                                 {'input', 'output', 'calls', 'effort', 'retries', 'reruns', 'status', 'reason', 'elapsed'})

    def test_costs_without_matched_attempts_have_no_median(self):
        for folder in ('attempts', 'scores'):
            (self.root / folder / 'workshop-cards-2-opencode.00001.json').unlink()
        self.summary.update(valid=3, totals=cost(4, 1))
        self.summary['costs']['opencode'] = cost(0)
        suite = self.summary['suites']['workshop']
        suite['matched'] = 0
        for row in suite['products'].values():
            row.update(passed=0, rate=None, cost=cost(0), median=None, p95=None)
        for pair in suite['pairs'].values():
            pair.update(wins=0, losses=0, ties=0, delta=0, delta_pp=None)
        self.publish()
        report = self.run_cli(self.csv, True, costs=True)
        self.assertIn('Зачтено вне полных троек: 3 · 4,50 · 3 · 9/3 · 0', report)
        for product in ('Rivet', 'OpenCode', 'FreeHand'):
            self.assertIn(f'{product}: 0/0 · — · 0,00 · 0 · 0/0 · 0', report)

    def test_verify_csv_rejects_reordered_triples(self):
        for product in ('opencode', 'freehand'):
            self.attempt(product, 'pass', repeat=1)
            self.summary['costs'][product] = cost(2)
        self.summary.update(complete=True, valid=6, totals=cost(7, 1))
        suite = self.summary['suites']['workshop']
        suite['matched'] = 2
        for product, row in suite['products'].items():
            row['passed'] += 1
            row.update(rate=row['passed'] / 2, cost=cost(2, int(product == 'rivet')))
        for pair in suite['pairs'].values():
            pair['ties'] += 1
            pair['delta_pp'] = 50.0 * pair['delta']
        self.publish()
        self.run_cli(self.csv, True)
        header, first, second = self.csv.read_bytes().splitlines(keepends=True)
        self.assertTrue(first.startswith(b'workshop-cards,workshop,2,'))
        self.assertTrue(second.startswith(b'workshop-cards,workshop,1,'))
        self.check_csv(True)
        self.csv.write_bytes(header + second + first)
        self.check_csv(False)

    def test_verify_csv_requires_existing_file_and_current_audit(self):
        self.check_csv(False)
        self.assertFalse(self.csv.exists())
        self.csv.mkdir()
        self.check_csv(False)
        self.csv.rmdir()
        self.run_cli(self.csv, True)
        self.summary['valid'] -= 1
        write(self.root / 'summary.json', self.summary)
        self.check_csv(False)

    def test_verify_csv_and_export_are_mutually_exclusive(self):
        self.run_cli(self.csv, True)
        new = self.root.parent / 'new.csv'
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
            paired.main([str(self.root), '--verify-csv', str(self.csv), '--csv', str(new)])
        self.assertEqual(exc.exception.code, 2)
        for option in ('--csv', '--verify-csv'):
            self.assertIn(option, err.getvalue().splitlines()[-1])
        self.assertFalse(new.exists())

    def test_resealed_summary_still_requires_recount(self):
        suite = self.summary['suites']['workshop']
        for obj, key in [(self.summary, 'lead'), (suite, 'matched'), (suite['products']['rivet'], 'passed'),
                         (suite['pairs']['freehand'], 'wins'), (suite['pairs']['opencode'], 'losses'),
                         (suite['pairs']['freehand'], 'delta'), (self.summary['totals'], 'input'),
                         (self.summary['costs']['rivet'], 'output')]:
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = True if key == 'lead' else old + 1
                self.publish()
                self.run_cli(self.csv, False)
                self.assertFalse(self.csv.exists())
                obj[key] = old

    def test_missing_or_stale_audit_and_misdirected_score(self):
        path = self.root / 'audit.json'
        path.unlink()
        self.run_cli(self.csv, False)
        self.publish()
        audit = json.loads(path.read_bytes())
        for key, bad in [('attempts', 4), ('valid', 5), ('plan', digest(0)), ('summary', digest(1))]:
            write(path, {**audit, key: bad})
            self.run_cli(self.csv, False)
        self.publish()
        score = self.root / 'scores/workshop-cards-2-freehand.00001.json'
        write(score, dict(status='pass', reason='', submission=digest(2)))
        self.run_cli(self.csv, False)
        score.unlink()
        self.run_cli(self.csv, False)
        self.assertFalse(self.csv.exists())

    def test_only_infrastructure_can_precede_a_valid_attempt(self):
        for status in ('pass', 'infra'):
            with self.subTest(status=status):
                extra = dict(files=None, snapshot_error='snapshot_io') if status == 'infra' else {}
                self.attempt('freehand', status, 'snapshot_io' if extra else '', 2, **extra)
                with self.assertRaisesRegex(ValueError, 'цепочк'):
                    paired.verify(self.root)
                for folder in ('scores', 'attempts'):
                    (self.root / folder / 'workshop-cards-2-freehand.00002.json').unlink()
        self.attempt('freehand', 'score')
        with self.assertRaisesRegex(ValueError, 'результат'):
            paired.verify(self.root)

    def test_pending_and_missing_first_attempt(self):
        pending = self.root / 'scores/workshop-cards-2-rivet.00001.pending'
        pending.touch()
        self.run_cli(self.csv, False)
        pending.unlink()
        for folder in ('attempts', 'scores'):
            (self.root / folder / pending.with_suffix('.json').name).unlink()
        with self.assertRaisesRegex(ValueError, 'цепочк'):
            paired.verify(self.root)

    def test_slot_identity_and_triples_are_checked_before_reading_rows(self):
        slots = self.plan['slots']
        for changed in [slots[:-1], slots + [slots[0]], [dict(slots[0], repeat=0), *slots[1:]]]:
            self.plan['slots'] = changed
            write(self.root / 'plan.json', self.plan)
            self.summary['id'] = self.plan['id']
            self.publish()
            with self.assertRaisesRegex(ValueError, 'слот|тройки'):
                paired.verify(self.root)

    def test_legacy_medium_is_strict_and_new_plans_count_only_reported_effort(self):
        current = dict(self.plan, observed_effort_required=None)
        paired._slots(current)
        row = json.loads((self.root / 'attempts/workshop-cards-2-freehand.00001.json').read_bytes())
        api = row['api']
        event = api['events'][0]
        for value in (None, 'low', 'high', 'other'):
            event['effort'] = value
            self.assertEqual(paired._usage(current, api)['effort'], [value] if value else [])
            with self.subTest(effort=value), self.assertRaises(ValueError):
                paired._usage(self.plan, api)
        api.update(failure='budget', reason='max_output_tokens')
        event.update(failure='budget', reason='max_output_tokens', completed=False)
        self.assertEqual(paired._outcome(current, row, ''), ('budget', 'max_output_tokens'))
        self.assertEqual(paired._outcome(self.plan, row, ''), ('infra', 'response_effort'))
        event['model'] = 'other'
        self.assertEqual(paired._outcome(current, row, ''), ('infra', 'response_model'))

    def test_provider_selected_effort_still_requires_valid_telemetry_and_integer_counts(self):
        current = dict(self.plan, observed_effort_required=None)
        raw = self.root / 'attempts/workshop-cards-2-freehand.00001.json'
        for changes in ({'sent_effort': 'medium'}, {'effort': False}, {'effort': 'untrusted'}, {'model': 'other'},
                        {'max_output_tokens': 8192.0}, {'attempts': [{'http': 200.0}]},
                        {'usage': {'input_tokens': 3, 'output_tokens': 1, 'total_tokens': 4.0}}):
            api = json.loads(raw.read_bytes())['api']
            api['events'][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                paired._usage(current, api)
        for changes in ({'model': None}, {'calls': True}, {'output': 8192.0}, {'sent_effort': 'high'},
                        {'observed_effort_required': 'high'}, {'schema': 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                paired._slots(current | changes)

    def test_hash_and_event_evidence(self):
        raw = self.root / 'attempts/workshop-cards-2-freehand.00001.json'
        row = json.loads(raw.read_bytes())
        row['files'] = {}
        raw.write_text(json.dumps(row), encoding='utf-8')
        self.run_cli(self.csv, False)
        row['api']['events'][0]['usage']['input_tokens'] += 1
        self.attempt('freehand', 'pass', api=row['api'])
        self.run_cli(self.csv, False)
        self.attempt('freehand', 'pass', client=dict(code=1, final=False, detail='', timeout=False))
        self.run_cli(self.csv, False)

    def test_invalid_snapshot_can_only_be_scored_as_invalid_submission(self):
        for i, files in enumerate(({'solution.py': None}, {'solution.py': '', 'SOLUTION.py': 'pass'},
                                  {'solution.py': 'x\x00y'}, {'solution.py': 'a' * (1024**2 + 1)},
                                  {'../solution.py': ''}, {'solution.py': 'pass', 'solution.py/mod.py': ''})):
            with self.subTest(case=i):
                self.attempt('freehand', 'pass', files=files)
                with self.assertRaises(ValueError):
                    paired.verify(self.root)
                self.attempt('freehand', 'pass')
                self.attempt('rivet', 'fail', 'invalid_submission', 2, files=files)
                paired.verify(self.root)

    def test_successful_gateway_and_events_cannot_report_failure_reasons(self):
        raw = self.root / 'attempts/workshop-cards-2-freehand.00001.json'
        api = json.loads(raw.read_bytes())['api']
        for record in (api, api['events'][0]):
            with self.subTest(gateway=record is api):
                record['reason'] = 'response_model'
                self.attempt('freehand', 'pass', api=api)
                record['reason'] = ''
                with self.assertRaises(ValueError):
                    paired.verify(self.root)

    def test_resealed_retry_cannot_replace_a_completed_response(self):
        raw = self.root / 'attempts/workshop-cards-2-freehand.00001.json'
        api = json.loads(raw.read_bytes())['api']
        attempts = api['events'][0]['attempts']
        attempts.insert(0, {'http': 429, 'failure': 'rate', 'reason': 'http_429'})
        self.summary['totals']['retries'] = self.summary['costs']['freehand']['retries'] = 1
        self.summary['suites']['workshop']['products']['freehand']['cost']['retries'] = 1
        self.publish()
        for first in (attempts[0], {'http': None, 'failure': 'transport', 'reason': 'connection'}):
            attempts[0] = first
            self.attempt('freehand', 'pass', api=api)
            paired.verify(self.root)
        for first in ({'http': 200}, {'http': 403, 'failure': 'auth', 'reason': 'http_403'},
                      {'http': None, 'failure': 'transport', 'reason': 'certificate'},
                      {'http': 503, 'failure': 'rate', 'reason': 'http_429'}):
            attempts[0] = first
            self.attempt('freehand', 'pass', api=api)
            with self.subTest(first=first), self.assertRaises(ValueError):
                paired.verify(self.root)

    def test_private_failure_reasons_must_be_emittable_by_the_scorer(self):
        for reason in ('snapshot_io', 'str', 'AssertionError at test line 0', 'Exception at test line 12345678'):
            with self.subTest(reason=reason):
                self.attempt('rivet', 'fail', reason, 2)
                with self.assertRaises(ValueError):
                    paired.verify(self.root)
        for reason in ('exit', 'timeout', 'Exception', 'AssertionError at test line 10'):
            self.attempt('rivet', 'fail', reason, 2)
            paired.verify(self.root)
