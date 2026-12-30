"""Synthetic paired outcomes only. No question text or reference answers are needed."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench import study
from tools import local_comparison as report, local_trial as trial, panel_data


def fictional_run(plan, lock, offset):
    groups = {}
    for name in trial.ROUNDS:
        records = []
        for j, index in enumerate(plan['groups'][name]):
            # Every combination of four outcomes occurs once per sixteen pairs.
            code = j % 4 if offset else j // 4 % 4
            records.append(dict(task=f'bbeh-{index}', stratum=plan['strata'][j % len(plan['strata'])],
                                outcome=trial.OUTCOMES[code]))
        counts = Counter(r['outcome'] for r in records)
        summary = dict(total=len(records), local=counts['correct'] + counts['incorrect'], outcomes=dict(counts))
        groups[name] = dict(records=records, summary=summary)
    return study._seal(dict(schema=1, kind='local-coverage-result', plan=plan['id'], engine=lock['id'],
                            version=lock['version'], runs=groups))


class LocalComparison(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.root / 'benchmarks/016'
        self.docs = self.root / 'docs'
        self.data.mkdir(parents=True)
        old = self.data.parent / '015'
        old.mkdir()
        shutil.copyfile(trial.DATA/'protocol.json', self.data/'protocol.json')
        shutil.copyfile(trial.DATA.parent/'015/engine.json', old/'engine.json')
        plan = study._read(self.data/'protocol.json')
        first = study._read(old/'engine.json')
        second = study._seal({**{k: v for k, v in first.items() if k != 'id'}, 'version': '0.16.0'})
        study._write(self.data/'engine.json', second)
        for i, lock in enumerate([first, second]):
            study._write(self.data/(report.SIDES[i]+'.json'), fictional_run(plan, lock, i))

    def test_denominator_includes_abstentions_and_errors_and_all_transitions(self):
        view = report.read(self.data)
        self.assertEqual(view['total'], 736)
        self.assertEqual(view['flows'], dict(both=46, gain=138, loss=138, neither=414))
        for counts in view['outcomes'].values():
            self.assertEqual(counts, dict.fromkeys(trial.OUTCOMES, 46))
        self.assertEqual(view['two_sided_p'], 1)
        self.assertEqual(view['delta_points'], 0)
        for key in report.SIDES:
            self.assertEqual(view['metrics'][key]['solved_pct'], 25)
            self.assertEqual(view['metrics'][key]['accuracy_pct'], 50)
            self.assertEqual(view['metrics'][key]['error'], 184)
            for run in view['rounds'].values():
                self.assertEqual(run[key]['total'], 368)
        self.assertTrue(all(len(row) == 32 for row in view['strata'].values()))
        html = report.document(view)
        for key, count in view['flows'].items():
            self.assertEqual(html.count(f'<i class="{key}"></i>'), count+1)  # Including the legend.
        text = report.markdown(view)
        self.assertIn('25,00%', text)
        self.assertIn('50,00%', text)
        self.assertIn(panel_data.digest(view), text)
        self.assertEqual(text.count('| Верно | 46 | 46 | 46 | 46 |'), 1)

    def test_empty_accuracy_and_small_probabilities(self):
        counts = report.totals(Counter(needs_model=3, error=1))
        self.assertIsNone(counts['accuracy_pct'])
        self.assertEqual(counts['solved_pct'], 0)
        self.assertEqual(report._percentage(None), '—')
        self.assertEqual(report._probability(1e-12), '1,000 × 10^(−12)')
        self.assertEqual(report._signed(-3), '−3')

    def test_even_resealed_changes_to_the_trial_or_order_are_rejected(self):
        path = self.data/'candidate.json'
        base = path.read_bytes()
        for field in ('order', 'counts', 'version', 'engine', 'extra', 'duplicate'):
            value = json.loads(base)
            del value['id']
            block = value['runs']['first']
            if field == 'order':
                block['records'].reverse()
            elif field == 'counts':
                block['summary']['local'] = 0
            elif field == 'duplicate':
                block['records'][1] = block['records'][0]
            else:
                value[field] = 'wrong'
            study._write(path, study._seal(value), replace=True)
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.read(self.data)
        path.write_bytes(base)
        protocol = self.data/'protocol.json'
        value = study._read(protocol)
        del value['id']
        value['seed'] = 'another sample'
        study._write(protocol, study._seal(value), replace=True)
        with self.assertRaisesRegex(ValueError, 'sample'):
            report.read(self.data)

    def test_cli_checks_every_generated_asset_offline(self):
        args = ['--repo', str(self.root)]
        with redirect_stdout(StringIO()) as stream:
            report.main([*args, '--json'])
        view = json.loads(stream.getvalue())
        with self.assertRaisesRegex(ValueError, 'digest'):
            report.main([*args, '--expect', '0'*64])
        args += ['--expect', panel_data.digest(view)]
        assets = self.docs/'images'
        png = assets/'bbeh-changes.png'

        def capture(documents, destination):
            self.assertEqual(destination, assets)
            self.assertEqual(documents, {report.IMAGE: report.document(view)})
            assets.mkdir(parents=True)
            png.write_bytes(b'\x89PNG\r\n\x1a\nsyntheticIEND\xaeB\x60\x82')

        with patch.object(report.panel_chart, 'capture', side_effect=capture) as browser, redirect_stdout(StringIO()):
            report.main([*args, '--render'])
            report.main(args)
            browser.assert_called_once()
            for file in (self.docs/'bbeh-changes.md', assets/'bbeh-changes.json', png):
                blob = file.read_bytes()
                file.write_bytes(blob.replace(b'synthetic', b'changed') if file == png else blob+b' ')
                with self.subTest(file=file.name), self.assertRaisesRegex(ValueError, 'Stale'):
                    report.main(args)
                file.write_bytes(blob)
            with patch.object(report, 'document', return_value='changed layout'):
                with self.assertRaisesRegex(ValueError, 'Stale'):
                    report.main(args)
            png.write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'Invalid PNG'):
                report.main(args)
