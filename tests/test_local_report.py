"""Keep the published offline figure traceable to both locked samples."""

import io
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from bench import study
from tools import local_report as report


class LocalResults(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.root / 'results'
        shutil.copytree(report.evaluation.STUDY, self.data, ignore=shutil.ignore_patterns('paired', 'field', 'transfer'))

    def test_all_questions_appear_exactly_once(self):
        stats = report.read(self.data)
        self.assertEqual(stats['total'], 920)
        self.assertEqual(sum(stats['outcomes'].values()), stats['total'])
        self.assertEqual(stats['outcomes']['correct'] + stats['outcomes']['incorrect'], stats['local'])
        html = report.document(stats)
        self.assertEqual(html.count('class="tickline"'), 46)
        for outcome, n in stats['outcomes'].items():
            self.assertEqual(html.count(f'class="swatch {outcome}"'), n + int(n > 0))
        source = (report.ASSETS / 'local-source.json').read_bytes()
        image = (report.ASSETS / 'bbeh-local.png').read_bytes()
        self.assertEqual(report.source(stats, html, image), source)
        self.assertNotEqual(report.source(stats, html + ' ', image), source)
        with self.assertRaisesRegex(ValueError, 'Invalid PNG'):
            report.source(stats, html, image[:-8])

    def test_resealed_edits_still_must_agree_with_locked_order_and_outcomes(self):
        path = self.data / 'routing-offline.json'
        for edit in ('order', 'outcome', 'count', 'group', 'engine'):
            item = json.loads((report.evaluation.STUDY / path.name).read_bytes())
            del item['id']
            if edit == 'order':
                item['records'].reverse()
            elif edit == 'outcome':
                next(row for row in item['records'] if row['outcome'] == 'incorrect')['outcome'] = 'correct'
                item['summary']['outcomes']['incorrect'] -= 1
                item['summary']['outcomes']['correct'] += 1
            elif edit == 'count':
                item['summary']['total'] = item['summary']['local']
            else:
                item[edit] = 'changed'
            study._write(path, study._seal(item), replace=True)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                report.read(self.data)

    def test_network_is_opt_in_and_incorrect_bytes_are_not_installed(self):
        with patch.object(report, 'urlopen', return_value=io.BytesIO(b'wrong')) as download:
            report.read(self.data)
            download.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'Source digest'):
                report._download(self.root)
            self.assertFalse((self.root / 'bbeh.json').exists())

    def test_archive_reads_on_a_new_checkout_but_replay_requires_the_original_engine(self):
        with (patch.object(report.evaluation, 'check_lock', side_effect=ValueError('different sources')) as lock,
              patch.object(report, 'urlopen') as download):
            self.assertEqual(report.read(self.data)['version'], '0.15.0')
            lock.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'v0.15.0'):
                report.main(['--fetch-and-replay'])
            download.assert_not_called()
            lock.assert_called_once()

    def test_consistently_resealed_archive_cannot_replace_the_published_one(self):
        file = self.data / 'engine.json'
        engine = study._read(file)
        del engine['id']
        engine['version'] = '0.0.1'
        engine = study._seal(engine)
        study._write(file, engine, replace=True)
        for group in report.GROUPS:
            for prefix in ('', 'routing-'):
                file = self.data / (prefix + group + '.json')
                record = study._read(file)
                del record['id']
                record['engine'] = engine['id']
                study._write(file, study._seal(record), replace=True)
        with self.assertRaisesRegex(ValueError, 'archive'):
            report.read(self.data)

    def test_replay_checks_both_routing_and_calculation(self):
        stats = report.read(self.data)
        run = stats['groups'][0]
        with (patch.object(report.evaluation, 'report', return_value={'id': run['calculation']}) as compute,
              patch.object(report.routing, 'report', return_value={'id': 'bad'})):
            with self.assertRaisesRegex(ValueError, 'Routing replay failed'):
                report.replay(self.root, stats)
            compute.return_value = {'id': 'bad'}
            with self.assertRaisesRegex(ValueError, 'Calculation replay failed'):
                report.replay(self.root, stats)
