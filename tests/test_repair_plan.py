import os
from pathlib import Path
import tempfile
import unittest

from bench import study
from tools import repair_plan as plan


class RepairPlanTests(unittest.TestCase):
    def test_inputs_and_groups_are_fixed_before_search(self):
        data = study._read(plan.PLAN)
        self.assertEqual(data['id'], '4ef78f5ab0a4623f0325017fe3ef7033401774502dba0a47906ef2732395363d')
        self.assertEqual(data['sources'], plan.SOURCES)
        self.assertEqual(data['groups'], plan.groups())
        dev, holdout = (data['groups'][k] for k in ('development', 'holdout'))
        self.assertEqual((len(dev), len(holdout), dev[0]), (40, 124, 'Python/0'))
        self.assertEqual(set(dev + holdout), {f'Python/{i}' for i in range(164)})
        self.assertEqual([r['key'] for r in data['inputs']], dev + holdout)
        self.assertEqual({tuple(sorted(r)) for r in data['inputs']}, {('examples', 'key', 'source')})
        self.assertEqual(len(set(r['source'] for r in data['inputs'])), 164)
        self.assertEqual(data['search'], plan.SEARCH)

    def test_inventory_rejects_repeated_or_mislabeled_functions(self):
        items = {f'Python/{i}': plan.Input(f'Python/{i}', str(i), '') for i in range(164)}
        self.assertEqual(len(plan.specification(items)['inputs']), 164)
        for wrong in (plan.Input('Python/7', '4', ''), plan.Input('Python/4', '7', '')):
            with self.assertRaises(ValueError):
                plan.specification({**items, 'Python/4': wrong})
        items.pop('Python/0')
        with self.assertRaises(ValueError):
            plan.specification(items)

    def test_unexpected_download_is_never_parsed_or_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, spec in plan.SOURCES.items():
                path = Path(tmp, spec['file'])
                path.write_bytes(b'not a dataset')
                with self.assertRaises(ValueError):
                    plan.source(tmp, name, download=True)
                self.assertEqual(path.read_bytes(), b'not a dataset')

    @unittest.skipUnless(os.getenv('RIVET_REPAIR_SOURCE'), 'set RIVET_REPAIR_SOURCE for pinned data')
    def test_rebuild_on_original_inputs(self):
        folder = Path(os.environ['RIVET_REPAIR_SOURCE'])
        plan.source(folder, 'plus')
        record, items = plan.load(folder)
        self.assertEqual(record['groups'], plan.groups())
        self.assertEqual(sum(not r.examples for r in items.values()), 6)
        self.assertEqual({tuple(vars(r)) for r in items.values()}, {('key', 'source', 'examples')})
