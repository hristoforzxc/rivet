"""Independent checks on the new six-suite sample, without reading any prompt data."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench import questions, study
from tools import transfer_pair as pair, transfer_split as split


def example(i, group='first'):
    return questions.Question('charxiv', f'fig-{i}', group, f'private chart {i}', 'hidden', f'image {i}'.encode())


class TransferSelection(unittest.TestCase):
    def test_disjoint_from_entire_panel_and_internally_unique(self):
        old = study._read(split.BASE)
        plan = pair.sampling()
        self.assertEqual(old['id'], plan['exclude_panel'])
        self.assertEqual(plan['counts'], {'lcb': 12, 'mmlu': 14, 'aime': 12, 'ifeval': 18, 'charxiv': 8, 'aa': 12})
        rows = plan['questions']
        self.assertEqual(Counter(q['suite'] for q in rows), plan['counts'])
        for key in ('id', 'text_sha256', 'image_sha256'):
            prior = {q[key] for q in old['questions'] if q[key]}
            new = [q[key] for q in rows if q[key]]
            self.assertFalse(prior.intersection(new))
            self.assertEqual(len(new), len(set(new)))
        for name, count in split.PER_STRATUM.items():
            assigned = Counter(q['stratum'] for q in rows if q['suite'] == name)
            self.assertEqual(set(assigned.values()), {count})
        self.assertEqual({r['id']: r['prompt_sha256'] for r in plan['coding']['manifest']},
                         {q['id']: q['text_sha256'] for q in rows if q['suite'] == 'lcb'})

    def test_excludes_duplicate_figure_text_or_id_under_a_different_name(self):
        old = example(0)
        exclusions = [old.fingerprint()]
        keep = [example(4), example(5), example(6, 'second'), example(7, 'second')]
        rows = [replace(example(1), id=old.id.upper()), replace(example(2), prompt=old.prompt),
                replace(example(3), image=old.image), *keep]
        selected = split.sample('charxiv', rows, exclusions, 2)
        self.assertCountEqual(selected, keep)
        self.assertEqual(selected, split.sample('charxiv', reversed(rows), exclusions, 2))
        self.assertEqual([q.stratum for q in selected], ['first', 'second'] * 2)
        self.assertEqual(exclusions, [old.fingerprint()])
        for duplicate in [replace(example(6), image=keep[0].image), replace(example(6), prompt=keep[1].prompt)]:
            with self.assertRaisesRegex(ValueError, 'Insufficient'):
                split.sample('charxiv', [*keep[:2], duplicate, keep[-1]], [], 2)

    def test_invalid_pool_is_never_silently_reduced(self):
        for pool in [[], [example(0), example(0)], [example(1), replace(example(2), suite='aime')],
                     [example(3), replace(example(4), id='FIG-3')]]:
            with self.subTest(pool=pool), self.assertRaises(ValueError):
                split.sample('charxiv', pool, [], 1)

    def test_paired_schedule_alternates_per_suite_and_has_a_single_entry_per_client(self):
        questions = pair.sampling()['questions']
        slots = pair.schedule(questions)
        self.assertEqual(len(slots), 152)
        self.assertEqual(len({row['key'] for row in slots}), len(slots))
        for left, right in zip(slots[::2], slots[1::2], strict=True):
            self.assertEqual(left['task'], right['task'])
            self.assertEqual({left['product'], right['product']}, set(pair.CLIENTS))
        for suite, size in split.COUNTS.items():
            first = [row['product'] for row in slots[::2] if row['suite'] == suite]
            self.assertEqual(len(first), size)
            self.assertEqual(first, first[:2] * (size // 2))
            self.assertNotEqual(first[0], first[1])
        for invalid in (questions[:-1], [*questions[:-1], questions[-2]],
                        [*questions[:-1], dict(questions[-1], id=questions[0]['id'].upper())]):
            with self.assertRaises(ValueError):
                pair.schedule(invalid)

    def test_sampling_fingerprint_is_pinned_even_after_a_valid_reseal(self):
        data = pair.sampling()
        del data['id']
        data['questions'].reverse()
        with tempfile.TemporaryDirectory() as d, patch.object(split, 'PATH', Path(d) / 'selection.json'):
            study._write(split.PATH, study._seal(data))
            with self.assertRaisesRegex(ValueError, 'Transfer sample changed'):
                pair.sampling()
