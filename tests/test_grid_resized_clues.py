"""Training-only counterexamples for changes of dimensions."""

import json
from copy import deepcopy
from itertools import permutations
from time import perf_counter_ns
from unittest import TestCase
from unittest.mock import patch

from test_grid_search import grid, problem

from rivet import grid_clues as clues
from rivet import grids
from rivet.grid_search import _Limit, _Scene, _transpose


def crop_examples():
    return problem(
        [
            ("13572/26418/51796/45574", "13/26"),
            ("2769/3497/1412/7991/7171", "27/34"),
            ("923578/628634/346751/057346", "78/34"),
        ],
        ["11278/16760/13380"],
    )["train"]


def panels(frame, field, ink, n, start, step, error):
    def scene(row):
        a = [[field] * 5 for _ in range(9)]
        a[row][2] = a[row][3] = ink
        return a

    edge = [frame] * (6 * n + 1)
    frames = [scene(start + i * step) for i in range(n)]
    src = (
        [edge]
        + [
            [frame] + [x for part in frames for x in (*part[r], frame)]
            for r in range(9)
        ]
        + [edge[:]]
    )
    edge = [frame] * 7
    dst = (
        [edge]
        + [[frame, *row, frame] for row in scene(start + n * step + error)]
        + [edge[:]]
    )
    return {"input": src, "output": dst}


def expanded(n):
    src = [[(r * 4 + c + n) % 10 for c in range(4)] for r in range(2 + n % 2)]
    dst = [[x for x in row for _ in range(2)] for row in src for _ in range(3)]
    return {"input": src, "output": dst}


class ResizedClues(TestCase):
    def check(self, train):
        before = deepcopy(train)
        result = clues.describe(train, perf_counter_ns() + 1_000_000_000)
        self.assertEqual(train, before)
        self.assertLessEqual(len(result), 2)
        self.assertLessEqual(len(json.dumps(result, separators=(",", ":"))), 900)
        for row in result:
            self.assertTrue(row["errors"])
            self.assertGreaterEqual(row["best_uniform_fill_errors"], 2 * row["errors"])
            self.assertGreaterEqual(len(row["matching_pairs"]), 2)
            self.assertNotIn("predictions", row)
            self.assertNotIn("right_edits", row)
            self.assertLessEqual(len(row["differences"]), 5)
            for i, r, c, wrong, expected in row["differences"]:
                self.assertNotIn(i, row["matching_pairs"])
                self.assertNotEqual(wrong, expected)
                self.assertEqual(train[i]["output"][r][c], expected)
        return result

    def test_corner_selection_and_actual_origin_for_each_training_order(self):
        train = crop_examples()
        for order in permutations(train):
            with self.subTest(index=order.index(train[-1])):
                (report,) = self.check(list(order))
                bad = order.index(train[-1])
                self.assertIn("crop 2x2 at top left", report["rule"])
                self.assertEqual(
                    report["matching_pairs"], [i for i in range(3) if i != bad]
                )
                self.assertEqual(
                    report["counterexample"],
                    {"train_index": bad, "target_crop_in_input_rc": [0, 4]},
                )
                self.assertEqual(report["errors"], 4)
                self.assertEqual(report["differences"][0], [bad, 0, 0, 9, 7])

    def test_different_panel_sizes_motion_and_unchanged_border(self):
        train = [
            panels(9, 1, 4, 3, 1, 1, 0),
            panels(3, 0, 8, 4, 6, -1, -1),
            panels(4, 2, 4, 3, 8, -2, 0),
        ]
        for transpose in (True, False):
            with self.subTest(transpose=transpose):
                view = (
                    [{k: _transpose(g) for k, g in p.items()} for p in train]
                    if transpose
                    else train
                )
                (result,) = self.check(view)
                self.assertIn(
                    "extrapolate motion between bordered panels", result["rule"]
                )
                self.assertEqual(result["matching_pairs"], [0, 2])
                self.assertEqual(result["errors"], 4)
                self.assertEqual(
                    result["counterexample"],
                    {
                        "train_index": 1,
                        "interior_shift_to_target_dr_dc": [0, -1]
                        if transpose
                        else [-1, 0],
                    },
                )

    def test_expansion_counts_all_errors_and_covers_two_failures_first(self):
        train = [expanded(i) for i in range(6)]
        for i in (4, 5):
            for c in range(6):
                train[i]["output"][0][c] = (train[i]["output"][0][c] + 3) % 10
        rows = self.check(train)
        self.assertEqual(rows, self.check(train))
        first = rows[0]
        self.assertIn("stretch 3x2", first["rule"])
        self.assertEqual(first["errors"], 12)
        self.assertEqual(first["matching_pairs"], [0, 1, 2, 3])
        self.assertEqual([d[0] for d in first["differences"][:2]], [4, 5])
        self.assertEqual(len(first["differences"]), 5)

    def test_repeated_inputs_do_not_supply_support(self):
        a, b, c = crop_examples()
        self.assertFalse(self.check([a, deepcopy(a), c]))
        self.assertFalse(
            self.check([a, b, c, {"input": b["input"], "output": a["output"]}])
        )
        (clue,) = self.check([a, deepcopy(a), b, c])
        self.assertEqual(clue["checked_pairs"], [0, 2, 3])
        self.assertEqual(clue["matching_pairs"], [0, 2])
        self.assertEqual(clue["counterexample"]["train_index"], 3)

    def test_repeated_or_sparse_outputs_cannot_witness_a_rule(self):
        a, b, c = crop_examples()
        b["output"] = deepcopy(a["output"])
        for j, row in enumerate(b["output"]):
            b["input"][j][:2] = row
        self.assertEqual(self.check([a, b, c]), [])
        for row in (a, b, c):
            row["output"] = grid("00/01")
        self.assertEqual(self.check([a, b, c]), [])
        self.assertEqual(self.check([expanded(i) for i in range(4)]), [])

    def test_missing_shape_or_invalid_symbol_never_becomes_a_partial_pass(self):
        train = crop_examples()
        train[-1]["output"] = [[9]]
        self.assertFalse(self.check(train))
        other = crop_examples()
        engine = clues._Resized(
            [(i, p["input"], p["output"]) for i, p in enumerate(other)],
            perf_counter_ns() + 10**9,
        )
        engine.scenes = [_Scene(p["input"], 0) for p in other]
        engine.checked = 0
        engine.flat = [3, 3, 3]
        engine.uniform_errors = 9
        for bad in (
            [[1, 2], [3]],
            [[2, 1], [3, 10]],
            None,
            [[2]],
            [[2, 1, 4], [3, 4, 5]],
            [[1, 1], [1, True]],
        ):
            engine.offer(
                "fixture",
                1,
                lambda s, bad=bad: bad if s.w == 6 else [r[:2] for r in s.g[:2]],
            )
            self.assertFalse(engine.best)

    def test_clock_and_template_cap_never_record_a_partial_comparison(self):
        train = crop_examples()
        self.assertFalse(clues.describe(train, 0))
        with patch(
            "rivet.grid_clues.perf_counter_ns", side_effect=[0] * 7 + [100] * 100
        ):
            self.assertEqual(clues.describe(train, 100), [])
        engine = clues._Resized(
            [(i, p["input"], p["output"]) for i, p in enumerate(train)],
            perf_counter_ns() + 10**9,
        )
        engine.checked = 512
        with self.assertRaises(_Limit):
            engine.offer("expired", 1, self.fail)
        self.assertFalse(engine.best)

    def test_only_reports_proven_residuals(self):
        empty = grid("0")
        a, b = grid("61166/66666/66666"), grid("66666/66116/66666")
        self.assertEqual(
            clues._residual(empty, a, b), {"shift_to_target_dr_dc": [1, 1]}
        )
        self.assertFalse(clues._residual(empty, a, grid("66666/66126/66666")))
        self.assertFalse(
            clues._residual(grid("1212/3434"), grid("88/88"), grid("12/34"))
        )

    def test_permuted_pixels_and_a_single_large_match_are_insufficient(self):
        train = [expanded(i) for i in range(4)]
        for p in train:
            for row in p["output"]:
                row[:] = row[1:] + row[:1]
        self.assertEqual(self.check(train), [])
        train[0] = expanded(0)
        train[1] = expanded(1)
        self.assertEqual(self.check(train), [])

    def test_tiny_shift_does_not_override_a_changed_border(self):
        trial = grid("999999/944009/900009/900009/999999")
        target = grid("999999/900009/904409/900009/999999")
        self.assertEqual(
            clues._residual(grid("0"), trial, target),
            {"interior_shift_to_target_dr_dc": [1, 1]},
        )
        target[0][0] = 2
        self.assertFalse(clues._residual(grid("0"), trial, target))

    def test_no_prediction_or_verification_rights(self):
        data = {
            "train": crop_examples(),
            "test": [{"input": grid("80103/73612/18071/48913")}],
        }
        view = grids.Problem("train.json", "out.json", "test", data)
        view.propose(1500)
        self.assertEqual(view.search_result["status"], "none")
        self.assertTrue(view.clues)
        self.assertFalse(view.suggestions())
        self.assertIsNone(view.fit)
        self.assertEqual(view.program, "")
