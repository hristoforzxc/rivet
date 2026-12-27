"""Transfer relations on synthetic grids with distinct colors, poses and queries."""

from copy import deepcopy
from itertools import permutations
from time import perf_counter_ns
from unittest import TestCase

from test_grid_search import grid, problem

from rivet.grid_extract import _asymmetric
from rivet.grid_ranking import _features, _translation, alternating, crop_axes, ordered
from rivet.grid_rearrange import _mixed
from rivet.grid_search import (
    _GEOMETRY,
    _geometry,
    _Limit,
    _recover_structure,
    _Scene,
    _Search,
    search,
)


def frozen(g):
    return (tuple(map(bytes, g)),)


def prepared(task, budget=2500):
    engine = _Search(task, budget, perf_counter_ns() + 10**9)
    engine.scenes = [_Scene(g, 0) for g in engine.inputs]
    return engine


class Transfer(TestCase):
    def prefer(self, examples, query, expected, distractor, *, tied=False):
        for label, frame in _GEOMETRY:
            for rows in permutations(examples):
                with self.subTest(frame=label, first=rows[0]):
                    inputs = [frame(grid(s)) for s, _ in rows] + [frame(grid(query))]
                    answers = [frame(grid(t)) for _, t in rows]
                    good, bad = (
                        frozen(frame(grid(expected))),
                        frozen(frame(grid(distractor))),
                    )
                    groups = {
                        bad: ((1, 1, "a"), 5),
                        good: ((1, 1, "z"), 5) if tied else ((7, 1, "z"), 1),
                    }
                    result = ordered(inputs, answers, groups, perf_counter_ns)
                    self.assertEqual([key for key, _ in result], [good, bad])

    def test_colored_translation_survives_changes_in_margin(self):
        self.prefer(
            [
                ("50200/00000/00000", "00000/50200/00000"),
                ("0770/0700/0000/0000", "0000/0770/0700/0000"),
            ],
            "00260/00000/00000/00000",
            "00000/00260/00000/00000",
            "00000/00000/00000/00260",
        )
        for a, b in [
            ("1100", "0011"),
            ("0020", "0200"),
            ("00112", "12001"),
            ("01020", "02010"),
        ]:
            self.assertIsNone(_translation(grid(a), grid(b)))

    def test_complete_stripes_and_separate_rectangular_edits(self):
        self.prefer(
            [("811/333/447", "000/222/000"), ("551/441/222", "000/000/222")],
            "444/700/767",
            "222/000/000",
            "222/200/200",
        )
        self.prefer(
            [
                ("00000/00000/00000", "22002/22002/00000"),
                ("000000/000000", "220022/000022"),
            ],
            "00000/00000/00000",
            "03330/00000/00033",
            "03330/03000/00033",
        )
        self.assertNotIn(
            "separate rectangular fills", _features(grid("00000"), grid("20202"))
        )

    def test_color_key_breaks_only_a_tie_with_a_repeated_change(self):
        self.prefer(
            [("2356/2003", "2356/5006"), ("3256/0032", "3256/0065")],
            "2356/3020",
            "2356/6050",
            "2356/5060",
            tied=True,
        )
        inputs = [grid(g) for g in ("2356/2003", "3256/0032", "2356/3020")]
        answers = [grid(g) for g in ("2356/5006", "3256/0056")]
        a, b = frozen(grid("2356/5060")), frozen(grid("2356/6050"))
        self.assertEqual(
            ordered(
                inputs,
                answers,
                {a: ((1, 1, "a"), 1), b: ((1, 1, "b"), 1)},
                perf_counter_ns,
            )[0][0],
            a,
        )

    def test_strides_must_divide_all_pairs_and_mixed_ties_are_order_independent(self):
        square = ("0000/0000/0030/0000", "3")
        varying = ("00000/00000/00400/00000/00000", "4")
        multiple = ("0000/0000/0040/0000/0000/0000/0050/0000", "4/5")
        for other in (varying, multiple):
            for rows in permutations([square, other]):
                engine = prepared(problem(rows, ["0000/0000/0080/0000"]))
                _geometry(engine)
                self.assertEqual(
                    any(
                        "sample every" in rule
                        for (_, _, rule), _ in engine.groups.values()
                    ),
                    other == multiple,
                )
        conserved = (_Scene(grid("1000/0000"), 0), grid("0000/0010"))
        mixed = (_Scene(grid("1100/0000"), 0), grid("0000/0030"))
        for order in permutations([conserved, mixed]):
            self.assertTrue(_mixed(order))
        self.assertFalse(_mixed([conserved, mixed, conserved]))

    def test_reopen_only_the_missing_mirror_and_preserve_the_first_fit(self):
        rows = [
            ("003000770/033300070/033300077/000000000", "030/333/333"),
            ("004000990/044400090/004000099/044400000/000000000", "040/444/040/444"),
        ]
        query = "088000606/008000666/008800060/000000000"
        task = problem(rows, [query, query])
        untouched = deepcopy(task)
        defaults = [("0", (0, 0, 0))]

        def leftmost(scene):
            return [row[1:4] for row in scene.g[:-1]]

        for limit in (1, 4):
            engine = prepared(task, limit)
            engine.offer("leftmost", 1, leftmost)
            self.assertEqual(len(engine.groups), 1)
            if limit == 1:
                with self.assertRaises(_Limit):
                    _recover_structure(engine, False, defaults)
                result = engine.result(1, True)
                self.assertEqual(
                    (result["status"], result["checked"]), ("truncated", 1)
                )
                self.assertEqual(result["candidates"][0]["rule"], "leftmost")
                continue
            _recover_structure(engine, False, defaults)
            result = engine.result(2, False)
            self.assertEqual((result["status"], result["checked"]), ("ambiguous", 3))
            self.assertEqual(
                result["candidates"][0]["predictions"], [grid("606/666/060")] * 2
            )
            self.assertEqual(result["candidates"][1]["rule"], "leftmost")
            _recover_structure(engine, False, defaults)
            self.assertEqual(engine.checked, 3)
        self.assertEqual(task, untouched)
        self.assertFalse(crop_axes(grid(query), grid("33/33")))
        self.assertFalse(crop_axes(grid(query), grid("313")))

    def test_mirror_requires_one_observed_crop(self):
        motif = grid("040/444/040")
        for label, frame in _GEOMETRY:
            with self.subTest(frame=label):
                once = frame(grid("0400000/4440000/0400000/0000000"))
                twice = frame(grid("0400040/4440444/0400040/0000000"))
                self.assertEqual(
                    crop_axes(once, frame(motif)), {"vertical", "horizontal"}
                )
                self.assertFalse(crop_axes(twice, frame(motif)))
                self.assertFalse(crop_axes(once, frame(grid("050/555/050"))))

    def test_independent_region_anchors_and_conflicting_evidence(self):
        rows = [
            ("00900/00900/00900/00900", "66933/66933/66933/66933"),
            ("00000/99999/00000/00000", "33333/99999/66666/66666"),
            ("090900/090900", "693966/693966"),
        ]
        query = "0900900/0900900/0900900"
        wanted = grid("6933966/6933966/6933966")
        for name, frame in _GEOMETRY:
            for order in permutations(rows):
                with self.subTest(frame=name, first=order[0]):
                    task = problem(order, [query])
                    for pair in task["train"] + task["test"]:
                        for key, g in pair.items():
                            pair[key] = frame(g)
                    engine = prepared(task)
                    _recover_structure(engine, True, [("0", (0,) * len(engine.inputs))])
                    result = engine.result(4, False)
                    self.assertEqual(
                        (result["checked"], result["status"]), (4, "unique")
                    )
                    self.assertEqual(
                        result["candidates"][0]["predictions"], [frame(wanted)]
                    )
                    self.assertEqual(result["candidates"][0]["support"], 1)
        self.assertFalse(alternating(grid(rows[0][0]), grid("63933/66933/66933/66933")))
        self.assertFalse(alternating(grid("09090/09090"), grid("69693/69693")))
        duplicate = prepared(problem([rows[0], rows[0]], [query]))
        _recover_structure(duplicate, True, [("0", (0, 0))])
        self.assertEqual(duplicate.checked, 0)
        # Two vertical separators cannot establish whether the left or right
        # labels have precedence on an image with three regions.
        uncertain = prepared(problem([rows[0], ("0090/0090", "6693/6693")], [query]))
        _recover_structure(uncertain, True, [("0", (0, 0, 0))])
        self.assertEqual(uncertain.result(1, False)["status"], "ambiguous")
        unknown = prepared(problem(rows, ["09010/09010"]))
        _recover_structure(unknown, True, [("0", (0,) * len(unknown.inputs))])
        self.assertFalse(unknown.groups)

    def test_asymmetric_selector_is_available_on_either_axis(self):
        def sample(a, b, swap=False):
            left = grid(f"0{a}0/{a}0{a}/{a}0{a}")
            right = grid(f"{b}{b}0/0{b}0/0{b}{b}")
            u, v = (right, left) if swap else (left, right)
            return [x + [0, 0] + y for x, y in zip(u, v)], right

        examples = [sample("2", "6"), sample("1", "4", True), sample("5", "9")]
        for label, frame in _GEOMETRY:
            with self.subTest(frame=label):
                task = {
                    "train": [
                        {"input": frame(a), "output": frame(b)} for a, b in examples[:2]
                    ],
                    "test": [{"input": frame(examples[2][0])}],
                }
                for a, b in examples:
                    pose = frame(a)
                    self.assertEqual(
                        _asymmetric(
                            _Scene(pose, 0), horizontal=len(pose) > len(pose[0])
                        ),
                        frame(b),
                    )
                result = search(task, timeout_ms=1200)
                self.assertEqual(
                    result["candidates"][0]["predictions"], [frame(examples[2][1])]
                )
