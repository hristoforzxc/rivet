"""Color roles and changes of frame on synthetic, previously unseen grids."""

from copy import deepcopy
from unittest import TestCase

from test_grid_search import grid, problem

from rivet.grid_dynamics import _histogram
from rivet.grid_sampling import _period_crop
from rivet.grid_search import _GEOMETRY, _backgrounds, _constant_ground, _Scene, search


class Equivariance(TestCase):
    def run_search(self, data):
        before = deepcopy(data)
        result = search(data, timeout_ms=1200)
        self.assertEqual(data, before)
        self.assertIn(result["status"], ("unique", "ambiguous"), result)
        self.assertLessEqual(result["checked"], 2500)
        return result

    def test_beams_follow_edge_through_all_eight_frames(self):
        examples = [
            ("04070/04010/05000/00070", "04070/00070/04070/04000"),
            ("2003/3003/4000/0020/0000", "2003/2000/2003/2023/2003"),
        ]
        for name, frame in _GEOMETRY:
            with self.subTest(frame=name):
                task = problem(examples, ["003005/083004/000500/000005"])
                for pair in task["train"] + task["test"]:
                    for key in pair:
                        pair[key] = frame(pair[key])
                result = self.run_search(task)
                expected = frame(grid("003005/080005/003505/003000"))
                self.assertEqual(
                    result["candidates"][0]["predictions"], [expected], result
                )
                if name == "transpose":
                    limit = result["checked"] - 1
                    partial = search(task, timeout_ms=1200, max_rules=limit)
                    self.assertEqual(
                        (partial["status"], partial["checked"]), ("truncated", limit)
                    )

    def test_shared_ground_survives_foreground_majorities_and_zero_ink(self):
        def expand(g):
            return [
                [5 if x == 5 else y for x in band for y in row]
                for band in g
                for row in g
            ]

        inputs = [grid(s) for s in ("255/255/222", "535/555/535", "000/000/050")]
        outputs = [expand(g) for g in inputs[:2]]
        task = {
            "train": [{"input": a, "output": b} for a, b in zip(inputs, outputs)],
            "test": [{"input": inputs[2]}],
        }
        self.assertEqual(
            self.run_search(task)["candidates"][0]["predictions"], [expand(inputs[2])]
        )
        self.assertEqual(_constant_ground(inputs[:2], outputs), 5)
        self.assertEqual(_constant_ground(inputs[:2] + [grid("0000")] * 12, outputs), 5)
        policies = list(_backgrounds(inputs, outputs))
        self.assertEqual(policies[0], ("5", (5, 5, 5)))
        self.assertEqual(len(policies), len({colors for _, colors in policies}))

    def test_ground_may_not_appear_in_a_fully_occupied_example(self):
        inputs = [grid(s) for s in ("17/77", "27/77", "45/55")]
        outputs = [grid(s) for s in ("111/111/111", "222/222/222", "454/555/454")]
        self.assertEqual(_constant_ground(inputs, outputs), 7)
        self.assertEqual(_constant_ground(inputs[1:], outputs[1:]), 0)

    def test_shared_edited_cells_must_not_disappear_completely(self):
        inputs = [grid(s) for s in ("1333/3133", "1444/4144")]
        retained = [grid(s) for s in ("2333/3133", "2444/4144")]
        removed = [grid(s) for s in ("2333/3233", "2444/4244")]
        self.assertEqual(_constant_ground(inputs, retained), 1)
        self.assertEqual(_constant_ground(inputs, removed), 0)
        self.assertEqual(_constant_ground(inputs, [retained[0]]), 0)

    def test_vertical_counts_use_witnessed_order_and_reject_unknown_inks(self):
        task = problem(
            [
                ("56866/66686/06666/66006", "66666/60666/80666/80566"),
                ("86666/56666/55566/60666", "66566/66566/66566/80566"),
            ],
            ["56660/06868/66668/66668"],
        )
        answer = grid("86666/86666/80666/80566")
        self.assertEqual(
            self.run_search(task)["candidates"][0]["predictions"], [answer]
        )
        self.assertIsNone(_histogram(_Scene(grid("866/226"), 6), (8, 0, 5)))

    def test_periodic_occlusion_includes_any_pigment(self):
        for bg in (0, 1, 2, 8):
            with self.subTest(bg=bg):
                source = grid("121212/212121/120012/210021/121212/212121")
                self.assertEqual(_period_crop(_Scene(source, bg)), grid("12/21"))

    def test_phase_shift_keeps_both_axes_when_examples_cannot_distinguish_them(self):
        task = problem(
            [
                ("12120/21210/12120/21210/00000", "21212/12121/21212/12121/21212"),
                (
                    "343400/434300/343400/434300/000000",
                    "434343/343434/434343/343434/434343",
                ),
            ],
            ["1231230/4564560/1231230/4564560/0000000"],
        )
        result = self.run_search(task)
        self.assertEqual(result["status"], "ambiguous")
        answers = [c["predictions"][0] for c in result["candidates"]]
        self.assertEqual(answers[0], grid("2312312/5645645/2312312/5645645/2312312"))
        self.assertIn(grid("4564564/1231231/4564564/1231231/4564564"), answers)

    def test_checkerboard_ambiguity_when_only_the_query_has_an_even_interior(self):
        task = problem(
            [
                (
                    "22222000/20002070/20002070/20002070/22222070/00000070",
                    "22222000/27072000/20702000/27072000/22222000/00000000",
                ),
                ("66600/60604/66600", "66600/64600/66600"),
            ],
            ["8888000/8008090/8008090/8888000"],
        )
        result = self.run_search(task)
        self.assertEqual(result["status"], "ambiguous")
        answers = [c["predictions"][0] for c in result["candidates"]]
        self.assertEqual(answers[0], grid("8888000/8908000/8098000/8888000"))
        self.assertIn(grid("8888000/8098000/8908000/8888000"), answers)
