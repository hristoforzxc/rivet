import unittest
from datetime import datetime

from orbit import Window, visible_windows


class ObservationTests(unittest.TestCase):
    def test_gap_splits_windows_and_threshold_counts(self):
        def at(minute):
            return datetime(2026, 9, 14, 20, minute)

        windows = visible_windows(at(0), [20, 30, 47, 29, 30], 30)
        self.assertEqual(windows, [
            Window(at(1), at(3), 47, at(2)),
            Window(at(4), at(5), 30, at(4)),
        ])

    def test_first_peak_across_midnight(self):
        start = datetime(2026, 9, 14, 23, 59)
        windows = visible_windows(start, [34, 62, 62], 30)
        self.assertEqual(windows, [
            Window(start, datetime(2026, 9, 15, 0, 2), 62, datetime(2026, 9, 15, 0, 0)),
        ])

    def test_no_visible_minutes(self):
        start = datetime(2026, 9, 14, 21, 0)
        self.assertEqual(visible_windows(start, [], 30), [])
        self.assertEqual(visible_windows(start, [12, 29, 17], 30), [])


if __name__ == "__main__":
    unittest.main()
