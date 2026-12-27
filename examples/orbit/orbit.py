from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby


@dataclass(frozen=True)
class Window:
    start: datetime
    end: datetime
    peak: int
    peak_time: datetime


def visible_windows(start: datetime, angles: list[int], minimum: int) -> list[Window]:
    """Каждое значение описывает одну минуту. Конец окна в него не входит."""
    windows = []
    for visible, group in groupby(angles, key=lambda angle: angle >= minimum):
        heights = list(group)
        end = start + timedelta(minutes=len(heights))
        if visible:
            peak = max(heights)
            peak_time = start + timedelta(minutes=heights.index(peak))
            windows.append(Window(start, end, peak, peak_time))
        start = end
    return windows
