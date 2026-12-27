"""Вечерние пролёты над Казанью. Учебные данные, время местное."""

from datetime import datetime

from orbit import visible_windows


MIN_ANGLE = 30  # Ниже этой отметки обзор закрывают крыши.

# Спутник, начало пролёта, высота над горизонтом по минутам (в градусах).
PASSES = [
    ("Маяк",  "20:14", [12, 24, 36, 48, 41, 30, 19]),
    ("Стриж", "20:37", [11, 18, 26, 28, 23, 16, 10]),
    ("Вега",  "21:02", [18, 35, 57, 72, 60, 43, 24]),
    ("Луч",   "21:46", [10, 22, 31, 39, 34, 21, 13]),
]


def main():
    print(f"Казань · Окна наблюдения от {MIN_ANGLE}° над горизонтом\n")
    observations = []
    for name, time, angles in PASSES:
        start = datetime.strptime(time, "%H:%M")
        for window in visible_windows(start, angles, MIN_ANGLE):
            observations.append((name, window))

    if not observations:
        print("Ни один спутник не достиг заданной высоты.")
        return

    print("Время         Спутник Пик")
    for name, window in observations:
        print(f"{window.start:%H:%M}–{window.end:%H:%M}   {name:<7} {window.peak:2}°")

    name, best = max(observations, key=lambda item: item[1].peak)
    print(f"\nСамый высокий пролёт: {name} · {best.peak}° в {best.peak_time:%H:%M}")


if __name__ == "__main__":
    main()
