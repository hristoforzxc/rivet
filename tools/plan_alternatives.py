"""Post-hoc check of Natural Plan disagreements. Never changes a grade or a prediction."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

from bench import study
from . import plan_report as report, plan_split as split, plan_trial as trial
from .scorecard import require


def calendar_reference(row):
    prefix = 'Here is the proposed time: '
    text = row['golden_plan'].strip()
    require(text.startswith(prefix), 'Unrecognized calendar reference')
    return text[len(prefix):]


def trip_reference(row):
    """Spell out the reference's ordered city stays using the scorer's shared flight day."""
    cities = row['cities'].split('**')
    lengths = [int(d) for d in row['durations'].split('**')]
    require(len(cities) == len(lengths) == len(set(cities)) == int(row['num_cities'])
            and len(cities) >= 2 and all(cities) and min(lengths) >= 1, 'Invalid trip reference')
    day, lines = 1, []
    for i, (city, days) in enumerate(zip(cities, lengths, strict=True)):
        if i:
            lines.append(f'Day {day}: Fly from {cities[i-1]} to {city}.')
        end = day + days - 1
        lines.append(f'Days {day}-{end}: {city}.')
        day = end
    return '\n'.join(lines)


def compare(folder):
    # Prediction and grading have finished before we format the references.
    # Reproduce the whole ledger so no rejected entry can be silently dropped.
    view = report.read()
    run = trial.measure(folder)
    require(run['id'] == view['id'] and study._bytes(run) + b'\n' == trial.RESULT.read_bytes(), 'Different run')
    counts = {}
    for suite, format_reference in ((split.SETS[0], calendar_reference), (split.SETS[2], trip_reference)):
        rows = split.source(folder, suite)
        disputed = [r for r in run['records'] if r['suite'] == suite and r['strict'] and r['outcome'] == 'incorrect']
        require(len(disputed) == view['cross'][suite]['constraints_only'], 'Different disagreement count')
        texts = {r['task']: format_reference(rows[r['task']]) for r in disputed}
        original = trial.score(folder, suite, texts) if texts else {}
        for r in disputed:
            key = r['task']
            require(original[key] == [True, True], 'A reference did not pass both checks')
            require(sha256(texts[key].encode()).hexdigest() != r['answer_sha256'], 'Identical answers')
        counts[suite] = len(disputed)
    require(not any(view['cross'][s]['original_only'] for s in split.SETS)
            and not view['cross'][split.SETS[1]]['constraints_only'], 'Additional disagreements need review')
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    for name, count in compare(parser.parse_args(argv).data).items():
        print(name, count, 'distinct answers and references passing the constraint check')


if __name__ == '__main__':
    main()
