"""Продолжить проверенный план Hollow с общим лимитом новых попыток и паузами при сбоях."""

import argparse
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
import time

from bench import metrics, study
from rivet import provider
from tools import freeze_like, paired


_CONDITIONS = dict(schema=2, provider=provider.DEFAULT_BASE_URL + '/responses', model='gpt-6.2-sol',
                   sent_effort=None, observed_effort_required=None, store=False, stream=True,
                   calls=10, seconds=240, output=8192, score_seconds=10, score_hash_seed=42)
_TRANSIENT = {
    **{f'http_{n}': (kind, (n,)) for n, kind in paired._RETRY_ERRORS.items()},
    'http_524': ('transport', (524,)),
    'connection': ('transport', (None, 200)),
    'upstream_timeout': ('timeout', (None, 200)),
    'response_failed': ('protocol', (200,)),
    'gateway_concurrency_limit': ('rate', (200,)),
    'gateway_queue_full': ('rate', (200,)),
}

# The progress callback supplies the actual completion order, including the last
# in-flight slot in a two-worker run. Timestamps and filenames cannot tell us that.
_RUN = '''
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from bench import study
root = Path.cwd().parent
order = []
def capture(row, *_):
    order.append(study._filename(row['key'], row['attempt']))
study.run(root, int(sys.argv[1]), progress=capture)
study.audit(root)
print(json.dumps(order))
'''


def _launch(root, limit):
    result = subprocess.run([sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-c', _RUN, str(limit)],
                            cwd=root / 'frozen', stdin=subprocess.DEVNULL, capture_output=True)
    if result.returncode:
        raise ValueError(f'Запуск или аудит завершился с кодом {result.returncode}. Проверьте план вручную.')
    return json.loads(result.stdout)


def _snapshot(root):
    if os.path.lexists(root / 'checkpoint.json'):
        raise ValueError('Срез доступен только для чтения.')
    names = {'attempts', 'scores', 'plan.json', 'frozen', 'report.md', 'summary.json', 'audit.json', '.lock'}
    if any(p.name not in names or p.is_symlink() or p.is_junction() for p in root.iterdir()):
        raise ValueError('Посторонний файл или ссылка в каталоге плана.')
    plan = paired._read(root / 'plan.json')
    if (paired._digest({k: plan[k] for k in _CONDITIONS}) != paired._digest(_CONDITIONS)
            or plan['source'].keys() != set(study._SOURCES) or plan['kind'] not in ('calibration', 'full')
            or type(plan['jobs']) is not int or plan['jobs'] not in (1, 2)):
        raise ValueError('Неизвестный план или изменённые условия Hollow.')
    freeze_like._check_tree(root, plan['source'])
    result, _ = paired.verify(root)
    # Check the human-readable report with the product order used by bench.metrics.
    records, rows = {}, []
    for path in (root / 'scores').iterdir():
        score = paired._read(path)
        row = paired._read(root / 'attempts' / path.name)
        if score['submission'] != row['id']:
            raise ValueError('Оценка относится к другой попытке.')
        records[path.name] = score['id']
        rows.append(dict(key=row['key'], elapsed=row['elapsed'], attempt=row['attempt'], api=row['api'],
                         status=score['status'], reason=score['reason']))
    summary = metrics.summarize(plan, rows)
    if (result['id'] != plan['id'] or paired._digest(summary) != paired._digest(result)
            or metrics.markdown(summary) != (root / 'report.md').read_text(encoding='utf-8')):
        raise ValueError('Данные или отчёт расходятся с аудитом.')
    return result, records, plan['jobs']


def _retry_after(api, reason):
    if reason not in _TRANSIENT or not api['events']:
        raise ValueError('Нет подтверждения временного сбоя API.')
    kind, codes = _TRANSIENT[reason]
    event = api['events'][-1]
    last = event['attempts'][-1]
    if (any((item['failure'], item['reason']) != (kind, reason) for item in (api, event, last))
            or event['completed'] is not False or event['model'] not in (None, _CONDITIONS['model'])
            or event['sent_effort'] is not None or not provider.valid_observed_effort(event['effort'])
            or last['http'] not in codes
            or (last['http'] is not None and type(last['http']) is not int)):
        raise ValueError('Данные последнего запроса противоречат причине сбоя.')
    delay = last.get('retry_after', 0)
    if type(delay) not in (float, int) or not isfinite(delay) or not 0 <= delay <= 300:
        raise ValueError('Задержка Retry-After вне допустимого диапазона для автоповтора.')
    return delay


def _pause(root, order, jobs):
    delay = streak = 0
    stopped = None
    for index, name in enumerate(order):
        score = paired._read(root / 'scores' / name)
        if score['status'] == 'infra':
            row = paired._read(root / 'attempts' / name)
            delay = max(delay, _retry_after(row['api'], score['reason']))
            streak += 1
            if streak == 3:
                stopped = index
        else:
            streak = 0
    if stopped is None or len(order) - stopped > jobs:
        raise ValueError('Нет подтверждения остановки после трёх последовательных сбоев.')
    return delay


def _wait(seconds):
    print(f'Пауза перед продолжением: {seconds:g} с.', flush=True)
    time.sleep(seconds)


def resume(root, attempts, resumes):
    if type(attempts) is not int or attempts < 1 or type(resumes) is not int or not 0 <= resumes <= 3:
        raise ValueError('Нужен положительный лимит попыток и от 0 до 3 возобновлений.')
    root = Path(root).resolve(strict=True)
    current, records, jobs = _snapshot(root)
    for index in range(resumes + 1):
        if current['complete']:
            return 0
        print(f"{current['id'][:12]} · зачтено {current['valid']}/{current['planned']} · "
              f'осталось попыток: {attempts}', flush=True)
        order = _launch(root, attempts)
        updated, after, _ = _snapshot(root)
        if (updated['id'] != current['id'] or not records.items() <= after.items()
                or not isinstance(order, list) or not 0 < len(order) <= attempts
                or len(set(order)) != len(order) or set(order) != after.keys() - records.keys()):
            raise ValueError('Изменились прежние записи или не подтверждены новые попытки.')
        current, records = updated, after
        attempts -= len(order)
        print(f"Аудит: {current['valid']}/{current['planned']} · сбоев: {current['infra']} · "
              f"полных троек: {sum(s['matched'] for s in current['suites'].values())}", flush=True)
        if current['complete']:
            return 0
        if not attempts:
            print('Достигнут лимит новых попыток.')
            return 3
        delay = _pause(root, order, jobs)
        if index == resumes:
            print('План приостановлен после сбоев API.')
            return 3
        _wait(max(30 * 2 ** index, delay))
        if _snapshot(root) != (current, records, jobs):
            raise ValueError('План изменился во время паузы.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='доверенный каталог прогона с audit.json')
    parser.add_argument('--attempts', type=int, required=True, help='общий лимит новых попыток, включая сбои')
    parser.add_argument('--resumes', type=int, default=0, choices=range(4), help='автовозобновления после пауз')
    args = parser.parse_args(argv)
    try:
        return resume(args.root, args.attempts, args.resumes)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError, RecursionError) as e:
        print(f'Продолжение остановлено: {e}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
