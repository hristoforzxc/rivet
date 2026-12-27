"""Measure Rivet's serialized request bodies offline on identical tool sequences.

Run with a trusted checkout as the baseline. No provider calls, credentials, or
benchmark inputs are needed. The caller's fixed responses do not measure skill.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from difflib import unified_diff
from hashlib import sha256
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Scenario:
    name: str
    files: dict[str, str]
    actions: tuple[tuple[str, dict], ...]
    expected: str
    execute: bool = True

    @property
    def edits(self):
        if self.actions and self.actions[0][0] == 'edit':
            return {e['path']: e['new'] for e in self.actions[0][1]['edits']}
        return {}


def cases():
    source = ''.join(f'row {i:05d}  =  {i*i}   # пример отчёта 📐\r\n' for i in range(1900))
    name = 'report.txt'
    files = {name: source}
    for label, offsets in [('nearby', (0, 1500, 3000, 5200)), ('backward', (9300, 6400, 0)),
                           ('same-page', (1100, 1100, 1100, 1100)), ('separate', (0, 16000, 32000)),
                           ('eviction', tuple(range(0, 3500, 500)))]:
        yield Scenario(label, files, tuple(('read', dict(path=name, offset=n)) for n in offsets), 'read')
    listing = {f'exports/q{i:04d}_ledger_for_the_finance_department.txt': f'amount = {i}\n' for i in range(150)}
    for query, action in [('amount', 'search'), ('ledger', 'files')]:
        yield Scenario(action, listing, tuple((action, dict(query=query, offset=n)) for n in (0, 20, 0, 0)), action)
    for ext, delimiter, n, execute in [('csv', ',', 940, True), ('tsv', '\t', 650, True),
                                      ('csv', ',', 20, True), ('csv', ',', 940, False)]:
        path = 'expenses.' + ext
        dataset = 'row' + delimiter + 'amount' + delimiter + 'note\n' + ''.join(
            f'{i}{delimiter}{i%23}{delimiter}"entry {i}"\n' for i in range(n))
        data = {path: dataset, 'main.py': '# Read from a local export.\n'}
        if execute:
            snippet = ('import csv\nwith open(' + repr(path) + ', encoding="utf8", newline="") as f:\n'
                       '    rows = list(csv.DictReader(f, delimiter=' + repr(delimiter) + '))\n'
                       'print(len(rows), sum(int(x["amount"]) for x in rows))')
            yield Scenario(f'{ext}-{n}', data, (('check', dict(code=snippet)),), f'{n} {sum(i%23 for i in range(n))}')
        else:
            yield Scenario('static', data, (('read', dict(path=path, offset=0)),), 'read', False)
    yield Scenario('one-file', {'main.py': 'def run(): return 3\n'},
                   (('check', {'code': 'import main\nprint(main.run())'}),), '3')
    tables = {'northern.txt': 'northern stations\n', 'southern.txt': 'southern stations\n'}
    replacement = [dict(path=path, old=None, new=''.join(
        f'Zone {idx} / Station {n:03d}   {n*n:06d}\r\n' for n in range(228))) for idx, path in enumerate(tables)]
    yield Scenario('review', tables, (('edit', dict(edits=replacement)),
                                      ('read', dict(path='southern.txt', offset=0))), 'review', False)


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def checkout(folder: Path, name: str):
    init = (folder / 'rivet' / '__init__.py').resolve(strict=True)
    spec = importlib.util.spec_from_file_location(name, init)
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    try:
        spec.loader.exec_module(package)
        agent = importlib.import_module(name + '.agent')
        provider = importlib.import_module(name + '.provider')
        ensure(Path(agent.__file__).parent == init.parent, 'Loaded a different engine')
        yield package.__version__, agent, provider
    finally:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + '.'):
                del sys.modules[key]


def expanded(item, earlier, contents=None):
    result = json.loads(item['output'])
    if 'whole_file_in_snapshot_contents' in result:
        path = result.pop('whole_file_in_snapshot_contents')
        ensure(contents is not None and path in contents and 'text' not in result, 'Invalid draft reference')
        result['text'] = contents[path]
    if 'text_parts' in result:
        pieces = []
        for part in result.pop('text_parts'):
            if isinstance(part, str):
                pieces.append(part)
            else:
                a, b = part['text_slice']
                source = earlier[part['read_result']]['text']
                ensure(0 <= a < b <= len(source), 'Invalid page bounds')
                pieces.append(source[a:b])
        result.pop('join')
        result['text'] = ''.join(pieces)
    for field, label in [('text', 'whole_file_in_read_result'), ('matches', 'matches_in_result'),
                         ('files', 'files_in_result')]:
        if label in result:
            result[field] = earlier[result.pop(label)][field]
    return result


def review_data(case, snapshot, readings):
    """Reconstruct the edited files and unified diffs without importing either engine's decoder."""
    expected = case.edits
    contents = snapshot['contents'].copy()
    for path, key in snapshot.get('whole_files_in_read_results', {}).items():
        ensure(path not in contents, 'Ambiguous draft')
        contents[path] = readings[key]['text']
    ensure(contents == expected and sorted(snapshot['changed']) == sorted(expected), 'Draft changed')
    ensure(set(snapshot['diffs']) == set(expected), 'Missing review diff')
    diffs = {}
    for path, new in expected.items():
        lines = new.splitlines(keepends=True)
        diff = snapshot['diffs'][path]
        if isinstance(diff, dict):
            parts = []
            for part in diff['parts']:
                if isinstance(part, str):
                    parts.append(part)
                else:
                    first, last = part['added_lines']
                    ensure(path in snapshot['contents'] and 1 <= first <= last <= len(lines), 'Invalid line span')
                    parts.extend('+' + line for line in lines[first - 1:last])
            diff = ''.join(parts)
        original = case.files[path].splitlines(keepends=True)
        ensure(diff == ''.join(unified_diff(original, lines, 'a/' + path, 'b/' + path)), 'Review diff changed')
        diffs[path] = diff
    return dict(contents=contents, diffs=diffs, revision=snapshot['revision'])


def check_inputs(case, packet):
    items = packet['input']
    staged = [json.loads(item['content'].split('\n', 1)[1]) for item in items
              if item.get('content', '').startswith('Current staged snapshot (data):\n')]
    ensure(len(staged) <= 1, 'Ambiguous review snapshot')
    calls = {}
    expected = {f'tool-{i}': action for i, action in enumerate(case.actions, 1)}
    for item in items:
        if item.get('type') != 'function_call':
            continue
        key = item['call_id']
        action = item['name'], json.loads(item['arguments'])
        ensure(key not in calls and expected.get(key) == action, 'Duplicate or altered call')
        calls[key] = action
    prior = {}
    for item in items:
        if item.get('type') != 'function_call_output':
            continue
        key = item['call_id']
        ensure(key in calls and key not in prior, 'Unpaired or duplicate tool output')
        name, args = calls[key]
        observation = expanded(item, prior, staged[0]['contents'] if staged else None)
        ensure(observation.get('ok') is True, f'{case.name}: tool did not complete')
        if name == 'read':
            offset = args['offset']
            contents = (case.edits if staged else case.files)[args['path']]
            end = offset + 16_000
            ensure(observation['text'] == contents[offset:end], 'Read did not round-trip')
            ensure(observation['next_offset'] == (end if end < len(contents) else None), 'Wrong next offset')
        elif name == 'check':
            ensure(observation['output'].strip() == case.expected, 'Incorrect calculation')
        elif name in ('search', 'files'):
            field = 'matches' if name == 'search' else 'files'
            ensure(len(observation[field]) > 1, 'Missing search or listing data')
        else:
            raise ValueError('Unexpected action')
        prior[key] = observation
    ensure(list(calls) == list(prior), 'Tool call lost its output')
    if staged:
        prior['tool-1'] = review_data(case, staged[0], prior)
    for item in items:
        if not item.get('content', '').startswith('Initial workspace snapshot:'):
            continue
        snapshot = json.loads(item['content'].split('\n', 1)[1])
        for path, text in snapshot.get('contents', {}).items():
            ensure(case.files[path] == text, 'Truncated contents')
        for path, ref in snapshot.get('whole_files_in_read_results', {}).items():
            ensure(case.files[path] == prior[ref]['text'], 'Wrong file reference')
        for path, view in snapshot.get('data_previews', {}).items():
            ensure(view['prefix'] == case.files[path][:view['next_offset']] and
                   view['total_chars'] == len(case.files[path]), 'Invalid table preview')
    return prior


class Recorder:
    def __init__(self, case, provider):
        self.case = case
        self.provider = provider
        self.sizes = []
        self.observations = []

    def respond(self, body, timeout):
        packet = self.provider._prepare(body, {})
        i = len(self.sizes)
        self.sizes.append(len(packet))
        actual = check_inputs(self.case, json.loads(packet))
        if i:
            ensure(f'tool-{i}' in actual, 'Last action was omitted')
        self.observations.append(actual)
        if i == len(self.case.actions):
            item = {'type': 'message', 'content': [{'type': 'output_text', 'text': 'Done'}]}
        else:
            name, args = self.case.actions[i]
            ensure(name in {t['name'] for t in body['tools']}, 'Scripted tool unavailable')
            item = {'type': 'function_call', 'call_id': f'tool-{i+1}', 'name': name,
                    'arguments': json.dumps(args, ensure_ascii=False)}
        return {'status': 'completed', 'output': [item]}


def measure(folder, label):
    rows = {}
    with checkout(folder, '_context_study_' + label) as (version, agent, provider):
        for case in cases():
            ensure(case.name not in rows, 'Duplicate scenario')
            with tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                for name, text in case.files.items():
                    dest = home / name
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    dest.write_bytes(text.encode())
                client = Recorder(case, provider)
                space = agent.Workspace(home)
                task = 'Update both tables.' if case.edits else 'Inspect the files and report your findings.'
                # Reserve one unused repair call. Otherwise the static reviewer cannot read a file.
                result = agent.solve(space, task, execute=case.execute, client=client,
                                     limit=len(case.actions) + 1 + bool(case.edits))
                ensure(result['calls'] == len(case.actions)+1 and result['answer'] == 'Done', 'Call budget drift')
                ensure({c['path']: c['after'] for c in space.changes()} == case.edits, 'Unexpected staged change')
                saved = {f.relative_to(home).as_posix(): f.read_bytes() for f in home.rglob('*') if f.is_file()}
                ensure(saved == {f: t.encode() for f, t in case.files.items()}, 'Project changed')
                observations = json.dumps(client.observations, sort_keys=True, separators=(',', ':')).encode()
                rows[case.name] = dict(bytes=sum(client.sizes), calls=result['calls'],
                                       observations=sha256(observations).hexdigest(), verified=result['verified'])
    return version, rows


def compare(baseline, current=ROOT):
    before, old = measure(baseline, 'old')
    after, new = measure(current, 'new')
    ensure(bool(old) and list(old) == list(new), 'Scenario coverage changed')
    rows = []
    for name, a in old.items():
        b = new[name]
        ensure(all(a[k] == b[k] for k in ('calls', 'observations', 'verified')), f'{name}: behavior changed')
        rows.append(dict(scenario=name, calls=a['calls'], before=a['bytes'], after=b['bytes'],
                         observations_sha256=a['observations'], verified=a['verified']))
    return dict(baseline=before, current=after, unit='serialized request bytes', scenarios=rows,
                totals={key: sum(r[key] for r in rows) for key in ('before', 'after', 'calls')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True, help='Trusted checkout containing rivet/')
    p.add_argument('--json', action='store_true')
    p.add_argument('--check', type=Path, help='Re-run the comparison and check a saved JSON report')
    opts = p.parse_args()
    data = compare(opts.baseline)
    if opts.check and json.loads(opts.check.read_text(encoding='utf-8')) != data:
        p.error('Saved request sizes or observations differ from this run')
    if opts.json:
        print(json.dumps(data, indent=2))
        return
    print(f"| Scenario | Calls | {data['baseline']} (B) | {data['current']} (B) | Change |")
    print('|---|---:|---:|---:|---:|')
    for r in [*data['scenarios'], dict(scenario='Total', **data['totals'])]:
        print(f"| {r['scenario']} | {r['calls']} | {r['before']} | {r['after']} | "
              f"{100*(r['after']/r['before']-1):+.1f}% |")
    print('\nIdentical scripted calls, decoded tool results and verification states. No model or billing data.')


if __name__ == '__main__':
    main()
