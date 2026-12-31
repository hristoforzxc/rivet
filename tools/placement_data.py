"""Permanently pinned public issue text and inert Git trees for file retrieval."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha1, sha256
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
from urllib.request import urlopen

from rivet.workspace import _allowed, _file_limit, _validate
from .panel_data import digest
from .scorecard import require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'benchmarks/018'
BASE = 'f26b578e2e2544bfed94ba84eb541ee236e3ccb1'
SOURCES = {
    'swe': ('SWE-bench/SWE-bench_Verified', '78f471bf655a3137b2e8a75af1501690ec009ec3',
            '030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25'),
    'loc': ('czlll/Loc-Bench_V1', 'c44cf3b74e07ca642cec841b471a9939907c12a7',
            '8df0833c2c1276c5837aab923d489ab97d7654529abe759d0f59242c4978a662'),
}
# Whole projects, not individual issues selected by score. No development repository recurs in either test.
GROUPS = {
    'dev': ('swe', {'pylint-dev/pylint': 10, 'pytest-dev/pytest': 19, 'sphinx-doc/sphinx': 44}),
    'science': ('swe', {'astropy/astropy': 22, 'matplotlib/matplotlib': 34, 'mwaskom/seaborn': 2,
                        'pydata/xarray': 22, 'scikit-learn/scikit-learn': 32}),
    'data': ('loc', {'dask/dask': 20, 'matplotlib/matplotlib': 5, 'modin-project/modin': 12,
                     'pandas-dev/pandas': 22, 'scikit-learn/scikit-learn': 19, 'sqlfluff/sqlfluff': 6,
                     'tobymao/sqlglot': 15}),
}
REPOS = {repo for _, counts in GROUPS.values() for repo in counts}


def sha(raw):
    return sha256(raw).hexdigest()


@dataclass(frozen=True)
class Issue:
    key: str
    repo: str
    revision: str
    text: str

    def manifest(self):
        return dict(key=self.key, repo=self.repo, revision=self.revision, text_sha256=sha(self.text.encode()))


def _dataset(directory, name):
    path = directory / (name + '.parquet')
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 8_000_000 and
            sha(path.read_bytes()) == SOURCES[name][2], 'Missing or modified dataset')
    import duckdb
    return duckdb.read_parquet(str(path))


def _rows(directory, group, columns):
    name, counts = GROUPS[group]
    source = _dataset(directory, name)
    for repo, n in counts.items():
        rows = source.filter(f"repo = '{repo}'").project('instance_id, ' + columns).order('instance_id').fetchall()
        require(len(rows) == n, 'Unexpected number of issues')
        for key, *values in rows:
            require(re.fullmatch(re.escape(repo.replace('/', '__')) + r'-[0-9]+', key), 'Bad issue ID')
            yield key, repo, *values


def issues(directory, group):
    for key, repo, revision, text in _rows(directory, group, 'base_commit, problem_statement'):
        require(re.fullmatch('[0-9a-f]{40}', revision) and isinstance(text, str) and 0 < len(text) <= 64_000,
                'Invalid base or issue text')
        yield Issue(key, repo, revision, text)


def protocol(directory):
    groups = {g: [q.manifest() for q in issues(directory, g)] for g in GROUPS}
    all_rows = [q for part in groups.values() for q in part]
    require(len({q['key'] for q in all_rows}) == len({q['text_sha256'] for q in all_rows}) == len(all_rows),
            'Repeated issue or problem statement')
    return dict(version=1, baseline=BASE, sources=SOURCES, groups=groups,
                input='Unedited issue text and eligible UTF-8 files from its base commit in Git tree order.',
                output='The related paths in the actual initial workspace snapshot, at most five per issue.',
                target='Original paths in the code patch, excluding newly created paths. No test_patch or hints.',
                primary='At least one target among the first five paths. All issues count, including errors and no hits.',
                secondary=['First path hit', 'First three hit', 'All target paths in five', 'Mean reciprocal rank at five'],
                tests='Compare top-five hits to the baseline within each test set, two-sided exact McNemar, Holm over two sets.',
                constraints=dict(hints=5, chars=3000, scans=1, max_seconds=10, ast_files=64, ast_chars=3_000_000),
                search='At most 12 variants on dev. Keep the highest hit@5 with no hit@1 or MRR regression, '
                       'breaking ties by MRR then hit@1. Require a gain of at least 10 points in dev hit@5, '
                       'no navigation test regressions, no errors, no model calls. Freeze before either test.',
                validation='Two disjoint issue sets. Both must gain 10 percentage points with Holm p below 0.05 '
                           'for a confirmed gain. Two repositories occur in both tests. Report each test separately.',
                limits='File retrieval only. No patch generation, no execution of repository code, no model calls.')


def _relative(name):
    return bool(name and '\\' not in name and not name.startswith('/') and
                all(p not in ('', '.', '..') and ':' not in p for p in name.split('/')))


def origins(patch):
    """Take old names from file headers, never patch-like text inside a hunk."""
    headers = [line for line in patch.splitlines() if line.startswith('diff --git ')]
    require(headers, 'Code patch has no files')
    targets = set()
    for block in re.split(r'(?m)^diff --git ', patch)[1:]:
        head = block.partition('\n@@')[0].splitlines()
        original = next((s[4:].split('\t')[0] for s in head if s.startswith('--- ')), None)
        if original == '/dev/null' or any(s.startswith('new file mode ') for s in head):
            continue
        if original is None:
            original = head[0].split(' b/', 1)[0]
        require(original.startswith('a/') and _relative(original[2:]), 'Unrecognized patch path')
        targets.add(original[2:])
    return sorted(targets)


def targets(directory, group):
    # Deliberately separate from the query loader. Only the grader projects this field.
    return {key: origins(patch) for key, _, patch in _rows(directory, group, 'patch')}


def _git(directory, *args, stdin=b'', timeout=120):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('GIT_', 'GH_', 'HOLLOW_', 'OPENAI_', 'GITHUB_'))}
    env.update(GIT_TERMINAL_PROMPT='0', GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull,
               GIT_NO_REPLACE_OBJECTS='1', GIT_NO_LAZY_FETCH='1')
    reply = subprocess.run(['git', '-C', str(directory), '-c', 'credential.helper=', '-c', 'core.hooksPath=' + os.devnull,
                            '-c', 'fetch.fsckObjects=true', '-c', 'gc.auto=0', *args],
                           input=stdin, capture_output=True, env=env, timeout=timeout)
    require(not reply.returncode, 'Git failed during ' + args[0])
    return reply.stdout


def repo_path(directory, repo):
    require(repo in REPOS, 'Unregistered repository')
    path = directory / (repo.split('/')[1] + '.git')
    require(not path.is_symlink() and path.resolve().parent == directory.resolve(), 'Invalid Git cache')
    return path


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (label, ref, expected) in SOURCES.items():
        path = directory / (name + '.parquet')
        if not path.exists():
            url = f'https://huggingface.co/datasets/{label}/resolve/{ref}/data/test-00000-of-00001.parquet'
            with urlopen(url, timeout=90) as response:
                content = response.read(8_000_000)
            require(sha(content) == expected, 'Download digest mismatch')
            with path.open('xb') as out:
                out.write(content)
    plan = protocol(directory)
    for repo in sorted(REPOS):
        root = repo_path(directory, repo)
        if not root.exists():
            root.mkdir()
            _git(root, 'init', '--bare', '--quiet')
        require(_git(root, 'rev-parse', '--is-bare-repository').strip() == b'true', 'Expected a bare cache')
        revisions = {row['revision'] for rows in plan['groups'].values() for row in rows if row['repo'] == repo}
        def known():
            raw = _git(root, 'for-each-ref', '--format=%(objectname) %(objecttype) %(refname)', 'refs/rivet/')
            return {a for a, b, ref in (r.split() for r in raw.decode().splitlines()) if b == 'commit' and ref == 'refs/rivet/'+a}
        if missing := revisions - known():
            _git(root, 'fetch', '--no-tags', '--depth=1', '--no-write-fetch-head', '--no-recurse-submodules',
                 '--no-auto-maintenance', '--atomic', 'https://github.com/' + repo + '.git',
                 *(r + ':refs/rivet/' + r for r in sorted(missing)), timeout=600)
        require(revisions <= known(), 'Missing base revision')
        print(repo, len(revisions), 'commits', flush=True)
    return plan


def _tree(path, revision):
    require(re.fullmatch('[0-9a-f]{40}', revision), 'Expected a full commit ID')
    raw = _git(path, 'ls-tree', '-rzl', revision)
    require(raw.endswith(b'\0'), 'No Git tree')
    entries = []
    for row in raw[:-1].split(b'\0'):
        head, name = row.split(b'\t', 1)
        mode, kind, oid, size = head.split()
        if mode not in (b'100644', b'100755') or kind != b'blob':
            continue
        name = name.decode('utf8')
        require(_relative(name), 'Unsafe tree path')
        if all(_allowed(part) for part in name.split('/')) and int(size) <= _file_limit(PurePosixPath(name)):
            entries.append((name, oid, int(size)))
    require(12 < len(entries) <= 40_000 and sum(n for _, _, n in entries) <= 256 * 1024**2, 'Unexpected tree size')
    return entries


def _blobs(path, requests):
    if not requests:
        return
    raw = _git(path, 'cat-file', '--batch', stdin=b''.join(h + b'\n' for h in requests))
    cursor = 0
    for name, size in requests.items():
        end = raw.index(b'\n', cursor)
        header = name + b' blob ' + str(size).encode()
        require(raw[cursor:end] == header, 'Wrong Git object')
        cursor = end + 1 + size
        content = raw[end+1:cursor]
        expected = sha1(b'blob ' + str(size).encode() + b'\0' + content).hexdigest().encode()
        require(expected == name and raw[cursor:cursor+1] == b'\n', 'Corrupt blob')
        cursor += 1
        try:
            _validate(content, size)
            text = content.decode('utf8')
        except ValueError:
            text = None
        yield name, text
    require(cursor == len(raw), 'Extra Git output')


class Trees:
    """Share identical checked blobs across revisions. Never check out or import the source."""
    def __init__(self, directory):
        self.directory = directory
        self.cache = OrderedDict()
        self.chars = 0

    def read(self, issue):
        path = repo_path(self.directory, issue.repo)
        table = _tree(path, issue.revision)
        requests = {h: n for _, h, n in table if h not in self.cache}
        for h, text in _blobs(path, requests):
            self.cache[h] = text
            self.chars += len(text or '')
        files = {}
        for name, h, _ in table:
            self.cache.move_to_end(h)
            if self.cache[h] is not None:
                files[name] = self.cache[h]
        while self.chars > 64 * 1024**2 or len(self.cache) > 30_000:
            self.chars -= len(self.cache.popitem(last=False)[1] or '')
        require(len(files) > 12, 'Not a multi-file project')
        inventory = [(name, h.decode()) for name, h, _ in table if name in files]
        return files, digest(inventory)
