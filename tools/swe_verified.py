"""Prepare a pinned public SWE-bench Verified case or write one unscored prediction."""

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from urllib.parse import urlencode

from rivet import __version__, agent, provider
from rivet.workspace import Workspace


ROOT = Path(__file__).resolve().parents[1]
DATASET = 'SWE-bench/SWE-bench_Verified'
MODEL = 'gpt-6.2-sol'
PUBLIC = ('instance_id', 'repo', 'base_commit', 'problem_statement')
MAX_ARCHIVE = 32 << 20
MAX_TAR = 96 << 20


@dataclass(frozen=True)
class Case:
    instance_id: str
    repo: str
    offset: int
    base_commit: str
    tree: str
    statement_sha256: str


# Only reviewed public issues. Pin the statement and the *uncompressed Git tree*;
# an index into the viewer, a tar filename or a local HEAD alone is insufficient.
SYM = Case('sympy__sympy-15976', 'sympy/sympy', 453,
           '701441853569d370506514083b995d11f9a130bd',
           'd1b60b750de1bab2c5a69738e93fcd7110423117',
           '2b1a85414c4df764477586489a407c5be000ef58e9ae013aef7711bb9c2f4f75')
CASES = {SYM.instance_id: SYM}


class Invalid(Exception):
    """A diagnostic with no arbitrary source, provider, credential or model text."""


def _require(ok, reason):
    if not ok:
        raise Invalid(reason)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True) + '\n').encode()


def _save(path, data):
    with path.open('xb') as f:
        f.write(data)


def _bounded(stream, limit):
    data = stream.read(limit + 1)
    _require(0 < len(data) <= limit, 'empty or oversized input')
    return data


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _download(url, limit):
    # Only the two fixed HTTPS origins below. Never forward a provider header.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    with opener.open(url, timeout=60) as response:
        _require(response.status == 200, 'unexpected download status')
        return _bounded(response, limit), response.headers.get('X-Revision')


def _fetch_public(case):
    query = urlencode(dict(dataset=DATASET, config='default', split='test', offset=case.offset, length=1))
    data, revision = _download('https://datasets-server.huggingface.co/rows?' + query, 4 << 20)
    page = json.loads(data.decode())
    features = {f['name']: f['type'].get('dtype') for f in page['features']}
    _require(all(features.get(k) == 'string' for k in PUBLIC) and page['partial'] is False
             and len(page['rows']) == 1, 'unexpected dataset schema or row count')
    entry = page['rows'][0]
    _require(entry['row_idx'] == case.offset and entry['truncated_cells'] == [], 'wrong or truncated row')
    _require(revision is None or re.fullmatch('[a-f0-9]{40}', revision), 'invalid revision')
    # No raw row, hints, grader data or response body crosses this boundary.
    return {k: entry['row'][k] for k in PUBLIC}, revision


def _issue(case, path):
    if path is None:
        public, revision = _fetch_public(case)
    else:
        with path.open('rb') as f:
            public, revision = json.loads(_bounded(f, 1 << 20).decode()), None
    _require(isinstance(public, dict) and set(public) == set(PUBLIC)
             and all(isinstance(public[k], str) and public[k].strip() for k in PUBLIC)
             and all(public[k] == getattr(case, k) for k in PUBLIC[:-1])
             and _sha(public['problem_statement'].encode()) == case.statement_sha256,
             'public issue does not match pin')
    return public, revision


def _git(home, *args, data=b'', objects=None):
    # Always use a fresh, external object database and config. Even for local input,
    # don't run Git from the supplied repository or read its hooks, index or config.
    env = {k: os.environ[k] for k in ('PATH', 'SystemRoot') if k in os.environ}
    env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM='1',
               HOME=str(home), GIT_NO_REPLACE_OBJECTS='1', GIT_NO_LAZY_FETCH='1',
               GIT_TERMINAL_PROMPT='0', GIT_ALLOW_PROTOCOL='', GIT_LITERAL_PATHSPECS='1')
    if objects is not None:
        _require(os.pathsep not in str(objects) and objects.is_dir(), 'missing local Git object database')
        env['GIT_ALTERNATE_OBJECT_DIRECTORIES'] = str(objects)
    git = shutil.which('git')
    _require(git, 'Git unavailable')
    command = [git, '-c', 'core.autocrlf=false', '-c', 'core.fileMode=false',
               '--git-dir=' + str(home / 'index.git'), '--work-tree=' + str(home / 'src'), *args]
    result = subprocess.run(command, cwd=home, env=env, input=data, capture_output=True, timeout=90)
    _require(result.returncode == 0, 'git ' + args[0] + ' failed')
    return result.stdout


def _prefix(case):
    return case.repo.split('/')[1] + '-' + case.base_commit


def _archive(home, case, source):
    if source is None:
        url = f'https://codeload.github.com/{case.repo}/tar.gz/{case.base_commit}'
        return _download(url, MAX_ARCHIVE)[0]
    if source.is_file():
        with source.open('rb') as f:
            return _bounded(f, MAX_ARCHIVE)
    objects = source / '.git' / 'objects'
    if not objects.is_dir():
        objects = source / 'objects'  # bare public mirror
    oid = _git(home, 'rev-parse', '--verify', case.base_commit + '^{tree}', objects=objects)
    _require(oid.strip().decode() == case.tree, 'wrong local commit tree')
    raw = _git(home, 'archive', '--format=tar', '--prefix=' + _prefix(case) + '/',
               case.base_commit, objects=objects)
    _require(len(raw) <= MAX_TAR, 'oversized local archive')
    return gzip.compress(raw, mtime=0)


def _unpack(root, case, archive):
    with gzip.GzipFile(fileobj=io.BytesIO(archive)) as stream:
        raw = _bounded(stream, MAX_TAR)
    seen, executables = set(), []
    total = files = 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as tar:
        _require(tar.pax_headers.get('comment') == case.base_commit, 'wrong archive commit')
        for index, member in enumerate(tar):
            total += member.size
            _require(index < 20000 and 0 <= member.size <= 16 << 20 and total <= MAX_TAR
                     and (member.isdir() or member.type in (tarfile.REGTYPE, tarfile.AREGTYPE))
                     and not member.sparse, 'unsupported archive entry')
            prefix, *parts = member.name.split('/')
            _require(prefix == _prefix(case) and (parts or member.isdir()), 'wrong archive prefix')
            for part in parts:
                _require(part and not part.endswith(('.', ' ')) and not PureWindowsPath(part).is_reserved()
                         and part.casefold() not in {'.git', 'runs', 'frozen', 'secrets'}
                         and not re.search(r'[\x00-\x1f\ud800-\udfff<>:"\\|?*]|~\d', part),
                         'unsafe archive path')
            name = '/'.join(parts)
            _require(name.casefold() not in seen, 'duplicate archive path')
            seen.add(name.casefold())
            if member.isdir():
                continue
            path = root.joinpath(*parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as content:
                _save(path, content.read())  # new regular files only, no links or permissions
            files += 1
            if member.mode & 0o100:
                executables.append(name.encode() + b'\0')
    _require(files, 'empty archive')
    return files, executables


def _checkout(home, case, source):
    root = home / 'src'
    root.mkdir()
    _git(home, 'init', '-q', '--template=')
    archive = _archive(home, case, source)
    files, executables = _unpack(root, case, archive)
    _git(home, 'add', '--all', '--force')
    if executables:
        _git(home, 'update-index', '--chmod=+x', '-z', '--stdin', data=b''.join(executables))
    _require(_git(home, 'write-tree').strip().decode() == case.tree, 'snapshot differs from base tree')
    return root, files, archive


def _patch(home, case, ws):
    paths = ws.staged_versions()
    if not paths:
        return b''
    ws.apply()  # Only in the disposable copy. Include new files even when ignored.
    _git(home, 'add', '--force', '--pathspec-from-file=-', '--pathspec-file-nul',
         data=b''.join(name.encode() + b'\0' for name in paths))
    diff = _git(home, 'diff', '--cached', '--binary', '--full-index', '--no-ext-diff',
                '--no-textconv', '--no-renames', case.tree)
    if diff:
        _git(home, 'read-tree', case.tree)
        _git(home, 'apply', '--check', '--cached', '-', data=diff)
    return diff


def _count(value):
    return value if type(value) is int and value >= 0 else None


class _Measured:
    def __init__(self, client, events, *, strict):
        self.client = client
        self.events = events
        self.strict = strict

    def respond(self, body, timeout):
        before = time.perf_counter()
        event = dict(input=None, output=None, effort=None, model=None, completed=False, sent_effort=None)
        self.events.append(event)
        evidence = {}
        try:
            _require(body.get('model', MODEL) == MODEL, 'unexpected request model')
            request = dict(body, model=MODEL)
            # Enforce the same wire profile for injected clients and the native transport.
            for name in ('reasoning_effort', 'reasoningEffort', 'reasoning.effort', 'effort'):
                request.pop(name, None)
            reasoning = request.pop('reasoning', None)
            _require(reasoning is None or isinstance(reasoning, dict), 'invalid reasoning options')
            if reasoning:
                options = {k: v for k, v in reasoning.items() if k != 'effort'}
                if options:
                    request['reasoning'] = options
            if self.strict:
                # The provider can reject a completed, billable response. Its measured
                # usage and observed profile must survive that rejection.
                reply, _ = self.client.exchange(request, deadline=time.monotonic() + timeout,
                                                evidence=evidence)
                _require(evidence.get('completed') is True and evidence.get('model') == MODEL
                         and 'sent_effort' in evidence and evidence['sent_effort'] is None,
                         'Hollow provider profile not confirmed by transport')
                return reply
            reply = self.client.respond(request, timeout=timeout)
            evidence.update(completed=True, usage=reply.get('usage'), model=reply.get('model'),
                            effort=provider.observed_effort(reply))
            return reply
        finally:
            usage = evidence.get('usage') or {}
            effort, model = evidence.get('effort'), evidence.get('model')
            event.update(completed=evidence.get('completed') is True,
                         sent_effort=evidence.get('sent_effort'),
                         elapsed=time.perf_counter() - before,
                         input=_count(usage.get('input_tokens')),
                         output=_count(usage.get('output_tokens')),
                         cached=_count((usage.get('input_tokens_details') or {}).get('cached_tokens')),
                         reasoning=_count((usage.get('output_tokens_details') or {}).get('reasoning_tokens')),
                         model=model if model in (MODEL, None) else 'other', effort=effort)


def _usage(events, result):
    if not events:
        # An injected backend may measure its own calls. Never serialize its raw report.
        return dict(usage_source='solver', **{k: _count(result.get(k)) for k in ('calls', 'input', 'output')})
    totals = dict(usage_source='client', calls=len(events))
    for key in ('input', 'output', 'cached', 'reasoning'):
        values = [e.get(key) for e in events]
        totals[key] = sum(values) if None not in values else None
    return totals


def _predict(home, ws, case, statement, meta, args, solve, client_factory):
    prompt = ('Fix the issue below in this repository. Stage the minimal production code changes. '
              'Leave tests unchanged. Do not run code.\n\n' + statement)
    events, result = [], {}
    m = dict(meta, rivet_version=__version__, prompt_sha256=_sha(prompt.encode()),
             requested_effort=None, target_model=MODEL, events=events, status='error',
             limit=args.limit, seconds=args.seconds, execute=False)
    args.out.mkdir()
    try:
        default = client_factory is None
        if default:
            _require(provider.MODEL == MODEL and provider.EFFORT is None,
                     'unexpected Hollow provider profile')
            client_factory = provider.Client
        client = _Measured(client_factory(), events, strict=default)
        start = time.perf_counter()
        try:
            options = dict(execute=False, client=client, limit=args.limit, seconds=args.seconds)
            if solve is None:
                options['expect_edits'] = True
            answer = (solve or agent.solve)(ws, prompt, **options)
            _require(isinstance(answer, dict), 'invalid solver result')
            result = answer
        finally:
            m['elapsed'] = time.perf_counter() - start
        diff = _patch(home, case, ws)
        if not diff:
            m['status'] = 'empty_patch'
        else:
            name = f'rivet-{MODEL}-default' if default and events else 'rivet'
            prediction = _json(dict(instance_id=case.instance_id, model_name_or_path=name,
                                    model_patch=diff.decode('utf-8')))
            _save(args.out / 'predictions.jsonl', prediction)
            m.update(status='unscored', predictions_sha256=_sha(prediction), patch_sha256=_sha(diff))
    except Invalid as exc:
        m['error'] = str(exc)
    except Exception as exc:
        m['error'] = type(exc).__name__
        if isinstance(exc, provider.Failure) and exc.kind in ('budget', 'config', 'auth', 'protocol',
                                                             'quota', 'rate', 'timeout', 'transport'):
            m['error'] = exc.kind
    finally:
        m.update(_usage(events, result))
        m['usage_complete'] = all(m[k] is not None for k in ('calls', 'input', 'output'))
        m['profile_observed'] = bool(events) and all(
            e['completed'] and e['model'] == MODEL and e['sent_effort'] is None for e in events)
        _save(args.out / 'metrics.json', _json(m))
    return m


def _local(path):
    path = path.resolve()
    _require(path.is_relative_to(ROOT) and not any(
        p.casefold() in ('runs', 'frozen', 'secrets') for p in path.relative_to(ROOT).parts),
        'choose a public path in the project outside trial data')
    return path


def _run(args, solve, client_factory):
    case = CASES[args.instance]
    if args.source:
        args.source = _local(args.source)
    if args.out:
        _require(not os.path.lexists(args.out), 'output already exists')
        args.out = _local(args.out)
        _require(args.out.parent.is_dir() and not (args.source and args.out.is_relative_to(args.source)),
                 'choose a new output directory outside source with an existing parent')
    issue, revision = _issue(case, _local(args.issue) if args.issue else None)
    with tempfile.TemporaryDirectory(prefix='.swe-', dir=ROOT) as tmp:
        home = Path(tmp)
        root, files, archive = _checkout(home, case, args.source)
        meta = dict(dataset=DATASET, split='test', dataset_revision=revision, instance_id=case.instance_id,
                    repo=case.repo, base_commit=case.base_commit, tree=case.tree, files=files,
                    statement_sha256=case.statement_sha256, archive_sha256=_sha(archive))
        if args.mode == 'predict':
            return _predict(home, Workspace(root), case, issue['problem_statement'], meta,
                            args, solve, client_factory)
        if args.out:
            args.out.mkdir()
            _save(args.out / 'issue.json', _json(issue))
            _save(args.out / 'base.tar.gz', archive)
            _save(args.out / 'source.json', _json(meta))
        return dict(meta, status='prepared' if args.out else 'checked')


def main(argv=None, *, solve=None, client_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode in ('prepare', 'predict'):
        cmd = sub.add_parser(mode)
        cmd.add_argument('--instance', choices=sorted(CASES), default=SYM.instance_id)
        cmd.add_argument('--source', type=Path, help='local Git repo or base.tar.gz; default: GitHub')
        cmd.add_argument('--issue', type=Path, help='prepared public issue.json; default: HF viewer')
        cmd.add_argument('--out', type=Path, required=mode == 'predict',
                         help='new directory; prepare without --out verifies in temporary storage')
        if mode == 'predict':
            cmd.add_argument('--seconds', type=int, default=240)
            cmd.add_argument('--limit', type=int, default=10)
    args = parser.parse_args(argv)
    if args.mode == 'predict' and (args.limit <= 0 or args.seconds <= 0):
        parser.error('budgets must be positive')
    try:
        report = _run(args, solve, client_factory)
    except Exception as exc:
        # Do not echo HTTP bodies, solver messages, Git diagnostics or arbitrary paths.
        print(str(exc) if isinstance(exc, Invalid) else type(exc).__name__, file=sys.stderr)
        return 1
    print(_json(report).decode(), end='')
    return int(report['status'] not in ('prepared', 'checked', 'unscored'))


if __name__ == '__main__':
    raise SystemExit(main())
