"""Replay the earlier string-rule search from a pinned Git object in an empty directory."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .scorecard import require

ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'a3b90df873ef3c9a406975b9f9ed076fad46311b'
STUDY = ROOT / 'benchmarks/015'


def sources():
    plan = json.loads((STUDY / 'rewrite-plan.json').read_bytes())
    data = subprocess.run(['git', 'show', COMMIT + ':rivet/rewrites.py'], cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=30)
    require(data.returncode == 0, 'Fetch the repository history containing ' + COMMIT)
    generator = (ROOT / 'tools/rewrite_synthetic.py').read_bytes()
    for name, raw in [('baseline', data.stdout), ('tools/rewrite_synthetic.py', generator),
                      ('rivet/rewrites.py', (ROOT / 'rivet/rewrites.py').read_bytes())]:
        require(sha256(raw).hexdigest() == plan['pinned'][name], 'Source changed: ' + name)
    return plan, data.stdout, generator


def main():
    plan, baseline, generator = sources()
    reference = (STUDY / 'rewrite-baseline.json').read_bytes()
    args = ['--count', str(plan['count']), '--seed', plan['seed'], '--check', 'expected.json']
    env = {k: v for k, v in os.environ.items() if k.upper() in {'SYSTEMROOT', 'WINDIR', 'PATH'}}
    with tempfile.TemporaryDirectory(prefix='rivet-baseline-') as tmp:
        root = Path(tmp)
        (root / 'rivet').mkdir()
        (root / 'rivet/__init__.py').write_bytes(b'')
        (root / 'rivet/rewrites.py').write_bytes(baseline)
        (root / 'replay.py').write_bytes(generator)
        (root / 'expected.json').write_bytes(reference)
        raw = subprocess.check_output([sys.executable, '-B', '-E', '-S', '-X', 'utf8', 'replay.py', *args],
                                      env=env, cwd=root, timeout=1200)
    report = json.loads(raw)
    require(report == json.loads(reference), 'Baseline replay failed')
    print(json.dumps({k: v for k, v in report.items() if k != 'cases'}, sort_keys=True))


if __name__ == '__main__':
    main()
