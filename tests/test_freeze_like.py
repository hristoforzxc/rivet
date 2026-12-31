import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from bench import study
from tools import compare, paired


PEERS = dict(opencode=dict(version='1', sha256='a' * 64),
             freehand=dict(version='2', sha256='b' * 64, source_sha256='c' * 64))


def baseline(root, kind='calibration', *, extra_code='', **changes):
    # Exercise the real freeze and scheduling logic with synthetic tasks and no native clients.
    cases = {name: dict(suite=name.split('-')[0], prompt='offline', files={}, tests='pass')
             for name in study._CALIBRATION}
    if kind == 'full':
        cases = {f'{s}-{n}': dict(suite=s) for s, (size, _) in paired.FULL.items() for n in range(size)}
    files = {
        'bench/study.py': Path(study.__file__).read_bytes() + f'\ndef cases(): return {cases!r}\n{extra_code}'.encode(),
        'bench/driver.py': (study._ROOT / 'bench/driver.py').read_bytes(),
        'bench/metrics.py': Path(study.metrics.__file__).read_bytes(),
        'bench/gateway.py': b'class Gateway: pass\n',
        'bench/native.py': ('import sys\nassert sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode\n'
                            f'def identity(): return {PEERS!r}\n').encode(),
        'rivet/__init__.py': b'raise AssertionError("old agent imported")\n',
    }
    frozen = root / 'frozen'
    for name in study._SOURCES:
        path = frozen / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(files.get(name, b'[]' if name.endswith('.json') else b''))
    with patch.object(study, '_ROOT', frozen):
        fields = study._plan(kind, 2, cases)
    fields.update(rivet='old', created='earlier', peers=PEERS)
    fields.update(changes)
    plan = study._seal(fields)
    study._write(root / 'plan.json', plan)
    for directory in ('attempts', 'scores'):
        (root / directory).mkdir()
    key = plan['slots'][0]['key']
    name = study._filename(key, 1)
    row = study._seal(dict(plan=plan['id'], key=key, attempt=1, elapsed=1.5,
                           api=dict(input=0, output=0, calls=0, events=[], reason='', failure=None),
                           client=dict(code=1, final=False, timeout=False, detail=''),
                           files={'solution.py': 'raise AssertionError'}))
    score = study._seal(dict(submission=row['id'], status='client', reason='missing_evidence'))
    study._write(root / 'attempts' / name, row)
    study._write(root / 'scores' / name, score)
    summary = study._publish(root, plan, [dict(row, status='client')])
    study._write(root / 'audit.json', study._seal(dict(plan=plan['id'], summary=paired._digest(summary),
                                                     attempts=1, valid=1)))
    if kind == 'full':
        records = {name: dict(attempt=row['id'], score=score['id'])}
        study._write(root / 'checkpoint.json', study._seal(dict(plan=plan['id'], records=records)))
    return plan


class FreezeLikeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.before, self.new = self.base / 'before', self.base / 'новый план'

    def test_cli_freezes_only_pinned_bench_and_current_rivet_from_audited_cut(self):
        old = baseline(self.before, 'full')
        shadow = self.before / 'frozen/bench/study/__init__.py'
        shadow.parent.mkdir()
        shadow.write_bytes(b'raise AssertionError("unlisted source imported")')
        original = {p: p.read_bytes() for p in self.before.rglob('*') if p.is_file()}
        cli = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', 'tools.freeze_like', self.before, self.new],
                             capture_output=True, encoding='utf-8')
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertEqual(original, {p: p.read_bytes() for p in self.before.rglob('*') if p.is_file()})
        new = paired._read(self.new / 'plan.json')
        self.assertIn(new['id'], cli.stdout)
        self.assertNotEqual(new['id'], old['id'])
        self.assertNotEqual(new['created'], old['created'])
        self.assertEqual(new['rivet'], study.__version__)
        self.assertEqual(compare._inputs(old), compare._inputs(new))
        paired._check_frozen(self.new, new['source'])
        frozen = self.new / 'frozen'
        self.assertEqual({p.relative_to(frozen).as_posix() for p in frozen.rglob('*') if p.is_file()}, old['source'].keys())
        for name in old['source']:
            source = self.before / 'frozen' if name.startswith('bench/') else study._ROOT
            self.assertEqual((frozen / name).read_bytes(), (source / name).read_bytes())
        self.assertEqual({p.name for p in self.new.iterdir()},
                         {'attempts', 'scores', 'plan.json', 'summary.json', 'report.md', 'frozen'})
        for directory in ('attempts', 'scores'):
            self.assertEqual(list((self.new / directory).iterdir()), [])
        summary = paired._read(self.new / 'summary.json', sealed=False)
        self.assertEqual((summary['id'], summary['valid'], summary['totals']['attempts']), (new['id'], 0, 0))

    def test_frozen_client_includes_lazy_package_imports(self):
        package = {name for name in study._SOURCES if name.startswith('rivet/')}
        for name in sorted(package):
            tree = ast.parse((study._ROOT / name).read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 1:
                    modules = [node.module] if node.module else [item.name for item in node.names]
                    for module in modules:
                        self.assertIn('rivet/' + module.replace('.', '/') + '.py', package,
                                      f'{name} line {node.lineno} imports an unpackaged module')

    def test_frozen_driver_executes_offline(self):
        from tools import freeze_like
        baseline(self.before)
        freeze_like.freeze_like(self.before, self.new)
        frozen = self.new / 'frozen'
        self.assertEqual({p.name for p in (frozen / 'rivet').iterdir()},
                         {'__init__.py', 'agent.py', 'provider.py', 'workspace.py', 'preview.py', 'evidence.py', 'grids.py',
                           'streams.py', 'drafts.py', 'deliverables.py', 'constraints.py', 'recall.py', 'table_preview.py',
                           'navigation.py',
                           'reference.py', 'history.py', 'scaling.py', 'record_linkage.py',
                           'rewrites.py', 'rewrite_task.py', 'answer_groups.py',
                           'grid_search.py', 'grid_rules.py', 'grid_relations.py', 'grid_layouts.py',
                           'grid_patterns.py', 'grid_paint.py', 'grid_panels.py', 'grid_counts.py',
                           'grid_motion.py', 'grid_routes.py', 'grid_extract.py', 'grid_motifs.py',
                           'grid_tallies.py', 'grid_objects.py',
                           'grid_regions.py',
                           'grid_dynamics.py', 'grid_assembly.py', 'grid_completion.py', 'grid_stamps.py',
                           'grid_composition.py', 'grid_sampling.py',
                           'grid_spatial.py',
                           'grid_rearrange.py', 'grid_extensions.py', 'grid_clues.py',
                           'grid_extension_lines.py', 'grid_extension_paths.py',
                           'grid_extension_tiles.py', 'grid_legends.py',
                           'grid_extension_copies.py', 'grid_extension_routes.py',
                           'grid_extension_masks.py', 'grid_ranking.py',
                           'grid_mixed.py', 'grid_mixed_frames.py',
                           'grid_mixed_motion.py', 'grid_mixed_patterns.py',
                           'grid_mixed_dynamics.py',
                           'grid_rearrange_frames.py', 'grid_rearrange_motion.py'})
        work = self.base / 'work'
        work.mkdir()
        env = {k: os.environ[k] for k in ('SYSTEMROOT', 'WINDIR') if k in os.environ}
        env.update(dict.fromkeys(('HOME', 'USERPROFILE', 'TEMP', 'TMP', 'TMPDIR'), str(self.base)))
        # Start clean: the test runner already has the full Rivet package in sys.modules.
        script = r'''
import json, sys, time
from pathlib import Path

def offline(event, args):
    if event.startswith('socket.'):
        raise AssertionError(event)

sys.addaudithook(offline)
sys.path.insert(0, sys.argv[1])
from bench import driver
from rivet import preview

# Lazy imports in suite mode must work even in a standalone client tree.
Path('test_ready.py').write_text('import unittest\nclass Ready(unittest.TestCase):\n def test_ok(self): pass\n')
try:
    result = preview.run_tests(driver.Workspace(Path.cwd()))
    assert result['ok'] and result['summary']['run'] == 1, result
finally:
    Path('test_ready.py').unlink()

class Script:
    def __init__(self, *, base):
        self.first = True

    def respond(self, body, timeout):
        if self.first:
            self.first = False
            args = dict(edits=[dict(path='solution.py', old=None, new='answer = 42\n')],
                        check='from solution import answer\nassert answer == 42\nprint(answer)')
            return dict(output=[dict(type='function_call', name='edit', call_id='e', arguments=json.dumps(args))])
        result = json.loads(body['input'][-1]['output'])
        assert result['check']['ok'] and result['check']['output'].strip() == '42', result
        assert not Path('solution.py').exists(), 'applied before the final answer'
        return dict(output=[dict(type='message', content=[dict(type='output_text', text='Done')])])

driver.Client = Script
driver.main('', time.perf_counter() + 30, 2)
'''
        child = subprocess.run([sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-c', script, frozen],
                               cwd=work, env=env, input='Create solution.py with answer = 42.',
                               capture_output=True, encoding='utf-8', timeout=40)
        self.assertEqual(child.returncode, 0, child.stderr)
        reply = json.loads(child.stdout)
        self.assertEqual(reply['code'], 0, reply)
        self.assertIs(reply['final'], True, reply)
        self.assertIs(reply['verified'], True, reply)
        self.assertEqual(reply['verification'], 'passed', reply)
        self.assertEqual((work / 'solution.py').read_bytes(), b'answer = 42\n')

    def test_calibration_and_exclusive_output_outside_source(self):
        from tools import freeze_like
        old = baseline(self.before)
        freeze_like.freeze_like(self.before, self.new)
        new = paired._read(self.new / 'plan.json')
        self.assertEqual(compare._inputs(new), compare._inputs(old))
        for path in (self.new, self.before / 'new', self.before / 'scores/../new'):
            with self.assertRaises((OSError, ValueError)):
                freeze_like.freeze_like(self.before, path)
        self.assertFalse((self.before / 'new').exists())
        self.assertEqual(paired._read(self.new / 'plan.json'), new)

    def test_audit_manifest_and_checksum_required_before_execution(self):
        from tools import freeze_like
        baseline(self.before)
        with patch.object(subprocess, 'run', side_effect=AssertionError('unexpected subprocess')):
            for name in ('audit.json', 'frozen/bench/native.py', 'frozen/rivet/agent.py'):
                path = self.before / name
                data = path.read_bytes()
                path.write_bytes(b'changed')
                with self.subTest(name=name), self.assertRaises(ValueError):
                    freeze_like.freeze_like(self.before, self.new)
                path.write_bytes(data)
            for i, changes in enumerate((dict(schema=1), dict(source={'bench/extra.py': '0' * 64}))):
                src = self.base / str(i)
                baseline(src, **changes)
                with self.assertRaises(ValueError):
                    freeze_like.freeze_like(src, self.new)
        self.assertFalse(self.new.exists())

    def test_import_shadow_added_during_copy_stops_before_execution(self):
        from tools import freeze_like
        baseline(self.before)
        copy = shutil.copyfile

        def shadow(src, dst):
            copy(src, dst)
            if dst.name == 'study.py':
                dst.with_suffix('').mkdir()
                (dst.with_suffix('') / '__init__.py').write_bytes(b'raise AssertionError')

        with patch.object(shutil, 'copyfile', shadow), patch.object(subprocess, 'run', side_effect=AssertionError):
            with self.assertRaises(ValueError):
                freeze_like.freeze_like(self.before, self.new)
        self.assertEqual(list(self.base.iterdir()), [self.before])

    def test_mismatched_peer_inputs_or_frozen_output_leave_no_publication(self):
        from tools import freeze_like
        peers = dict(PEERS, freehand=dict(PEERS['freehand'], source_sha256='f' * 64))
        corrupt = '''
original = freeze
def freeze(root, kind, jobs):
    plan = original(root, kind, jobs)
    (Path(root) / 'frozen/rivet/agent.py').write_bytes(b'changed')
    return plan
'''
        for i, change in enumerate((dict(peers=peers), dict(store=0), dict(extra_code=corrupt))):
            src = self.base / str(i)
            baseline(src, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                freeze_like.freeze_like(src, self.new)
            self.assertEqual(set(self.base.iterdir()), {self.base / str(n) for n in range(i + 1)})
