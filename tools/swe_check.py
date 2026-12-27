"""Offline structural check of the public sympy__sympy-15976 example.

From Rivet on Windows (Python 3.12 and Git):
  py -3.12 -B -X utf8 -m venv --without-pip .venv-swe
  uv pip install --python .venv-swe/Scripts/python.exe mpmath==1.3.0 setuptools==75.8.2
  py -3.12 -B -X utf8 -m tools.swe_check [--prediction DIR/predictions.jsonl]

Only the adapter-verified public base runs. A prediction gets a conservative
diff/AST review, never execution. Exit 1 for a reproduced defect or a failed
structural check, 2 for invalid/unsupported input or a blocked run. Exit 0 on
a prediction means a static match only. No browser, Docker or official score.
"""

import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

from tools import swe_verified as adapter
from tools.swe_verified import Invalid, _require


INPUT = adapter.ROOT / 'swe-input-01'
FILE = 'sympy/printing/mathml.py'
CASE = adapter.SYM
LIMIT = 64 << 10
SCRIPTS = ('msub', 'msup', 'msubsup')


# A separate interpreter keeps old SymPy's global state and XML hooks local.
# Its two paths are fixed by the checker. No submission is passed to this process.
PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import _distutils_hack
_distutils_hack.add_shim()  # SymPy 1.3-era distutils imports on Python 3.12
sys.path.insert(0, sys.argv[2])
import sympy
from sympy.printing.tests import test_mathml

x2, x, z = sympy.symbols('x2 x z')
cases = {s: sympy.Symbol(s) for s in ('x2', 'x', 'x_2', 'x^3', 'x^3_2', 'alpha12')}
cases.update({'x2*z+x2**3': x2*z+x2**3, 'x*z+x**3': x*z+x**3})
observed = {k: sympy.mathml(v, printer='presentation') for k, v in cases.items()}
observed['content_x2'] = sympy.mathml(x2, printer='content')
for s in ('A', 'A2'):
    observed['bold_' + s] = sympy.mathml(sympy.MatrixSymbol(s, 1, 2),
        printer='presentation', mat_symbol_style='bold')

# All 39 tests at this pin are ordinary zero-argument functions without fixtures.
tests = {k: v for k, v in vars(test_mathml).items() if k.startswith('test_')}
failed = {}
for name, test in tests.items():
    try:
        test()
    except Exception as exc:
        failed[name] = type(exc).__name__
print(json.dumps(dict(observed=observed, mathml_tests=dict(
    total=len(tests), passed=len(tests)-len(failed), failed=failed))))
"""


def _xml(text):
    # This HTML named entity is absent from XML's five predefined entities.
    return ET.fromstring(text.replace('&InvisibleTimes;', '&#x2062;'))


def _token(node, tag, text):
    return node.tag == tag and not len(node) and node.text == text


def _script(node, tag, name, *indices):
    while node.tag in ('mfenced', 'mrow') and len(node) == 1:
        node = node[0]
    return (node.tag == tag and len(node) == 1 + len(indices) and _token(node[0], 'mi', name)
            and all(_token(child, 'mi', value) or _token(child, 'mn', value)
                    for child, value in zip(node[1:], indices)))


def example(text, *, plain=False):
    """Require the right base in the cube AND the product, without an mi around msub."""
    def operand(node):
        return _token(node, 'mi', 'x') if plain else _script(node, 'msub', 'x', '2')

    row = _xml(text)
    if row.tag != 'mrow' or len(row) != 3 or not _token(row[1], 'mo', '+'):
        return False
    power, _, product = row
    return (power.tag == 'msup' and len(power) == 2 and operand(power[0])
            and _token(power[1], 'mn', '3') and product.tag == 'mrow' and len(product) == 3
            and operand(product[0]) and _token(product[1], 'mo', '\u2062')
            and _token(product[2], 'mi', 'z'))


def _base(root):
    lib = adapter.ROOT / '.venv-swe' / ('Lib' if os.name == 'nt' else 'lib/python3.12') / 'site-packages'
    _require(all((lib / dep).is_dir() for dep in ('mpmath-1.3.0.dist-info', 'setuptools-75.8.2.dist-info')),
             'prepare .venv-swe with mpmath==1.3.0 and setuptools==75.8.2')
    home = str(root.parent)
    env = {k: os.environ[k] for k in ('SystemRoot',) if k in os.environ}
    env.update(HOME=home, USERPROFILE=home, TEMP=home, TMP=home)
    result = subprocess.run([sys.executable, '-I', '-S', '-B', '-X', 'utf8', '-W', 'ignore::SyntaxWarning',
                             '-c', PROBE, str(lib), str(root)], cwd=home, env=env,
                            stdin=subprocess.DEVNULL, capture_output=True, timeout=90)
    _require(result.returncode == 0, 'pinned SymPy probe failed')
    base = json.loads(result.stdout)
    _require(base['mathml_tests']['total'] == 39, 'unexpected public test inventory')
    out = base['observed']
    base['regression'] = {'x2': _script(_xml(out['x2']), 'msub', 'x', '2'),
                          'x2*z+x2**3': example(out['x2*z+x2**3'])}
    base['controls'] = {
        'x': out['x'] == '<mi>x</mi>',
        'x*z+x**3': example(out['x*z+x**3'], plain=True),
        'bold_A': out['bold_A'] == '<mi mathvariant="bold">A</mi>',
        'content_x2': out['content_x2'] == '<ci><mml:msub><mml:mi>x</mml:mi>'
                                           '<mml:mi>2</mml:mi></mml:msub></ci>',
    }
    base['related_scripts'] = {
        'x_2': _script(_xml(out['x_2']), 'msub', 'x', '2'),
        'alpha12': _script(_xml(out['alpha12']), 'msub', 'α', '12'),
        'x^3': _script(_xml(out['x^3']), 'msup', 'x', '3'),
        'x^3_2': _script(_xml(out['x^3_2']), 'msubsup', 'x', '2', '3'),
        'bold_A2': _script(_xml(out['bold_A2']), 'msub', 'A', '2'),
    }
    return base


def parse_prediction(raw):
    def unique(pairs):
        _require(len(dict(pairs)) == len(pairs), 'duplicate prediction key')
        return dict(pairs)

    _require(0 < len(raw) <= LIMIT and len(raw.splitlines()) == 1, 'expected one bounded JSONL row')
    try:
        row = json.loads(raw.decode(), object_pairs_hook=unique)
        _require(isinstance(row, dict) and set(row) == {'instance_id', 'model_name_or_path', 'model_patch'}
                 and all(isinstance(v, str) and v.strip() for v in row.values())
                 and row['instance_id'] == CASE.instance_id, 'wrong case or prediction schema')
        return row['model_patch'].encode()
    except (ValueError, RecursionError):
        raise Invalid('invalid prediction JSON') from None


def _matches(node, source):
    return ast.dump(node) == ast.dump(ast.parse(source).body[0])


def _prefix_layout(stmts, original):
    """Recognize only known outer elements and bold attributes around the fixed helpers."""
    # The split may move ahead of the local helper definitions. It must precede
    # translations and every choice that depends on the presence of scripts.
    fixed = [ast.dump(s) for s in original[2:4] + original[5:10]]
    split = False
    pos = 0
    plain = scripted = None
    plain_bold = script_bold = name_bold = False
    row = "x = self.dom.createElement('mrow')"
    for stmt in stmts:
        if not split and pos <= 2 and ast.dump(stmt) == ast.dump(original[4]):
            split = True
        elif (pos < 2 or split) and pos < len(fixed) and ast.dump(stmt) == fixed[pos]:
            pos += 1
        elif ast.dump(stmt) == ast.dump(original[0]) or _matches(stmt, row):
            plain = scripted = 'mrow' if _matches(stmt, row) else 'mi'
            plain_bold = script_bold = False
        elif plain and ast.dump(stmt) == ast.dump(original[1]):
            plain_bold = script_bold = True
        elif pos >= 6 and _matches(stmt, "if style == 'bold': mname.setAttribute('mathvariant', 'bold')"):
            name_bold = True
        elif split and any(_matches(stmt, f"x = self.dom.createElement('mrow' if {cond} else 'mi')")
                           for cond in ('subs or supers', 'supers or subs')):
            plain, scripted = 'mi', 'mrow'
            plain_bold = script_bold = False
        elif split and isinstance(stmt, ast.If) and not stmt.orelse and any(
                ast.dump(stmt.test) == ast.dump(ast.parse(cond, mode='eval').body)
                for cond in ('subs or supers', 'supers or subs')):
            _require(_matches(stmt.body[0], row) and (len(stmt.body) == 1 or (
                len(stmt.body) == 2 and ast.dump(stmt.body[1]) == ast.dump(original[1]))),
                'unsupported conditional wrapper')
            scripted, script_bold = 'mrow', len(stmt.body) == 2
        else:
            raise Invalid('unsupported change to symbol setup')
    _require(pos == len(fixed), 'changed symbol helpers')
    return plain, scripted, plain_bold, script_bold, name_bold


def _empty_test(node, name):
    return isinstance(node, ast.If) and any(
        ast.dump(node.test) == ast.dump(ast.parse(test, mode='eval').body)
        for test in (f'len({name}) == 0', f'not {name}'))


def _branches(stmts, names=('supers', 'subs')):
    """Consume the entire two-level dispatch and retain every statement in each leaf."""
    if not names:
        return (stmts,)
    _require(stmts and _empty_test(stmts[0], names[0]), 'unsupported script condition')
    branch = stmts[0]
    left = _branches(branch.body, names[1:])
    if branch.orelse:
        _require(len(stmts) == 1, 'extra statements after script dispatch')
        right = branch.orelse
    else:
        # A trailing block is equivalent to else only when every preceding path exits.
        _require(len(stmts) > 1 and all(isinstance(leaf[-1], ast.Return) for leaf in left),
                 'unsupported script fallthrough')
        right = stmts[1:]
    return left + _branches(right, names[1:])


def review_source(before, after):
    """Classify a finite set of AST shapes. Never import, evaluate or run the patch."""
    def extract(text):
        tree = ast.parse(text)
        printer = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                       and n.name == 'MathMLPresentationPrinter')
        method = next(n for n in printer.body if isinstance(n, ast.FunctionDef) and n.name == '_print_Symbol')
        body, method.body = method.body, []
        return method, body, ast.dump(tree)

    try:
        method, old, rest = extract(before)
        _, new, other = extract(after)
    except (SyntaxError, ValueError, StopIteration, RecursionError):
        raise Invalid('invalid printer source') from None
    lines = before.splitlines(keepends=True)
    _require(rest == other and after.startswith(''.join(lines[:method.lineno]))
             and after.endswith(''.join(lines[method.end_lineno:]))
             and list(map(ast.dump, old)) != list(map(ast.dump, new)), 'outside presentation symbol scope')
    final_x = _matches(new[-1], 'return x')
    if final_x:
        new.pop()
    _require(new, 'missing symbol branches')
    dispatch = next((i for i, stmt in enumerate(new) if _empty_test(stmt, 'supers')), len(new))
    plain, wrapper, bold, script_bold, name_bold = _prefix_layout(new[:dispatch], old)
    wrappers = {}
    for tag, expected, branch in zip(('plain', *SCRIPTS), _branches(old[-2:-1]), _branches(new[dispatch:]),
                                     strict=True):
        _require(list(map(ast.dump, branch[:-1])) == list(map(ast.dump, expected[:-1])),
                 'changed script construction')
        value = 'mname' if tag == 'plain' else tag
        last = branch[-1]
        if _matches(last, 'return ' + value) or (final_x and _matches(last, 'x = ' + value)):
            if tag == 'plain':
                plain, bold = 'mi', name_bold
            else:
                wrappers[tag] = 'direct'
        else:
            _require(final_x and ast.dump(last) == ast.dump(expected[-1]), 'unknown branch result')
            if tag != 'plain':
                _require(wrapper, 'uninitialized script wrapper')
                wrappers[tag] = wrapper
    _require(plain, 'uninitialized plain symbol')
    # The pinned test explicitly requires the old mi wrapper for x_2 and x^2.
    conflict = plain != 'mi' or any(v != 'mi' for v in wrappers.values())
    return dict(wrappers=wrappers, x2_outside_mi=wrappers['msub'] != 'mi',
                all_scripts_outside_mi=all(v != 'mi' for v in wrappers.values()),
                plain_mi_preserved=plain == 'mi', bold_plain_preserved=bold,
                # A scripted mrow cannot confer mathvariant on the base mi (mname).
                bold_subscript_preserved=name_bold or (wrappers['msub'] == 'mi' and script_bold),
                legacy_conflicts=['test_presentation_symbol'] if conflict else [])


def validate_format(patch):
    """Require the exact one-file full-index format emitted by the Rivet adapter."""
    lines = patch.splitlines()
    _require(5 <= len(lines) and len(patch) <= LIMIT
             and lines[0] == f'diff --git a/{FILE} b/{FILE}'.encode()
             and re.fullmatch(rb'index [0-9a-f]{40}\.\.[0-9a-f]{40} 100644', lines[1])
             and lines[2:4] == [f'--- a/{FILE}'.encode(), f'+++ b/{FILE}'.encode()]
             and lines[4].startswith(b'@@ ') and all(line.startswith((b'@@ ', b' ', b'+', b'-'))
                                                    for line in lines[4:]), 'unsupported patch format or path')


def review_patch(home, patch):
    # Index only, after the base probe has exited. Verify a byte-for-byte Git round trip.
    validate_format(patch)
    before = (home / 'src' / FILE).read_bytes()
    adapter._git(home, 'apply', '--cached', '-', data=patch)
    try:
        diff = adapter._git(home, 'diff', '--cached', '--binary', '--full-index', '--no-ext-diff',
                            '--no-textconv', '--no-renames', CASE.tree)
        _require(diff == patch, 'noncanonical or mismatched patch')
        after = adapter._git(home, 'cat-file', 'blob', ':' + FILE).decode()
    finally:
        adapter._git(home, 'read-tree', CASE.tree)
    _require((home / 'src' / FILE).read_bytes() == before, 'base worktree changed')
    return review_source(before.decode(), after)


def run(prediction):
    patch = parse_prediction(prediction) if prediction is not None else None
    if patch is not None:
        validate_format(patch)
    adapter._issue(CASE, INPUT / 'issue.json')
    source = json.loads((INPUT / 'source.json').read_bytes())
    with tempfile.TemporaryDirectory(prefix='.swe-check-', dir=adapter.ROOT) as tmp:
        home = Path(tmp)
        root, files, archive = adapter._checkout(home, CASE, INPUT / 'base.tar.gz')
        pins = dict(instance_id=CASE.instance_id, base_commit=CASE.base_commit, tree=CASE.tree,
                    files=files, statement_sha256=CASE.statement_sha256, archive_sha256=adapter._sha(archive))
        _require(all(source.get(k) == v for k, v in pins.items()), 'source metadata mismatch')
        base = _base(root)
        report = dict(**pins, base=base, official_score=None, runtime='public_base_only',
                      limitation='MathML structure only; no Safari, Docker or official harness')
        valid = not base['mathml_tests']['failed'] and all(base['controls'].values())
        if patch is None:
            passed = valid and all(base['regression'].values())
            report['status'] = 'base_pass' if passed else 'base_fail'
        else:
            report['prediction'] = dict(executed=False, patch_sha256=adapter._sha(patch))
            try:
                review = review_patch(home, patch)
            except Invalid as exc:
                report.update(status='unassessed', reason=str(exc))
                return report, 2
            report['prediction'].update(review)
            passed = valid and not any(base['regression'].values()) and all(review[k] for k in (
                'x2_outside_mi', 'all_scripts_outside_mi', 'plain_mi_preserved',
                'bold_plain_preserved', 'bold_subscript_preserved'))
            report['status'] = 'static_match' if passed else 'static_mismatch'
        return report, int(not passed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--prediction', help='local DIR/predictions.jsonl outside trial data, or - for stdin')
    args = parser.parse_args(argv)
    try:
        data = None
        if args.prediction == '-':
            data = sys.stdin.buffer.read(LIMIT + 1)
        elif args.prediction is not None:
            path = adapter._local(Path(args.prediction))
            _require(path.name == 'predictions.jsonl' and 'settings' not in map(str.lower, path.parts),
                     'expected a public predictions.jsonl')
            with path.open('rb') as stream:
                data = stream.read(LIMIT + 1)
        report, code = run(data)
    except Exception as exc:
        reason = str(exc) if isinstance(exc, Invalid) else type(exc).__name__
        report, code = dict(status='unassessed', reason=reason, official_score=None), 2
    print(json.dumps(report, sort_keys=True))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
