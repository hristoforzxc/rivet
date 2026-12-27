"""End-to-end routing checks on a real, local Python tree with colliding names."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import agent
from rivet.workspace import Workspace
from test_agent import Script, call, outputs


RATES = 'src/warehouse/rates.py'
JOBS = 'src/warehouse/tasks/jobs.py'
ACCOUNTS = 'src/warehouse/accounts.py'
EDGE = 'src/warehouse/accrual.py'
BOUND = 'src/web/views/statement.py'
TEST = 'specs/unit/test_rate_codes.py'
TEST_ALIAS = 'checks/numbering_test.py'
HEADER = '# Unicode gap \N{EVERGREEN TREE}\r\n' * 2500
RULE = 'compute_rate'
TRACE = r'File "C:\package\src\warehouse\rates.py", line 2511, in compute_rate'


def project(root):
    def write(name, text):
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(text.encode('utf-8'))

    # More lexical matches than the shared 64-file parse allowance and a deep valid caller.
    for i in range(78):
        write(f'old/{i:03}/rates.py', 'def compute_rate(n): return n\n' + '# gap\n'*10)
        write(f'old/views/view{i:03}.py',
              'from goods.tariff import compute_rate as net\namount=net(99)\n')
        write(f'old/ledger/entry{i:03}.py',
              'from ledger.models import Statement\nStatement().post(4)\n')
    for name in ['warehouse', 'warehouse/tasks', 'web', 'web/views', 'other']:
        write(f'src/{name}/__init__.py', '')
    write(RATES, HEADER + ''.join(f'def warehouse_rates_compute_rate_before_tax_{i}(): pass\r\n' for i in range(9)) +
          'def compute_rate(n):\r\n    return n + 314159  # BODY_SENTINEL\r\n')
    write(JOBS, 'from warehouse.rates import compute_rate as calc\r\n' + HEADER +
          'def charge(x):\r\n    return calc(x)\r\n')
    write(EDGE, 'from .rates import compute_rate as rate\ndef subtotal(x): return rate(x)\n')
    write(TEST, 'from warehouse.rates import compute_rate as calc\ndef test_positive():\n    assert calc(5) > 0\n')
    write(TEST_ALIAS, 'import warehouse.rates as numbers\ndef test_charge(): return numbers.compute_rate(6)\n')
    write(ACCOUNTS, 'class Invoice:\n    def post(self, x): return x\n    def finalize(self): return self.post(8)\n')
    write('src/web/views/order.py', 'import warehouse.accounts as models\nresult = models.Invoice().post(5)\n')
    write(BOUND, 'from warehouse.accounts import Invoice as Bill\n'
          'def submit():\n    document = Bill()\n    return document.post(9)\n')
    write('src/web/views/batched.py', 'from warehouse import accounts as models\n'
          'def submit():\n    document = models.Invoice()\n    return document.post(9)\n')
    write('src/other/rates.py', 'def compute_rate(x): return x\n')
    write('src/other/order.py', 'from other.rates import compute_rate\nvalue = compute_rate(8)\n')
    write('src/web/placeholder.py', 'from warehouse.accounts import Invoice\n'
          'def render(order): return order.post(3)\n')
    write('src/web/overwritten.py', 'from warehouse.accounts import Invoice\n'
          'def submit():\n    order = Invoice()\n    order = make_other()\n    return order.post(3)\n')
    write('src/web/param.py', 'from warehouse.accounts import Invoice as Bill\n'
          'def submit(Bill):\n    item = Bill()\n    return item.post(3)\n')
    write('src/web/rebound.py', 'from warehouse.accounts import Invoice\nitem = Invoice()\n'
          'from ledger import item\nitem.post(2)\n')
    write('src/web/missing.py', 'item = warehouse.accounts.Invoice()\nitem.post(5)\n')
    write('src/web/comment.py', 'from warehouse.accounts import Invoice\n# Invoice().post(3)\n')
    write('src/web/ignored.py', 's = """def compute_rate(x): ...\ncompute_rate(18)"""\n')
    write('src/web/incomplete.py', 'from warehouse.accounts import Invoice\nInvoice().post(\n')
    write('vendor/skip.py', 'from warehouse.accounts import Invoice\nInvoice().post(3)\n')
    write('.local/skip.py', 'from warehouse.rates import compute_rate\ncompute_rate(15)\n')
    write('src/warehouse/invoices.py', 'class Charge:\n    def calculate(self): return 1\n')
    write('src/reports/invoices.py', 'class Charge:\n    def calculate(self): return 2\n')
    write('src/warehouse/manager.py', 'from .invoices import Charge as Tx\nTx().calculate()\n')
    write('src/reports/manager.py', 'from .invoices import Charge as Tx\nTx().calculate()\n')
    write('src/web/status.py', 'def show_status(): pass\n')
    write('frontend/widgets/Cart View.tsx', 'const title = "BODY_SENTINEL";\n')


# tuple of query, expected top path and first symbol, expected call/trace line numbers.
SCENARIOS = [
    ('Find callers of warehouse.rates.compute_rate()', RATES, RULE, {JOBS:2503, EDGE:2}),
    ('Update warehouse.rates.compute_rate() and its tests.', RATES, RULE, {TEST:3, TEST_ALIAS:2}),
    ('Fix warehouse.rates.compute_rate() before tax.', RATES, RULE, {}),
    ('Find callers of warehouse.accounts.Invoice.post()', ACCOUNTS, 'Invoice.post',
     {ACCOUNTS:3, 'src/web/views/order.py':2, BOUND:4, 'src/web/views/batched.py':4}),
    ('Find callers of warehouse.invoices.Charge.calculate() and reports.invoices.Charge.calculate()',
     'src/warehouse/invoices.py', 'Charge.calculate', {'src/warehouse/manager.py':2, 'src/reports/manager.py':2}),
    ('Diagnose ' + TRACE, RATES, RULE, {RATES:2511}),
    ('Find callers of warehouse.rates.compute_rate() after ' + TRACE, RATES, RULE,
     {RATES:2511, JOBS:2503, EDGE:2}),
    ('Inspect "frontend/widgets/Cart View.tsx"', 'frontend/widgets/Cart View.tsx', None, {}),
    ('Fix show_status()', 'src/web/status.py', 'show_status', {}),
    ('Find callers of warehouse.invoices.Charge.calculate()', 'src/warehouse/invoices.py', 'Charge.calculate',
     {'src/warehouse/manager.py':2}),
]


def capture(version, root, query):
    ws = Workspace(root)
    client = Script('Done')
    real = version.ast.parse
    lengths = []

    def measured(source, *args, **kwargs):
        lengths.append(len(source))
        return real(source, *args, **kwargs)

    with patch.object(ws, '_entries', wraps=ws._entries) as scans, patch.object(version.ast, 'parse', measured):
        version.solve(ws, query, client=client, execute=False, limit=1)
    assert len(client.requests) == scans.call_count == 1
    payload = client.requests[0]['input'][0]['content']
    snap = json.loads(payload.split('\n', 1)[1])
    rows = snap.get('related', [])
    size = len(version._json(rows))
    assert not ws._seen and not snap.get('contents')
    assert len(rows) <= 5 and size <= 3000 and 'BODY_SENTINEL' not in payload and '314159' not in payload
    assert 'vendor/skip' not in payload and '.local/skip' not in payload
    return rows, dict(files=snap['total_files'], parses=len(lengths), parsed_chars=sum(lengths), related_chars=size,
                      context_chars=len(payload))


def measure(version, root):
    results = []
    for query, path, symbol, lines in SCENARIOS:
        rows, metrics = capture(version, root, query)
        top = rows[0] if rows else {}
        top_name = (top.get('definitions') or [{}])[0].get('name')
        actual = {r['path']:r.get('line') for r in rows if r.get('line')}
        found = sum(actual.get(p) == n for p, n in lines.items())
        noise = [r['path'] for r in rows if r['path'].startswith(('old/', 'src/other/'))
                 or (r['path'].startswith('src/reports/') and 'reports.' not in query)]
        results.append(dict(query=query, path=top.get('path') == path, symbol=symbol is None or top_name == symbol,
                            lines=found, requested=len(lines), noise=noise, rows=rows, **metrics))
    return results


class NavigationProjects(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_actual_first_requests_find_declarations_and_references(self):
        project(self.root)
        rows = measure(agent, self.root)
        for result in rows:
            with self.subTest(task=result['query']):
                self.assertGreater(result['files'], 240)
                self.assertTrue(result['path'] and result['symbol'], result['rows'])
                self.assertEqual(result['lines'], result['requested'], result['rows'])
                self.assertEqual(result['noise'], [])
                self.assertLessEqual(result['parses'], 64)
                self.assertLessEqual(result['parsed_chars'], 3_000_000)
        tests_only = {r['path'] for r in rows[1]['rows']}
        self.assertEqual(tests_only, {RATES, TEST, TEST_ALIAS})
        self.assertEqual([r['path'] for r in rows[2]['rows']], [RATES])
        instance_paths = {r['path'] for r in rows[3]['rows']}
        self.assertEqual(instance_paths, set(SCENARIOS[3][3]))
        self.assertEqual([r['path'] for r in rows[5]['rows']], [RATES])

    def test_first_request_offsets_open_the_lines_in_real_read_calls(self):
        project(self.root)

        def follow(body):
            snapshot = json.loads(body['input'][0]['content'].split('\n', 1)[1])
            by_path = {r['path']: r for r in snapshot['related']}
            return [call(1, 'read', path=RATES, offset=by_path[RATES]['definitions'][0]['read_offset']),
                    call(2, 'read', path=RATES, offset=by_path[RATES]['read_offset']),
                    call(3, 'read', path=JOBS, offset=by_path[JOBS]['read_offset'])]

        client = Script(follow, 'Done')
        agent.solve(Workspace(self.root), SCENARIOS[6][0], client=client, execute=False, limit=2)
        replies = outputs(client.requests[1])
        self.assertIn('def compute_rate(n):', replies['call_1']['text'])
        self.assertIn('return n + 314159', replies['call_2']['text'])
        self.assertIn('return calc(x)', replies['call_3']['text'])

    def test_heavy_explicit_paths_share_parse_budget_and_still_retain_callers(self):
        # A separate tree puts more than three million characters in explicit candidates alone.
        base = self.root / 'services' / 'shipping'
        base.mkdir(parents=True)
        paths = [f'services/shipping/band_{n}.py' for n in range(18)]
        for name in paths:
            (self.root / name).write_bytes(b'#' + b'x' * 183_000 + b'\ndef band_weight(): pass\n')
        (base / 'zones.py').write_bytes(b'def fee_for_zone(n): return n\n')
        (base / 'calculate.py').write_bytes(b'from .zones import fee_for_zone as fee\nvalue = fee(2)\n')
        prompt = 'Find callers of shipping.zones.fee_for_zone() and inspect ' + ', '.join(paths)
        hits, metrics = capture(agent, self.root, prompt)
        self.assertEqual(hits[0]['path'], 'services/shipping/zones.py')
        self.assertEqual(hits[0]['definitions'][0]['name'], 'fee_for_zone')
        self.assertLessEqual(metrics['parsed_chars'], 3_000_000)
        self.assertLessEqual(metrics['parses'], 64)
        _, hints = agent._navigation(Workspace(self.root), prompt, None)
        self.assertIn({'path': 'services/shipping/calculate.py', 'line': 2, 'read_offset': 0}, hints)

    def test_replacing_self_does_not_invent_a_call_on_the_declaring_class(self):
        source = ('class Renderer:\n    def show(self): pass\n'
                  '    def fallback(self):\n        self = another()\n        self.show()\n'
                  '    def render(self): return self.show()\n')
        (self.root / 'view.py').write_text(source, encoding='utf-8')
        _, hints = agent._navigation(Workspace(self.root), 'Find callers of view.Renderer.show()', None)
        self.assertEqual(hints[0]['line'], 6)
