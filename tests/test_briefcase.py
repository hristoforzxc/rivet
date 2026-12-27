"""Offline w1_t2 checks. The small, round-number scenario is a synthetic fixture."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile


def plan():
    history = {str(y): [100, 5, 'estimate', 'MARKET', 'FY24 proxy, page 1']
               for y in (2023, 2024, 2025)}
    drivers = {
        'national_k': (1000, 'PEERS'), 'national_colony': (.4, 'MARKET'),
        'aurora_k': (100, 'AURORA'), 'aurora_colony': (.5, 'AURORA'),
        'aurora_barn': (.3, 'AURORA'), 'aurora_share': (.1, 'PEERS'),
        'sales_m': (50, 'AURORA'), 'ebitda_m': (10, 'AURORA'),
        'feed_share': (.6, 'COSTS'), 'retail24_m': (500, 'MARKET'),
        'population24_m': (5, 'MARKET'), 'per_capita24': (240, 'MARKET'),
    }
    cases = {}
    for name, convert, exit_ in [('Base', .5, .25), ('Exit', .2, .8), ('Convert', 1, 0)]:
        cases[name] = dict(convert=convert, exit=exit_, to_barn=.6, capex=50, growth=0,
                           real_price=0, elasticity=-1, supply_growth=0, feed_shock=0,
                           pass_through=.5, supply_shock=0, sources=['SCAN', 'COSTS'],
                           basis='Commercial stress case; see Elasticity and section 3.')
    return dict(history=history, cases=cases,
                drivers={k: [v, src, 'p1: synthetic fixture'] for k, (v, src) in drivers.items()})


def packet():
    sources = {key: {'path': key + '.pdf', 'sha256': 'a' * 64, 'extract': {'p1': 'example'}}
               for key in ('PEERS', 'COSTS', 'MARKET', 'SCAN', 'AURORA', 'HOUSE')}
    sources['HOUSE']['tables'] = {
        'FX_Rates_Historical': [[5, 'Currency', 'FY2022', 'FY2023', 'FY2024', 'FY2025'],
                                [6, 'NZD', .9, .5, .6, .7]],
        'FX_Rates_Forecast': [[5, 'Currency', 'FY2026', 'FY2027', 'FY2028', 'FY2029', 'FY2030', 'FY2031'],
                              [6, 'NZD', .6, .65, .7, .75, .8, .85]],
        'Inflation_Forecast': [[11, 'New Zealand', 0]],
    }
    return dict(task='Public task fixture', sources=sources,
                coverage={'omitted_files': 141, 'selected_files': 6})


def reply(data):
    return {'model': 'gpt-6.2-sol', 'output': [{'type': 'message', 'role': 'assistant', 'content': [
        {'type': 'output_text', 'text': json.dumps(data)}]}],
        'usage': {'input_tokens': None, 'output_tokens': 150}}


class BriefcaseTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('tools.briefcase'), 'w1_t2 adapter missing')
        from tools import briefcase
        self.b = briefcase

    def test_pin_failure_precedes_document_parsing(self):
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.b.prepare(lambda url: b'not the pinned bytes')

    def test_prepared_input_coverage_currency_and_stress(self):
        if not (self.b.WORK / 'input.json').exists():
            self.skipTest('Run the public prepare command to test actual inputs offline')
        data = self.b.load_packet()
        self.assertEqual(data['task_id'], 'w1_t2')
        self.assertEqual(data['coverage']['selected_cells'], 457)
        self.assertEqual(data['coverage']['omitted_files'], 141)
        self.assertEqual(data['sources']['SCAN']['tables']['Volume'][-1][:4],
                         [13, 'all channels - Q1 2026 retail eggs', '-', '25000'])
        self.require_excel()
        assumptions = plan()
        assumptions['cases']['Base'].update(supply_shock=-.1, feed_shock=.2, growth=.01,
                                          real_price=.05, supply_growth=.02)
        raw = self.b.render(data, assumptions)
        check = self.b.validate_workbook(raw, data, assumptions)
        self.assertEqual(check['formulas'], 737)
        _, reader = self.b.excel()
        wb = reader.load_workbook(io.BytesIO(raw), data_only=True)
        self.addCleanup(wb.close)
        self.assertEqual(wb['Drivers']['B18'].value, .027)
        self.assertEqual(wb['Base']['C22'].value, .61)
        self.assertAlmostEqual(wb['Base']['B30'].value, 87.21)
        self.assertAlmostEqual(wb['Base']['B46'].value, 96.9)
        self.assertAlmostEqual(wb['Base']['B41'].value, 7.6)
        self.assertEqual(wb['Base']['D18'].value, 0)

    def test_extract_preserves_sparse_rows_values_and_literal_text(self):
        buf = io.BytesIO()
        with ZipFile(buf, 'w') as z:
            z.writestr('xl/workbook.xml', '<workbook><sheets><sheet name="Sales"/></sheets></workbook>')
            z.writestr('xl/worksheets/sheet1.xml', '''<worksheet><sheetData>
              <row r="5"><c r="B5" t="inlineStr"><is><t>=2+3</t></is></c>
              <c r="D5" t="n"><v>0</v></c></row><row r="6"><c r="A6" s="8" t="n"/></row>
              <row r="8"><c r="A8" t="n"><v>1.5</v></c></row>
              </sheetData></worksheet>''')
        self.assertEqual(self.b.tables(buf.getvalue()), {'Sales': [[5, None, '=2+3', None, 0], [8, 1.5]]})

    def test_bad_plans_rejected(self):
        for where, key, bad in [(['cases', 'Base'], 'exit', .51),
                                (['cases', 'Exit'], 'sources', ['MISSING']),
                                (['cases', 'Exit'], 'growth', True),
                                (['cases', 'Base'], 'capex', float('nan')),
                                (['cases', 'Convert'], 'extra', 'evil'),
                                (['drivers'], 'aurora_share', [0, 'PEERS', 'p2']),
                                (['drivers'], 'aurora_barn', [.6, 'AURORA', 'p1']),
                                (['history'], '2024', [0, 1, 'reported', 'SCAN', 'p1'])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = plan()
                obj = data
                for k in where:
                    obj = obj[k]
                obj[key] = bad
                self.b.validate_plan(data)

    def test_uses_observed_effort_only_and_sanitizes_report(self):
        for reasoning, expected in [({}, None), (None, None), ({'effort': None}, None),
                                    ({'effort': 'low'}, 'low'), ({'effort': 'private-text'}, 'other')]:
            with self.subTest(reasoning=reasoning):
                response = reply(plan()) | {'reasoning': reasoning}
                self.assertEqual(self.b.parse_reply(response), plan())
                report = {}
                self.b.usage(response, report)
                self.assertEqual(report['observed_effort'], expected)
                self.assertNotIn('private-text', str(report))
        with self.assertRaises(self.b.provider.Failure):
            self.b.usage(reply(plan()) | {'reasoning': {'effort': 3}}, {})

    def test_rejects_wrong_profile_tools_refusals_and_ambiguous_json(self):
        missing = reply(plan())
        del missing['model']
        with self.assertRaises(ValueError):
            self.b.parse_reply(missing)
        for delta in [{'model': 'other'}, {'model': None},
                      {'output': [{'type': 'function_call'}]}, {'status': 'incomplete'},
                      {'output': [{'type': 'message', 'content': [{'type': 'refusal'}]}]},
                      {'output': [{'type': 'message', 'content': [{'type': 'output_text',
                                                                  'text': '{"a":1,"a":2}'}]}]}]:
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                self.b.parse_reply(reply(plan()) | delta)

    def test_cli_offline_client_single_use_and_redaction(self):
        self.require_excel()
        folder = self.b.WORK
        folder.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            work = Path(temp)
            blob = json.dumps(packet()).encode()
            (work / 'input.json').write_bytes(blob)
            with patch.object(self.b, 'WORK', work), \
                    patch.object(self.b, 'INPUT_SHA', hashlib.sha256(blob).hexdigest()), \
                    patch.object(self.b.provider, 'Client') as factory, \
                    patch('sys.stdout', new_callable=io.StringIO), patch('sys.stderr', new_callable=io.StringIO):
                client = factory.return_value
                client.respond.return_value = reply(plan())
                self.assertEqual(self.b.main(['predict', '--seconds', '45']), 0)
                factory.assert_called_once_with()
                body = client.respond.call_args.args[0]
                self.assertNotIn('tools', body)
                self.assertEqual(body['model'], 'gpt-6.2-sol')
                self.assertNotIn('reasoning', body)
                self.assertNotIn('reasoning_effort', body)
                self.assertEqual(body['max_output_tokens'], self.b.provider.OUTPUT_TOKENS)
                self.assertIn('Public task fixture', str(body['input']))
                self.assertEqual(self.b.main(['verify']), 0)
                self.assertNotEqual(self.b.main(['predict']), 0)
                report = json.loads((work / 'attempt-01/report.json').read_bytes())
                self.assertEqual(report['provider'], 'hollow')
                self.assertEqual((report['requested_model'], report['observed_model']), ('gpt-6.2-sol',) * 2)
                self.assertIsNone(report['requested_effort'])
                self.assertIsNone(report['observed_effort'])
                self.assertEqual((report['calls'], report['input_tokens'], report['output_tokens']), (1, None, 150))
                self.assertGreaterEqual(report['elapsed_seconds'], 0)
                self.assertEqual(report['coverage']['omitted_files'], 141)
                client.respond.side_effect = RuntimeError('sensitive synthetic payload')
                self.assertNotEqual(self.b.main(['predict', '--attempt', '2']), 0)
                error = (work / 'attempt-02/report.json').read_text(encoding='utf-8')
                self.assertNotIn('sensitive', error)
                self.assertEqual(json.loads(error)['status'], 'failed')
                client.respond.side_effect = self.b.provider.Failure('quota', 'sensitive synthetic payload')
                self.assertNotEqual(self.b.main(['predict', '--attempt', '5']), 0)
                quota = json.loads((work / 'attempt-05/report.json').read_bytes())
                self.assertEqual(quota['category'], 'quota')
                self.assertNotIn('sensitive', str(quota))
                client.respond.side_effect = None
                client.respond.return_value = reply({'untrusted': 'sensitive synthetic payload'})
                self.assertNotEqual(self.b.main(['predict', '--attempt', '4']), 0)
                bad = json.loads((work / 'attempt-04/report.json').read_bytes())
                self.assertEqual((bad['stage'], bad['output_tokens'], bad['reason']),
                                 ('parse', 150, 'unexpected fields'))
                self.assertNotIn('sensitive', str(bad))
                self.assertFalse((work / 'attempt-04/market_model.xlsx').exists())
                (work / 'input.json').write_bytes(blob + b' ')
                self.assertNotEqual(self.b.main(['predict', '--attempt', '3']), 0)
                self.assertEqual(client.respond.call_count, 4)

    def require_excel(self):
        try:
            self.b.excel()
        except ImportError:
            self.skipTest('Install the isolated Excel dependencies per BRIEFCASE.md')

    def test_workbook_reconciles_capex_flock_fx_demand_and_literal_notes(self):
        self.require_excel()
        data = plan()
        data['cases']['Convert']['real_price'] = .1
        data['cases']['Convert']['feed_shock'] = .2
        data['cases']['Base']['basis'] = '{=A1+1}'
        data['drivers']['aurora_k'][2] = '=1+1'
        out = self.b.render(packet(), data)
        self.assertEqual(self.b.render(packet(), data), out)
        check = self.b.validate_workbook(out, packet(), data)
        self.assertGreater(check['formulas'], 100)
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(out), data_only=True)
        self.assertEqual(wb['Estimates']['F6'].value, 300)
        self.assertEqual(wb['Base']['C6'].value, 200)
        self.assertEqual(wb['Base']['C8'].value, 100)
        self.assertEqual(wb['Base']['C17'].value, 87.5)
        self.assertAlmostEqual(wb['Base']['C19'].value, .40625)
        self.assertAlmostEqual(wb['Base']['C34'].value, 292.5)
        self.assertAlmostEqual(wb['Exit']['C30'].value, 68)
        self.assertAlmostEqual(wb['Convert']['B29'].value, 100 / (1.1 * 1.048))
        self.assertEqual(wb['Drivers']['D7'].value, '=1+1')
        wb.close()
        wb = openpyxl.load_workbook(io.BytesIO(out))
        self.assertEqual(wb['Drivers']['D7'].data_type, 's')
        self.assertEqual((wb['Cases']['A19'].data_type, wb['Cases']['A19'].value), ('s', '{=A1+1}'))
        self.assertEqual(wb['Base']['C34'].data_type, 'f')
        broken = io.BytesIO()
        sheet = 'xl/worksheets/sheet%d.xml' % (wb.sheetnames.index('Base') + 1)
        wb.close()
        with ZipFile(io.BytesIO(out)) as src, ZipFile(broken, 'w') as dst:
            for name in src.namelist():
                raw = src.read(name)
                if name == sheet:
                    pos = raw.index(b'<f>', raw.index(b'r="C34"')) + 3
                    raw = raw[:pos] + b'1' + raw[raw.index(b'</f>', pos):]
                dst.writestr(name, raw)
        with self.assertRaises(ValueError):
            self.b.validate_workbook(broken.getvalue(), packet(), data)
