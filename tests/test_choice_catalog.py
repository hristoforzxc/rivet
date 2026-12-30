"""Repeated lists must expand back to the original, including order and accents."""

import random
import re
from unittest import TestCase

from rivet import answer, constraints, reading
from tests.test_answer import Client, text


ITEMS = ('Tromsø under the midnight sun', 'Fête de la musique à Lyon', 'Nara station after midnight',
         'Trains crossing the high desert', 'The old lighthouse at dawn', 'A bicycle ride in Montréal',
         'The voyage of the second fleet', 'Manuscripts from the red archive')
HEADER = 'Which option has the most similar stories in terms of audience appeal?\nOptions:\n'
FOOTER = '\n\nGive only the final answer.'


def examples(seed=13):
    rng = random.Random(seed)
    entries = list(ITEMS)
    rng.shuffle(entries)
    lines = []
    for i, label in enumerate('EGBACDFH'):
        block = (entries * 2)[i:i + 5]
        rng.shuffle(block)
        lines.append(f'({label}) ' + ', '.join(block))
    return HEADER + '\n'.join(lines) + FOOTER


def project(task):
    return reading.catalog(task, constraints.OutputRules(constraints.directives(task)))


class CatalogTests(TestCase):
    def test_round_trip_preserves_all_options(self):
        for seed in range(50):
            original = examples(seed)
            compact = project(original)
            self.assertLess(len(compact), len(original) * 0.6)
            self.assertTrue(compact.startswith(HEADER))
            self.assertTrue(compact.endswith(FOOTER))
            legend, rows = compact[len(HEADER):-len(FOOTER)].split('\n\n')
            by_code = dict(line.split(' = ', 1) for line in legend.splitlines())
            self.assertEqual(list(by_code.values()), sorted(ITEMS, key=str.casefold))
            expanded = []
            for row in rows.splitlines():
                label, *numbers = row.split()
                expanded.append(label + ' ' + ', '.join(by_code[n] for n in numbers))
            self.assertEqual(HEADER + '\n'.join(expanded) + FOOTER, original)
            self.assertEqual(constraints.option_labels(compact), constraints.option_labels(original))

    def test_reject_inconsistent_or_text_sensitive_layouts(self):
        original = examples()
        for variant in (original.replace('(G)', '(E)'), original.replace('(G) ', '(G)  '),
                        original.replace('(G)', '\n(G)'), original.replace(ITEMS[0], 'Private', 1),
                        original.replace(ITEMS[1], 'North, South'), original.replace(ITEMS[2], '14'),
                        original.replace(ITEMS[1], 'Bad | entry'), original.replace(ITEMS[3], ITEMS[0]),
                        original.replace(HEADER, 'Find the longest spelling in these groups.\n'),
                        original + ' Explain why.', original.removesuffix(FOOTER),
                        original + '\n> Note', original + '\n~~~\na\n~~~',
                        re.sub(r'\(A\) .*', '(A) x, y, z', original),
                        re.sub(r'\(A\) .*', '(A) x, y, x, y, z', original)):
            with self.subTest(beginning=variant[:60]):
                self.assertIsNone(project(variant))

    def test_review_and_arbitration_use_the_same_legend(self):
        original = examples()
        client = Client(text('(E)'), text('(A)'), text('(G)'))
        events = []
        result = answer.answer(original, client=client, compute=True, emit=events.append)
        self.assertEqual(result['answer'], '(G)')
        self.assertEqual(result['usage']['calls'], 3)
        compact = project(original)
        for body in client.calls:
            self.assertEqual(body['input'][0]['content'][0]['text'], compact)
            self.assertIn('no rank', body['instructions'])
            self.assertNotIn(ITEMS[0], body['instructions'])
        self.assertEqual(events[0], {'kind': 'indexed_choices', 'before': len(original), 'after': len(compact)})
        self.assertNotIn(ITEMS[0], str(events))

    def test_manual_modes_and_quoted_material_are_not_transformed(self):
        for change, options in [('', {}), ('', {'compute': True, 'skill': 'choose'}),
                                ('', {'compute': True, 'image': b'\x89PNG\r\n\x1a\n...'}),
                                ('\nDo not run code.', {'compute': True}), ('\n> Exhibit', {'local_first': True})]:
            original = examples() + change
            client = Client(text('B'), text('B'))
            answer.answer(original, client=client, **options)
            self.assertEqual(client.calls[0]['input'][0]['content'][0]['text'], original)
