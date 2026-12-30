"""Checks on actual trial assignments, without provider access."""

from copy import deepcopy
from unittest import TestCase

from tools import five_protocol as protocol


class Comparability(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registered = protocol.load()

    def test_known_trials_sample_and_client_count(self):
        report = protocol.summary(self.registered)
        self.assertEqual(report['questions'], 166)
        self.assertEqual(report['slots'], 830)
        self.assertEqual(protocol.digest(report), '5e74db006e04f98c592b2fb804ce6da9428b80c835e7be4f54d2d9e3eecba186')
        self.assertEqual(len(set(report['versions'].values())), 3)
        self.assertEqual(len(report['groups']), 5)

    def test_no_omitted_release_or_duplicate_assignment(self):
        plans = deepcopy(self.registered)
        del plans['trace']
        with self.assertRaisesRegex(ValueError, 'order of trials'):
            protocol.check(plans)
        plans = deepcopy(self.registered)
        slots = plans['plan']['slots']
        slots[-1] = slots[0]
        with self.assertRaisesRegex(ValueError, 'one slot'):
            protocol.check(plans)
        plans = deepcopy(self.registered)
        plans['trace']['questions'][0]['text_sha256'] = plans['field']['questions'][0]['text_sha256']
        with self.assertRaisesRegex(ValueError, 'Repeated task'):
            protocol.check(plans)

    def test_same_model_runtime_price_client_and_limits(self):
        for path, new, error in [
            (('prices', 'input'), 4.9, 'runtime'), (('model',), 'another', 'runtime'),
            (('clients', 'freehand', 'source_sha256'), '4'*64, 'client builds'),
            (('limits', 'logic', 'seconds'), 181, 'task policy'),
            (('slots', 5, 'allow_offline'), False, 'task policy'),
            (('created',), '2026-11-01', 'scheduled run')]:
            with self.subTest(path=path):
                plans = deepcopy(self.registered)
                node = plans['logic']
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = new
                with self.assertRaisesRegex(ValueError, error):
                    protocol.check(plans)
