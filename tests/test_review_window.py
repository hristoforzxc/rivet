"""A second reading must leave time to deliver an already completed answer."""

from threading import Event
from unittest import TestCase
from unittest.mock import patch

from rivet import answer
from rivet.provider import Failure
from tests.test_answer import call, text
from tests.test_quantitative import FIGURE, IMAGE, MATH


class Window(TestCase):
    def setUp(self):
        self.now = 213.0
        self.end = self.now + 180
        self.limits = []
        self.enterContext(patch.object(answer, 'monotonic', side_effect=lambda: self.now))

    def respond(self, body, timeout):
        self.limits.append(self.now + timeout)
        if len(self.limits) == 1:
            self.now += 21.5
            return {'output': [text('5')]}
        self.now += timeout
        raise Failure('timeout', 'deadline')

    def test_only_review_has_a_shorter_deadline(self):
        events = []
        result = answer.answer(FIGURE, client=self, image=IMAGE, seconds=180, emit=events.append)
        self.assertEqual(result['answer'], '5')
        self.assertEqual(result['usage']['failed_reviews'], 1)
        self.assertEqual(self.limits[0], self.end)
        self.assertTrue(self.end - 4 <= self.limits[1] <= self.end - .25)
        self.assertLess(self.now, self.end)
        self.assertEqual(events[-1], dict(kind='review_unavailable', failure='timeout'))

    def test_an_earlier_external_deadline_is_still_fatal(self):
        initial = self.respond

        def expire(body, timeout):
            if not self.limits:
                return initial(body, timeout)
            self.now += .125
            raise Failure('timeout', 'deadline')

        with patch.object(self, 'respond', side_effect=expire), self.assertRaises(Failure) as caught:
            answer.answer(FIGURE, client=self, image=IMAGE)
        self.assertEqual(caught.exception.reason, 'deadline')

    def test_late_interruption_and_user_cancel_still_win(self):
        initial = self.respond
        for kind in ('timeout', 'cancelled'):
            self.now, self.limits, event = self.end - 180, [], Event()

            def interrupted(body, timeout):
                if not self.limits:
                    return initial(body, timeout)
                self.now = self.end if kind == 'timeout' else self.now + timeout
                if kind == 'cancelled':
                    event.set()
                raise Failure('timeout', 'deadline')

            with patch.object(self, 'respond', side_effect=interrupted), self.assertRaises(Failure) as caught:
                answer.answer(FIGURE, client=self, image=IMAGE, cancel=event)
            self.assertEqual(caught.exception.kind, kind)

    def test_compute_during_optional_check_cannot_spend_the_delivery_window(self):
        initial = self.respond

        def compute(body, timeout):
            if not self.limits:
                return initial(body, timeout)
            self.limits.append(self.now + timeout)
            self.now += timeout - .5
            return {'output': [call('print(5)')]}

        def finish(action, seconds, question):
            self.assertLessEqual(seconds, .51)
            self.now += seconds + .01
            return {'output': '5', 'ok': True}

        with patch.object(self, 'respond', side_effect=compute), patch.object(answer, '_compute', side_effect=finish):
            result = answer.answer(MATH, client=self, compute=True, limit=3)
        self.assertEqual(result['answer'], '5')
        self.assertEqual(len(self.limits), 2)
        self.assertLess(self.now, self.end)
        self.assertEqual(result['usage']['failed_reviews'], 1)
