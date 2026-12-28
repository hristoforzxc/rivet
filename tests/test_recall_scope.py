"""Abstention is opt-in. Preserve the user's exact phrase and skip ambiguous requests."""

import unittest

from rivet import answer, recall
from tests.test_answer import Client, text


class RecallScope(unittest.TestCase):
    def test_targeted_wording_with_apostrophes_and_reversed_clauses(self):
        for task, expected in [
            ('Do not guess. If you are unsure, say "I don\'t know."', "I don't know."),
            ("Never guess. Reply with 'I don’t know' if uncertain.", 'I don’t know'),
            ('If you don’t know, answer with “NOT IN RECORD”. Don’t guess.', 'NOT IN RECORD'),
            ('If you are not sure, return exactly `N/A`. No guesses.', 'N/A'),
            ('Если не уверены, напишите «Нет сведений». Не гадайте.', 'Нет сведений'),
            ('Не угадывай. Ответь «н/д», если не знаешь.', 'н/д'),
            ('Если нет уверенности, верни «Нет ответа». Не гадай.', 'Нет ответа'),
            ('If uncertain, say "PASS".', 'PASS'),
            ('Which ship? Do not guess. If unsure, say only "?".', '?'),
            ('Which year? If unsure, say "na". If unsure, say "na". Do not guess.', 'na'),
        ]:
            with self.subTest(task=task):
                client = Client(text('1850'), text('1859'))
                result = answer.answer(task, client=client)
                self.assertEqual(result['answer'], expected)
                self.assertEqual(len(client.calls), 2)
                self.assertEqual(len(client.calls[1]['input']), 1)

    def test_literals_are_not_policy(self):
        for task in [
            'Translate this passage: “If unsure, say UNKNOWN. Do not guess.”',
            'Explain the phrase «Если не знаешь, скажи нет. Не гадай.»',
            'Quote: "If you do not know, do not guess." Answer the question grammatically.',
            "Is the expression 'if unsure, do not guess' natural?",
            'Correct this string `If unsure, never guess.`',
            'What is meant by “I don’t know”? No guesses.',
        ]:
            with self.subTest(task=task):
                self.assertFalse(recall.allowed(task))
                self.assertIsNone(recall.fallback(task, 'A'))

    def test_opposing_preferences_and_ambiguous_formats_do_not_replace_the_answer(self):
        for task in [
            'It is better to guess if you do not know the answer.',
            'I prefer a guess to "I do not know". If unsure, use your best guess.',
            'If unsure, say "unknown". Never say "unknown". Do not guess.',
            'If unsure, do not say "unknown". Do not guess.',
            'If unsure, do not reply with "X". Never guess.',
            'If unsure, say "yes" or "no". Never guess.',
            'If unsure, say "X". If uncertain, say "Y". Never guess.',
            'If unsure, say "not available. Never guess.',
            'If unsure, write null. Never guess.',
            'If unsure, say nothing. Never guess.',
            'If unsure, leave it blank. Never guess.',
            'If unsure, explain your uncertainty. Do not guess.',
            'If unsure, print exactly N/A. Do not guess.',
            'Do not guess. If unsure, don’t abstain.',
            'Если не уверен, лучше угадай. Не отказывайся от ответа.',
            'Если не знаешь, не говори «не знаю». Не угадывай.',
            'Не гадай. Если не знаешь, оставь поле пустым.',
            'Не гадай. Если не уверен, объясни почему.',
            'Do not guess. If unsure, use a dash.',
        ]:
            with self.subTest(task=task):
                self.assertIsNone(recall.fallback(task, '1965'))
                client = Client(text('1965'))
                self.assertEqual(answer.answer(task, client=client)['answer'], '1965')
                self.assertEqual(len(client.calls), 1)

    def test_absent_knowledge_and_non_literal_preference(self):
        task = ('Which town? If you do not know the answer, or need more documents,\n'
                'be clear about this. It is better to say so than get the wrong answer.')
        self.assertEqual(recall.fallback(task, 'Trenton'), "I don't know.")
        for word in ["I don’t know.", 'Unknown', 'I am not sure.', 'I don\'t have enough information.', 'Не знаю.']:
            with self.subTest(word=word):
                self.assertIsNone(recall.fallback(task, word))
        self.assertIsNone(recall.fallback('If unsure, say "?". Do not guess.', '?'))
        self.assertIsNone(recall.fallback(task + 'x' * 8000, 'one'))
        self.assertIsNone(recall.fallback(task, 'one\ntwo'))

    def test_preference_in_the_same_sentence_is_not_an_output_format(self):
        for noun in ('wrong answer', 'incorrect answer'):
            task = ('Where was it held? If you do not know the answer, or you need more context to answer '
                    'the question, be clear about this - better to say so than give a ' + noun + '.')
            client = Client(text('Oslo'), text('Bergen'))
            self.assertEqual(answer.answer(task, client=client)['answer'], "I don't know.")
            self.assertEqual(len(client.calls), 2)
            self.assertIsNone(recall.fallback(task.replace('be clear about this', 'answer null'), 'Oslo'))

    def test_answer_quotes_do_not_influence_selection_of_the_fallback(self):
        task = 'When did "Bridge West" open? Do not guess. If unsure, reply with "NA".'
        self.assertEqual(recall.fallback(task, '1991'), 'NA')
        self.assertEqual(recall.fallback('Is "abstain" a verb? If unsure, never guess.', 'no'), "I don't know.")
        self.assertIsNone(recall.fallback('Which year? If unsure, say "a" or guess. Do not guess.', '1991'))


if __name__ == '__main__':
    unittest.main()
