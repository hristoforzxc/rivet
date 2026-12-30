"""Corroborated abbreviation and typographical evidence in linked tables."""

from itertools import product
from unittest import TestCase

from rivet import record_linkage as match


def variants(word):
    yield word
    for n in range(len(word)-1):
        yield word[:n] + word[n:n+2][::-1] + word[n+2:]


def paired(a, b):
    header = 'id,given_name,surname,telephone,birthdate,address,email,license_id\n'
    result = match.fit([('one.csv', header + '1,' + a + '\n'), ('two.csv', header + '2,' + b + '\n')],
                       lambda: None)
    return result.group_ids['one.csv'][0] == result.group_ids['two.csv'][0]


class NameEvidenceTests(TestCase):
    def test_two_swaps_can_repair_a_full_or_short_name(self):
        for full in ('josephine', 'tallulah', 'neil', 'liam', 'dèsirée'):
            for n in range(3, len(full)+1):
                for left, right in product(variants(full[:n]), variants(full)):
                    self.assertGreater(match._given(left, right), 0, (left, right))
                    self.assertEqual(match._given(left, right), match._given(right, left))

    def test_swap_witness_matches_exhaustive_search(self):
        words = [''.join(w) for n in range(3, 6) for w in product('ab', repeat=n)]
        for left, right in product(words, repeat=2):
            if len(left) > len(right):
                continue
            exact = any(b.startswith(a) for a, b in product(variants(left), variants(right)))
            self.assertEqual(match._compatible_prefix(left, right), exact, (left, right))

    def test_missing_or_extra_letters_need_support(self):
        for left, right in (('annabel', 'anabel'), ('yevhen', 'yevhan'), ('leila', 'leilah')):
            self.assertTrue(match._one_letter(left, right))
            self.assertTrue(match._one_letter(right, left))
        for left, right in (('am', 'ama'), ('samuel', 'samuel'), ('maura', 'maria'), ('angela', 'angelica')):
            self.assertFalse(match._one_letter(left, right))
        self.assertTrue(paired('Annabel,Ferrer,9328017519,1990-10-17,,,',
                               'Anabel,Ferrer,9328017519,1990-10-17,,,'))
        self.assertFalse(paired('Annabel,Ferrer,,,,,', 'Annabel,Ferrer,,,,,'))

    def test_shortened_name_with_typo_and_correct_birth(self):
        self.assertTrue(paired('Lei,Martin,,1990-10-17,,,', 'Elionor,Martin,,1990-10-17,,,'))
        self.assertTrue(paired('Josphine,Morel,,1991-06-21,5 Wise Way,,',
                               'Josephine,Morel,,1991-06-21,5 Wise Way,,'))

    def test_household_alone_cannot_explain_a_personal_conflict(self):
        for right in ('Arthur,Castro,3210987945,1971-01-06,658 Lake Rd,family@example.com,',
                      'Emery,Castro,3210987945,1975-01-06,658 Lake Rd,family@example.com,'):
            self.assertFalse(paired('Emery,Castro,3210987945,1971-01-06,658 Lake Road,family@example.com,', right))
        self.assertFalse(paired(',Castro,3210987945,,658 Lake Rd,,', ',Castro,3210987945,,658 Lake Rd,,'))
        self.assertFalse(paired('J,Martinez,3210987945,1960-09-09,,,', 'Javier,Martinez,3210987945,1960-09-09,,,'))
        self.assertFalse(paired('J,Martinez,3210987945,,17 Main Dr,,', 'J,Martinez,3210987945,,17 Main Drive,,'))

    def test_known_household_email_cannot_be_personal_evidence(self):
        header = 'id,surname,email,address,phone\n'
        one = '1,Walsh,family@example.org,21 Brown St,2489236111\n'
        two = '2,Walsh,family@example.org,17 Main St,7349567111\n'
        case = match.fit([('one.csv', header + one + two), ('two.csv', header + one)], lambda: None)
        self.assertEqual(case.summary()['group_sizes'], {1: 3})

    def test_distinct_institutional_ids_remain_a_veto(self):
        self.assertFalse(paired('Paola,Navarro,6438279541,1982-04-05,,,D41958',
                                'Paola,Navarro,6438279541,1982-04-05,,,D41959'))

    def test_phone_transposition_can_retrieve_a_pair_without_another_exact_key(self):
        self.assertTrue(paired('Josephine,Levin,1113447890,,,,', 'Jospehine,Levin,1114347890,,,,'))
        self.assertFalse(paired('Josephine,Levin,1113447890,,,,', 'Jospehine,Levin,1110987443,,,,'))

    def test_neighbouring_dates_use_the_calendar(self):
        self.assertTrue(paired('Leona,Diaz,,2000-02-29,,,', 'Leona,Diaz,,2000-03-01,,,'))
        self.assertTrue(paired('Leona,Diaz,,1985-12-31,,,', 'Leona,Diaz,,1986-01-01,,,'))
        self.assertFalse(paired('Leona,Diaz,,2000-02-28,,,', 'Leona,Diaz,,2000-03-01,,,'))
