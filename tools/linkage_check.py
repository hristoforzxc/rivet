"""Pairwise precision and recall on generated tables. No customer data or API calls."""

import argparse
from collections import Counter
import csv
from datetime import date, timedelta
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from random import Random
import re

from rivet import record_linkage


# Prefixes deliberately collide within a household. The names, numbers and contacts
# below are synthetic. The person's internal key is never placed in the CSVs.
_NAMES = (('Alexandra', 'Alexander', 'Alex'), ('Daniel', 'Danielle', 'Dan'),
          ('Jessie', 'Jessica', 'Jess'), ('Martin', 'Martina', 'Mart'),
          ('Samuel', 'Samantha', 'Sam'), ('Leonora', 'Leonard', 'Leo'),
          ('Dominic', 'Dominique', 'Dom'), ('Cameron', 'Camille', 'Cam'))
_SURNAMES = 'River Stone Silva Taylor Park Lin Xiao Moreno Ortiz Janes Rose Zhang King Reed Wilson Jones'.split()
_MONTHS = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()
_HEADERS = (('id', 'first_name', 'last_name', 'date_of_birth', 'phone', 'email', 'address', 'license_id'),
            ('row_id', 'full_name', 'birthdate', 'mobile_phone', 'email_address', 'street_address'),
            ('record_id', 'last_first_name', 'dob', 'telephone', 'service_address', 'license_id'),
            ('id', 'given_name', 'surname', 'birthday', 'phone_number', 'email', 'billing_address'))
CASES = ('clean', 'shared', 'sparse', 'edits', 'combined')


def _damage(rng, text):
    i = rng.randrange(len(text) - 1)
    return text[:i] + text[i+1] + text[i] + text[i+2:]


def generate(scenario, count, seed):
    """Four independently ordered exports. Truth stays separate from the presented rows."""
    if scenario not in CASES or type(count) is not int or not 20 <= count <= 8000:
        raise ValueError('Unexpected simulation size or condition')
    rng = Random(f'{seed}/{scenario}')
    shared, sparse, edits = (scenario in (k, 'combined') for k in ('shared', 'sparse', 'edits'))
    channels = [[] for _ in _HEADERS]
    for home in range(count):
        surname = rng.choice(_SURNAMES)
        names = rng.choice(_NAMES)
        born = date(1950, 1, 1) + timedelta(days=rng.randrange(18000))
        house_phone = str(rng.randrange(2000000000, 9999999999))
        house_contact = f'home{rng.getrandbits(40):010x}@example.org'
        address = f'{rng.randrange(10, 9999)} {rng.choice(_SURNAMES)} Street Apt {rng.randrange(1, 180)}'
        twins = shared and rng.random() < .42
        family_mail = shared and rng.random() < .2
        for member in range(2):
            person = 2 * home + member
            first = names[member]
            day = born if twins or not member else born + timedelta(days=rng.randrange(366, 3700))
            phone = house_phone if shared else str(rng.randrange(2000000000, 9999999999))
            email = house_contact if family_mail else f'private{rng.getrandbits(48):012x}@example.org'
            license_id = f'Z{rng.getrandbits(44):011X}'
            available = rng.sample(range(4), rng.choice([1, 2, 2, 3, 3, 4, 4, 4]))
            for source in available:
                def keep(value):
                    return '' if sparse and rng.random() < .27 else value

                short = shared and rng.random() < .27
                given = names[2] if short else first
                if edits and rng.random() < .18:
                    given = _damage(rng, given)
                last = _damage(rng, surname) if edits and rng.random() < .08 else surname
                if source == 3:
                    given = given.upper()
                tel = _damage(rng, phone) if edits and rng.random() < .14 else phone
                tel = [tel, f'+1 ({tel[:3]}) {tel[3:6]}-{tel[6:]}',
                       tel[:3] + '.' + tel[3:6] + '.' + tel[6:], tel][source]
                where = address.replace('Street', 'St.') if source % 2 else address
                if edits and rng.random() < .12:
                    where = 'Moved ' + str(rng.getrandbits(32))
                contact = email.upper() if source == 1 else email
                if edits and rng.random() < .20:
                    contact = f'new{rng.getrandbits(40):010x}@example.org'
                d = day + timedelta(days=1) if edits and rng.random() < .04 else day
                date_text = (d.isoformat(), f'{d.month:02}/{d.day:02}/{d.year}',
                             f'{_MONTHS[d.month-1]} {d.day}, {d.year}', f'{d.year}{d.month:02}{d.day:02}')[source]
                dob, tel, mail, street, ident = map(keep, (date_text, tel, contact, where, license_id))
                row = ((given, last, dob, tel, mail, street, ident),
                       (given + ' ' + last, dob, tel, mail, street),
                       (last + ', ' + given, dob, tel, street, ident),
                       (given, last, dob, tel, mail, street))[source]
                channels[source].append((person, row))
    tables, keys = {}, {}
    for i, rows in enumerate(channels):
        path = f'table-{i}.' + ('tsv' if i % 2 else 'csv')
        rng.shuffle(rows)
        buf = StringIO(newline='')
        writer = csv.writer(buf, delimiter='\t' if i % 2 else ',')
        writer.writerow(_HEADERS[i])
        keys[path] = []
        for k, (person, row) in enumerate(rows):
            writer.writerow([str(k + 1), *row])
            keys[path].append(person)
        tables[path] = buf.getvalue()
    return tables, keys


def baseline(tables, *, contacts):
    """Transitive exact matches on full name + DOB, optionally e-mail and license too."""
    keys, roots, ids = {}, [], {}

    def find(i):
        while i != roots[i]:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    for path, table in tables.items():
        rows = csv.reader(StringIO(table, newline=''), delimiter='\t' if path.endswith('.tsv') else ',')
        header = next(rows)
        source = _HEADERS.index(tuple(header))
        ids[path] = []
        for data in rows:
            i = len(roots)
            roots.append(i)
            ids[path].append(i)
            row = dict(zip(header, (x.strip().casefold() for x in data), strict=True))
            name = row.get('full_name')
            if source == 2:
                name = ' '.join(reversed(row['last_first_name'].split(', ')))
            if name is None:
                name = (data[1] + ' ' + data[2]).casefold()
            day = data[2 if source in (1, 2) else 3]
            links = []
            if day:
                if source == 1:
                    day = day[-4:] + day[:2] + day[3:5]
                if source == 2:
                    m, d, y = day.replace(',', '').split()
                    day = y + f'{_MONTHS.index(m)+1:02}{int(d):02}'
                links.append(('name_dob', re.sub(r'\W', '', name), day.replace('-', '')))
            if contacts:
                for attr in ('email', 'email_address', 'license_id'):
                    if row.get(attr):
                        links.append(('email' if 'email' in attr else 'license', row[attr]))
            for key in links:
                roots[find(i)] = find(keys.setdefault(key, i))
    return {path: [find(i) for i in refs] for path, refs in ids.items()}


def metrics(predicted, truth):
    if predicted.keys() != truth.keys() or any(len(v) != len(truth[k]) for k, v in predicted.items()):
        raise ValueError('Incomplete output')
    # The contingency table counts all implied pairs, including false links
    # within a source, in linear space even when a baseline creates a giant cluster.
    actual, forecast, overlap = Counter(), Counter(), Counter()
    for k, refs in truth.items():
        for label, group in zip(refs, predicted[k], strict=True):
            actual[label] += 1
            forecast[group] += 1
            overlap[label, group] += 1

    def choose2(counts):
        return sum(n * (n-1) // 2 for n in counts.values())

    n, m, hits = map(choose2, (actual, forecast, overlap))
    return dict(truth=n, predicted=m, matched=hits, precision=round(hits/m, 6) if m else None,
                recall=round(hits/n, 6) if n else None, f1=round(2*hits/(m+n), 6) if m+n else None)


def evaluate(count=800, seed=93731):
    cases = {}
    for scenario in CASES:
        tables, truth = generate(scenario, count, seed)
        result = record_linkage.fit(list(tables.items()), lambda: None)
        fingerprint = json.dumps([tables, truth], sort_keys=True, separators=(',', ':')).encode()
        cases[scenario] = dict(data_sha256=sha256(fingerprint).hexdigest(), rows=sum(map(len, truth.values())),
                               name_date=metrics(baseline(tables, contacts=False), truth),
                               exact_union=metrics(baseline(tables, contacts=True), truth),
                               rivet=metrics(result.group_ids, truth))
    return dict(kind='synthetic record linkage diagnostic', households_per_case=count, seed=seed, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--households', type=int, default=800)
    parser.add_argument('--seed', type=int, default=93731)
    opts = parser.parse_args()
    result = evaluate(opts.households, opts.seed)
    data = json.dumps(result, sort_keys=True, indent=2) + '\n'
    if opts.check and opts.check.read_bytes() != data.encode():
        raise SystemExit('Result differs from the saved run')
    if opts.out:
        with opts.out.open('xb') as stream:
            stream.write(data.encode())
    for label, row in result['cases'].items():
        print(label, row['rows'], {k: row[k]['f1'] for k in ('name_date', 'exact_union', 'rivet')},
              'precision', row['rivet']['precision'], 'recall', row['rivet']['recall'])


if __name__ == '__main__':
    main()
