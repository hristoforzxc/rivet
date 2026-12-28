"""Exact conversions with explicit dimensions and an unambiguous target unit."""

from fractions import Fraction
import re

from .calculation import Calculation


_MEASURES = {
    'time': {
        '1/1000': 'ms millisecond milliseconds мс миллисекунда миллисекунды миллисекунд',
        '1': 's sec second seconds с сек секунда секунду секунды секунд секундах',
        '60': 'min minute minutes мин минута минуту минуты минут минутах',
        '3600': 'h hr hour hours ч час часа часы часов часах',
        '86400': 'd day days сутки суток сутках день дня дни дней днях',
        '604800': 'wk week weeks неделя неделю недели недель неделях',
    },
    'length': {
        '1/1000': 'mm millimeter millimeters millimetre millimetres мм миллиметр миллиметра миллиметры миллиметров',
        '1/100': 'cm centimeter centimeters centimetre centimetres см сантиметр сантиметра сантиметры сантиметров',
        '1': 'm meter meters metre metres м метр метра метры метров метрах',
        '1000': 'km kilometer kilometers kilometre kilometres км километр километра километры километров километрах',
        '0.0254': 'inch inches дюйм дюйма дюймы дюймов',
        '0.3048': 'ft foot feet фут фута футы футов',
        '1609.344': 'mi mile miles миля мили миль',
    },
    'mass': {
        '1/1000': 'mg milligram milligrams мг миллиграмм миллиграмма миллиграммы миллиграммов',
        '1': 'g gram grams г грамм грамма граммы граммов',
        '1000': 'kg kilogram kilograms кг килограмм килограмма килограммы килограммов',
        '1000000': 'tonne tonnes т тонна тонны тонн',
    },
}
_UNITS = {word: (dimension, Fraction(factor)) for dimension, entries in _MEASURES.items()
          for factor, words in entries.items() for word in words.split()}
_NUMBER = r'([+-]?\d{1,24}(?:[./]\d{1,16})?)'
_NAME = r'([a-zа-яё]{1,24})'
_FORWARD = re.compile(r'(?:(?:convert|переведи|переведите) )?' + _NUMBER + r' *' + _NAME
                      + r' (?:to|in|into|в) ' + _NAME)
_REVERSE = re.compile(r'(?:how many|сколько) ' + _NAME + r' (?:are there |are |содержится )?(?:in|в) '
                      + _NUMBER + r' *' + _NAME)
_TAIL = re.compile(r'[.?]? *(?:return only (?:the |an )?(integer|number)|верни только (целое число|число))\.?$')


def unit_scale(name):
    """Return the dimension and exact multiplier to its reference unit, when known."""
    return _UNITS.get(name)


def measure(text):
    if len(text) > 240 or not any(c.isdecimal() for c in text):
        return None
    text = ' '.join(text.lower().split())
    tail = _TAIL.search(text)
    if tail:
        text = text[:tail.start()]
    text = text.removesuffix('?').removesuffix('.')
    if m := _FORWARD.fullmatch(text):
        number, source, target = m.groups()
    elif m := _REVERSE.fullmatch(text):
        target, number, source = m.groups()
    else:
        return None
    if source not in _UNITS or target not in _UNITS:
        return None
    dimension, unit = _UNITS[source]
    other, requested = _UNITS[target]
    if dimension != other:
        return None
    factor = unit / requested
    result = Fraction(number) * factor
    if tail and (tail[1] == 'integer' or tail[2] == 'целое число') and result.denominator != 1:
        return None
    return Calculation('exact unit conversion', {'dimension': dimension, 'source': source, 'target': target,
                                                  'amount': number, 'multiplier': str(factor)}, str(result))
