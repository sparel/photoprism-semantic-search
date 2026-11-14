import math
import uuid

import pytest

from photosearch.identity import point_id, point_id_matches
from photosearch.vectors import InvalidVector, is_valid_vector, normalized


@pytest.mark.parametrize('value', [
    None, 'abc', [], [1.0] * 767, [1.0] * 769, [0.0] * 768,
    [float('nan')] + [1.0] * 767, [float('inf')] + [1.0] * 767,
    [True] * 768, ['1'] * 768,
])
def test_invalid_vectors_rejected(value):
    assert not is_valid_vector(value, 768)
    with pytest.raises(InvalidVector):
        normalized(value, 768)


def test_valid_vector_is_unit_length():
    vector = normalized([3, 4] + [0] * 766, 768)
    assert math.isclose(sum(x * x for x in vector), 1.0)
    assert vector[:2] == [0.6, 0.8]


def test_point_id_is_uuid5_of_prefixed_uid():
    uid = 'pqexample0000001'
    assert point_id(uid) == str(uuid.uuid5(uuid.NAMESPACE_URL, 'photoprism:' + uid))
    assert point_id(uid) == point_id(uid)  # stable across runs
    assert point_id_matches(uid, point_id(uid).upper())


def test_point_id_preserves_uid_exactly():
    assert point_id('ABC123') != point_id('abc123')
    assert point_id(' abc123') != point_id('abc123')


@pytest.mark.parametrize('uid', ['', None, 42])
def test_point_id_requires_uid(uid):
    with pytest.raises(ValueError):
        point_id(uid)
