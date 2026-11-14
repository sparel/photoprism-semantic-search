import pytest

from photosearch.config import Settings
from photosearch.web.app import UpstreamError, fuse


def point(pid, score=0.5, source='photoprism', **payload):
    return {'id': pid, 'score': score,
            'payload': {'source': source, 'uid': f'pq{pid:014d}', 'filename': f'IMG_{pid}.jpg', **payload}}


def test_rrf_adds_one_over_sixty_plus_rank():
    visual = [point(1, 0.30), point(2, 0.20)]
    caption = [point(2, 0.80), point(3, 0.70)]
    rows = fuse(Settings(), {'visual': visual, 'caption': caption}, 10, 'hybrid')
    assert [row['id'] for row in rows] == ['2', '1', '3']
    assert rows[0]['score'] == pytest.approx(1 / 62 + 1 / 61)
    assert rows[1]['score'] == pytest.approx(1 / 61)
    assert rows[0]['scores'] == {'visual': 0.20, 'caption': 0.80}


def test_rrf_ignores_raw_score_scales():
    # A huge cosine on one side must not dominate: only ranks count.
    a, b = point(1, 0.99), point(2, 0.01)
    rows = fuse(Settings(), {'visual': [a, b], 'caption': [dict(b, score=0.9), dict(a, score=0.001)]}, 10, 'hybrid')
    assert rows[0]['score'] == rows[1]['score'] == pytest.approx(1 / 61 + 1 / 62)
    assert [row['id'] for row in rows] == ['1', '2']  # deterministic tie-break by id


def test_single_mode_orders_by_its_own_cosine():
    rows = fuse(Settings(), {'visual': [point(1, 0.11), point(2, 0.25)]}, 10, 'visual')
    assert [row['id'] for row in rows] == ['2', '1']
    assert rows[0]['score'] == 0.25


def test_non_photo_points_and_duplicates_are_skipped():
    ranking = [point(9, source='diagnostic'), point(1), point(1), point(2)]
    rows = fuse(Settings(), {'visual': ranking}, 10, 'hybrid')
    assert [row['id'] for row in rows] == ['1', '2']
    assert rows[0]['score'] == pytest.approx(1 / 62)  # the diagnostic point still occupied rank 1


def test_limit_applies_after_fusion():
    visual = [point(i) for i in range(1, 30)]
    assert len(fuse(Settings(), {'visual': visual, 'caption': visual}, 5, 'hybrid')) == 5


@pytest.mark.parametrize('score', [float('nan'), float('inf'), None, True, 'high'])
def test_invalid_scores_raise(score):
    with pytest.raises(UpstreamError):
        fuse(Settings(), {'visual': [point(1, score)]}, 10, 'hybrid')


def test_public_fields_are_allowlisted():
    raw = point(1, folder='/mnt/secret/Trip 2019', filename='/mnt/secret/Trip 2019/IMG_1.jpg',
                image={'root': 'originals', 'name': 'Trip 2019/IMG_1.jpg'}, api_key='x')
    row = fuse(Settings(), {'visual': [raw]}, 10, 'visual')[0]
    assert set(row) == {'id', 'uid', 'title', 'caption', 'filename', 'folder', 'score', 'scores',
                        'thumbnail', 'photoprism_url'}
    assert row['filename'] == 'IMG_1.jpg' and row['folder'] == 'Trip 2019'
    assert row['thumbnail'] == '/api/thumbnail/1'
    assert row['photoprism_url'].endswith('/library/browse?q=uid%3Apq00000000000001')
