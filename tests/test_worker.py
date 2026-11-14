"""Worker behaviour against in-memory fakes: resume, skip unchanged, adopt, regenerate."""
from dataclasses import replace

import pytest

from photosearch.clients import ServiceError
from photosearch.identity import point_id
from photosearch.worker import Worker
from conftest import jpeg_bytes

UID = 'pqtest0000000001'


class FakePhotoPrism:
    def __init__(self, details):
        self.details = details

    def uids(self):
        return list(self.details)

    def photo(self, uid):
        return dict(self.details[uid])


class FakeQdrant:
    def __init__(self):
        self.points, self.writes = {}, []

    def schema_problems(self):
        return []

    def point(self, uid):
        point = self.points.get(point_id(uid))
        return None if point is None else {'id': point_id(uid), 'vector': dict(point['vector']),
                                           'payload': dict(point['payload'])}

    def set_vector(self, uid, name, vector, payload, exists):
        self.writes.append(('vector', name))
        assert exists == (point_id(uid) in self.points)
        point = self.points.setdefault(point_id(uid), {'vector': {}, 'payload': dict(payload)})
        point['vector'][name] = vector

    def set_payload(self, uid, payload):
        self.writes.append(('payload',))
        self.points[point_id(uid)]['payload'].update(payload)


class FakeEmbedder:
    def __init__(self, fail_images=0):
        self.calls, self.fail_images = [], fail_images

    def image(self, data):
        self.calls.append('image')
        if self.fail_images:
            self.fail_images -= 1
            raise ServiceError('SigLIP connection failed.')
        return [0.5] * 768

    def caption(self, text):
        self.calls.append('caption:' + text)
        return [0.25] * 1024


class FakeNative:
    def __init__(self, enabled=False, photoprism=None):
        self.enabled, self.pp, self.calls = enabled, photoprism, []

    def vision(self, uid, model):
        self.calls.append(model)
        if model == 'labels':
            self.pp.details[uid]['Labels'] = [{'LabelSrc': 'openai', 'Uncertainty': 10, 'Topicality': 80,
                                               'Label': {'Name': 'Waterfall'}}]


def make(library, *, caption='A waterfall between green mountains.', native=False, fail_images=0):
    (library.originals_root / 'Trip').mkdir(exist_ok=True)
    (library.originals_root / 'Trip/IMG_1.jpg').write_bytes(jpeg_bytes((64, 48)))
    detail = {'UID': UID, 'Title': 'Waterfall', 'Caption': caption, 'CaptionSrc': 'openai', 'Path': 'Trip',
              'Labels': [{'LabelSrc': 'image', 'Uncertainty': 30, 'Label': {'Name': 'Water'}}],
              'Files': [{'Root': '/', 'Name': 'Trip/IMG_1.jpg', 'FileType': 'jpg', 'Hash': 'abc'}]}
    pp, qd, emb = FakePhotoPrism({UID: detail}), FakeQdrant(), FakeEmbedder(fail_images)
    worker = Worker(library, pp, qd, emb, FakeNative(native, pp), progress=lambda _: None)
    return worker, pp, qd, emb


def test_plan_mode_writes_nothing(library):
    worker, _, qd, emb = make(library)
    report = worker.run()
    assert report['counts']['visual:planned'] == 1 and report['counts']['caption-vector:planned'] == 1
    assert qd.writes == [] and emb.calls == []


def test_apply_then_rerun_is_free(library):
    worker, _, qd, emb = make(library)
    report = worker.run(apply=True)
    assert report['counts']['visual:completed'] == 1
    assert report['counts']['caption-vector:completed'] == 1
    assert report['counts']['payload:completed'] == 1
    point = qd.points[point_id(UID)]
    assert set(point['vector']) == {'visual', 'caption'}
    assert point['payload']['caption'] == 'A waterfall between green mountains.'
    assert point['payload']['image'] == {'root': 'originals', 'name': 'Trip/IMG_1.jpg'}
    assert point['payload']['source'] == 'photoprism' and point['payload']['uid'] == UID

    emb.calls.clear()
    qd.writes.clear()
    report = worker.run(apply=True)
    assert emb.calls == [] and qd.writes == []
    assert report['counts']['visual:unchanged'] == 1 and report['counts']['caption-vector:unchanged'] == 1


def test_caption_edit_regenerates_only_the_caption_vector(library):
    worker, pp, qd, emb = make(library)
    worker.run(apply=True)
    emb.calls.clear()
    pp.details[UID]['Caption'] = 'A tall waterfall in Trip.'
    worker.run(apply=True)
    assert emb.calls == ['caption:A tall waterfall in Trip.']
    assert qd.points[point_id(UID)]['payload']['caption'] == 'A tall waterfall in Trip.'


def test_revision_bump_regenerates_visual(library):
    worker, pp, qd, emb = make(library)
    worker.run(apply=True)
    emb.calls.clear()
    worker.s = replace(worker.s, visual_revision='siglip/v2')
    worker.run(apply=True)
    assert emb.calls == ['image']


def test_failure_is_recorded_and_retried_next_run(library):
    worker, _, qd, emb = make(library, fail_images=1)
    report = worker.run(apply=True)
    assert report['counts']['visual:failed'] == 1
    assert report['counts']['caption-vector:completed'] == 1
    report = worker.run(apply=True)
    assert report['counts']['visual:completed'] == 1
    assert emb.calls.count('image') == 2


def test_existing_vectors_are_adopted_without_inference(library):
    worker, _, qd, emb = make(library)
    qd.points[point_id(UID)] = {'vector': {'visual': [0.1] * 768, 'caption': [0.1] * 1024},
                                'payload': {'source': 'photoprism', 'uid': UID,
                                            'caption': 'A waterfall between green mountains.'}}
    report = worker.run(apply=True)
    assert emb.calls == []
    assert report['counts']['visual:adopted'] == 1 and report['counts']['caption-vector:adopted'] == 1


def test_native_labels_run_once_per_image(library):
    worker, pp, qd, emb = make(library, native=True)
    report = worker.run(apply=True)
    assert worker.native.calls == ['labels']  # caption already present: no caption run
    assert report['counts']['labels:completed'] == 1
    assert qd.points[point_id(UID)]['payload']['labels'][-1]['name'] == 'Waterfall'
    worker.run(apply=True)
    assert worker.native.calls == ['labels']


def test_manual_labels_are_never_overwritten(library):
    worker, pp, qd, emb = make(library, native=True)
    pp.details[UID]['Labels'].append({'LabelSrc': 'manual', 'Uncertainty': 0, 'Label': {'Name': 'Mum'}})
    report = worker.run(apply=True)
    assert worker.native.calls == [] and report['counts']['labels:protected'] == 1


def test_three_consecutive_failures_stop_the_run(library):
    worker, pp, qd, emb = make(library, fail_images=99)
    for n in range(2, 5):
        pp.details[f'pqtest000000000{n}'] = dict(pp.details[UID], UID=f'pqtest000000000{n}')
    with pytest.raises(ServiceError, match='consecutive'):
        worker.run(apply=True, stages=('visual',))
    assert emb.calls.count('image') == 3


def test_limit_counts_photos_with_work(library):
    worker, pp, qd, emb = make(library)
    for n in range(2, 6):
        pp.details[f'pqtest000000000{n}'] = dict(pp.details[UID], UID=f'pqtest000000000{n}')
    report = worker.run(apply=True, limit=2)
    assert report['counts']['deferred_by_limit'] == 3
    assert len(qd.points) == 2
