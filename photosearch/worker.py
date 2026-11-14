"""Resumable enrichment worker. Plans by default; writes only with apply=True.

Per photo, in order:

  caption         fill a missing caption with PhotoPrism's native vision model (optional)
  labels          run the native labels model once per image + labels revision (optional)
  visual          SigLIP image embedding  -> Qdrant named vector `visual`
  caption-vector  BGE-M3 caption embedding -> Qdrant named vector `caption`
  payload         display metadata (uid, title, caption, folder, image, labels)

Each stage is keyed by a fingerprint of its input and model revision. Completed,
unchanged stages cost nothing on the next run; a crash resumes where it stopped.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from .clients import ServiceError
from .config import CAPTION_DIM, SOURCE, VISUAL_DIM
from .identity import digest
from .media import MediaError, read_jpeg, select_embedding_jpeg
from .state import Manifest, utc_now, worker_lock
from .vectors import is_valid_vector

STAGES = ('caption', 'labels', 'visual', 'caption-vector', 'payload')
MODEL_LABEL_SOURCES = ('openai', 'vision', 'ollama')
PROTECTED_LABEL_SOURCES = ('manual', 'batch')
MAX_CONSECUTIVE_FAILURES = 3


def caption_text(detail):
    for key in ('Caption', 'Description'):  # older PhotoPrism versions use Description
        value = detail.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ''


def accepted_labels(detail):
    labels = detail.get('Labels')
    if not isinstance(labels, list):
        return []
    # Uncertainty 100 means the user rejected the label.
    return [label for label in labels if isinstance(label, dict) and label.get('Uncertainty', 0) < 100]


def has_model_labels(detail):
    return any(label.get('LabelSrc') in MODEL_LABEL_SOURCES for label in accepted_labels(detail))


def labels_protected(detail):
    """Manual, batch-edited or rejected labels: never run the model over them automatically."""
    labels = detail.get('Labels')
    if not isinstance(labels, list):
        return True  # unknown API shape: do not guess
    return any(isinstance(label, dict) and (label.get('LabelSrc') in PROTECTED_LABEL_SOURCES or
                                            label.get('Uncertainty', 0) >= 100) for label in labels)


def caption_protected(detail):
    return detail.get('CaptionSrc', detail.get('DescriptionSrc', '')) in PROTECTED_LABEL_SOURCES


def photo_payload(detail, image, previous=None):
    previous = previous or {}
    payload = {
        'source': SOURCE, 'uid': detail['UID'],
        'title': detail.get('Title') or '', 'caption': caption_text(detail),
        'folder': detail.get('Path') or '',
    }
    if image is not None:
        payload['filename'] = Path(image.name).name
        payload['image'] = {'root': image.root, 'name': image.name}
    else:
        for key in ('filename', 'image'):
            if key in previous:
                payload[key] = previous[key]
    payload['labels'] = [{
        'name': (label.get('Label') or {}).get('Name') or label.get('Name') or '',
        'source': label.get('LabelSrc', ''),
        'confidence': 100 - label.get('Uncertainty', 0),
        'topicality': label.get('Topicality', 0),
    } for label in accepted_labels(detail)]
    payload['labels'] = [label for label in payload['labels'] if label['name']]
    return payload


class Worker:
    def __init__(self, settings, photoprism, qdrant, embedder, native, progress=print):
        self.s, self.pp, self.qd, self.emb, self.native = settings, photoprism, qdrant, embedder, native
        self.progress = progress
        self.state_dir = Path(settings.state_dir)
        self.dataset = digest([settings.photoprism_url, settings.qdrant_url, settings.collection])

    def run(self, *, apply=False, limit=10000, uids=(), stages=STAGES):
        if not stages or any(stage not in STAGES for stage in stages) or limit < 1:
            raise ValueError('Select valid stages and a positive photo budget.')
        counts = Counter()
        report = {'started_at': utc_now(), 'mode': 'apply' if apply else 'plan', 'limit': limit,
                  'stages': [stage for stage in STAGES if stage in stages], 'completed': False}
        with worker_lock(self.state_dir / 'worker.lock'):
            state = Manifest(self.state_dir / 'worker.sqlite3', self.dataset)
            try:
                problems = self.qd.schema_problems()
                if problems:
                    raise ServiceError('Collection schema mismatch: ' + '; '.join(problems))
                selected = list(dict.fromkeys(uids)) or self.pp.uids()
                budget = failures = 0
                for index, uid in enumerate(selected, 1):
                    if budget >= limit:
                        counts['deferred_by_limit'] = len(selected) - index + 1
                        break
                    touched, failures = self._photo(uid, state, apply, stages, counts, failures)
                    counts['inspected'] += 1
                    budget += int(touched)
                    if index % 100 == 0:
                        self.progress(f'Inspected {index}/{len(selected)} photos; {budget} with work.')
                report['completed'] = True
            finally:
                report['manifest'] = state.summary()
                state.close()
        report['counts'] = dict(counts)
        report['finished_at'] = utc_now()
        output = self.state_dir / 'last-run.json'
        output.with_suffix('.tmp').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        output.with_suffix('.tmp').replace(output)
        return report

    def _photo(self, uid, state, apply, stages, counts, failures):
        detail = self.pp.photo(uid)
        image = select_embedding_jpeg(self.s, detail.get('Files') or [])
        point = self.qd.point(uid)
        touched = False
        for stage in STAGES:
            if stage not in stages:
                continue
            plan = self._plan(stage, uid, detail, image, point, state)
            if plan[0] != 'work':
                counts[f'{stage}:{plan[1]}'] += 1
                if apply and plan[0] == 'adopt':
                    state.put(uid, stage, plan[2], 'complete', origin='adopted')
                continue
            key = plan[2]
            touched = True
            counts[f'{stage}:planned'] += 1
            if not apply:
                continue
            old = state.get(uid, stage)
            # Reuse a vector generated by an interrupted or failed earlier attempt.
            cached = old['data'] if old and old['input_key'] == key and old['data'] is not None else None
            state.put(uid, stage, key, 'running', data=cached, attempt=True)
            try:
                status = self._execute(stage, uid, detail, image, point, state, cached, key)
                if stage in ('caption', 'labels'):
                    detail = self.pp.photo(uid)  # later stages see the new caption/labels
                    if stage == 'caption' and not caption_text(detail):
                        raise ServiceError('Native caption run left the caption empty.')
                    if stage == 'labels' and not has_model_labels(detail):
                        # A completed run without model labels: record for review,
                        # do not call the model again until the input or revision changes.
                        status = 'review'
                point = self.qd.point(uid)
                state.put(uid, stage, key, status)
                counts[f'{stage}:{"completed" if status == "complete" else status}'] += 1
                failures = 0
            except (ServiceError, MediaError, OSError) as error:
                previous = state.get(uid, stage)
                state.put(uid, stage, key, 'failed', data=(previous or {}).get('data'), note=str(error)[:300])
                counts[f'{stage}:failed'] += 1
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise ServiceError(f'{failures} consecutive failures; stopped with progress saved. '
                                       f'Last: {error}') from None
        return touched, failures

    def _plan(self, stage, uid, detail, image, point, state):
        """Return ('skip', reason, key) | ('adopt', reason, key) | ('work', '', key)."""
        vectors = (point or {}).get('vector') or {}
        stored = (point or {}).get('payload') or {}
        text = caption_text(detail)
        old = state.get(uid, stage)
        if stage == 'caption':
            key = digest([uid, 'fill-missing-caption'])
            if text:
                return 'skip', 'existing', key
            if not self.native.enabled:
                return 'skip', 'native_disabled', key
            if caption_protected(detail):
                return 'skip', 'protected', key
        elif stage == 'labels':
            if image is None:
                return 'skip', 'no_jpeg', None
            key = digest([image.file_hash, self.s.labels_revision])
            if not self.native.enabled:
                return 'skip', 'native_disabled', key
            if labels_protected(detail):
                return 'skip', 'protected', key
            if old and old['input_key'] == key and old['status'] in ('complete', 'review'):
                return 'skip', 'unchanged' if old['status'] == 'complete' else 'review', key
            if old is None and has_model_labels(detail):
                return 'adopt', 'adopted', key
        elif stage in ('visual', 'caption-vector'):
            name, dim = ('visual', VISUAL_DIM) if stage == 'visual' else ('caption', CAPTION_DIM)
            if stage == 'visual' and image is None:
                return 'skip', 'no_jpeg', None
            if stage == 'caption-vector' and not text:
                return 'skip', 'no_caption', None
            source = image.file_hash if stage == 'visual' else text
            revision = self.s.visual_revision if stage == 'visual' else self.s.caption_revision
            key = digest([source, revision])
            valid = is_valid_vector(vectors.get(name), dim)
            if valid and old and old['input_key'] == key and old['status'] == 'complete':
                return 'skip', 'unchanged', key
            # First encounter with an existing vector (e.g. state was lost): adopt it
            # instead of paying for inference again. A later input change regenerates.
            if valid and old is None and (stage == 'visual' or str(stored.get('caption') or '').strip() == text):
                return 'adopt', 'adopted', key
        else:
            if point is None:
                return 'skip', 'no_point', None
            desired = self._payload(uid, detail, image, stored, state)
            key = digest(desired)
            if all(stored.get(k) == v for k, v in desired.items()):
                return 'skip', 'unchanged', key
        return 'work', '', key

    def _payload(self, uid, detail, image, stored, state):
        desired = photo_payload(detail, image, stored)
        # Keep the payload caption in step with the caption vector actually stored.
        binding = state.get(uid, 'caption-vector')
        if not binding or binding['status'] != 'complete' or \
                binding['input_key'] != digest([desired['caption'], self.s.caption_revision]):
            desired['caption'] = stored.get('caption', '')
        return desired

    def _execute(self, stage, uid, detail, image, point, state, cached, key):
        if stage in ('caption', 'labels'):
            self.native.vision(uid, stage)
            return 'complete'
        if stage == 'payload':
            self.qd.set_payload(uid, self._payload(uid, detail, image, (point or {}).get('payload') or {}, state))
            return 'complete'
        name = 'visual' if stage == 'visual' else 'caption'
        vector = cached
        if vector is None:
            vector = self.emb.image(read_jpeg(image.path)) if stage == 'visual' else \
                self.emb.caption(caption_text(detail))
            state.put(uid, stage, key, 'generated', data=vector)
        payload = photo_payload(detail, image)
        if name == 'caption':
            payload['caption'] = caption_text(detail)
        else:
            payload['caption'] = ''  # set later by the payload stage, once its vector exists
        self.qd.set_vector(uid, name, vector, payload, exists=point is not None)
        return 'complete'
