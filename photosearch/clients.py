"""HTTP clients for PhotoPrism (read-only), Qdrant, SigLIP and an OpenAI-compatible embeddings API,
plus PhotoPrism's native CLI through `docker exec`.

Errors carry a short, safe message only. Upstream response bodies can contain
paths, metadata or keys and are never included.
"""
from __future__ import annotations

import re
import subprocess
import time
from urllib.parse import quote

import httpx

from .config import CAPTION_DIM, SOURCE, VISUAL_DIM
from .identity import point_id
from .vectors import is_valid_vector


class ServiceError(RuntimeError):
    pass


class Http:
    def __init__(self, timeout, transport=None, sleep=time.sleep):
        self.client = httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False, transport=transport)
        self.sleep = sleep

    def json(self, service, method, url, *, retries=3, **kwargs):
        for attempt in range(retries):
            try:
                response = self.client.request(method, url, **kwargs)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as error:
                code = error.response.status_code
                retry, message = code == 429 or code >= 500, f'{service} HTTP {code}; check access/configuration.'
            except httpx.HTTPError:
                retry, message = True, f'{service} connection failed.'
            except ValueError:
                raise ServiceError(f'{service} returned invalid JSON.') from None
            if not retry or attempt == retries - 1:
                raise ServiceError(message) from None
            self.sleep(2 ** attempt)

    def close(self):
        self.client.close()


class PhotoPrism:
    def __init__(self, settings, http):
        self.s, self.http = settings, http

    def _headers(self):
        if not self.s.photoprism_token:
            raise ServiceError('PhotoPrism access token required (PHOTOPRISM_TOKEN or PHOTOPRISM_TOKEN_FILE).')
        return {'Authorization': 'Bearer ' + self.s.photoprism_token}

    def uids(self):
        """All photo UIDs visible to the token, oldest first, deduplicated."""
        offset, seen = 0, []
        known = set()
        while True:
            # merged=false returns one row per file, so offsets advance predictably.
            rows = self.http.json('PhotoPrism', 'GET', self.s.photoprism_url + '/api/v1/photos', params={
                'count': self.s.photo_page_size, 'offset': offset, 'order': 'added',
                'merged': 'false', 'q': self.s.photo_query}, headers=self._headers())
            if not isinstance(rows, list):
                raise ServiceError('PhotoPrism search did not return a list; check token scope and version.')
            if not rows:
                return seen
            for row in rows:
                uid = row.get('UID') if isinstance(row, dict) else None
                if isinstance(uid, str) and uid and uid not in known:
                    known.add(uid)
                    seen.append(uid)
            offset += len(rows)

    def photo(self, uid):
        detail = self.http.json('PhotoPrism', 'GET',
                                self.s.photoprism_url + '/api/v1/photos/' + quote(uid, safe=''),
                                headers=self._headers())
        if not isinstance(detail, dict) or detail.get('UID') != uid:
            raise ServiceError('PhotoPrism returned a different photo.')
        return detail


class Qdrant:
    def __init__(self, settings, http):
        self.s, self.http = settings, http
        self.base = settings.qdrant_url + '/collections/' + quote(settings.collection, safe='')
        self.headers = {'api-key': settings.qdrant_key} if settings.qdrant_key else {}

    def _call(self, method, suffix='', **kwargs):
        return self.http.json('Qdrant', method, self.base + suffix, headers=self.headers, **kwargs)

    def _write(self, method, suffix, body):
        result = self._call(method, suffix, params={'wait': 'true'}, json=body)
        if result.get('status') != 'ok' or (result.get('result') or {}).get('status') != 'completed':
            raise ServiceError('Qdrant did not acknowledge a completed write.')

    def exists(self):
        result = self.http.json('Qdrant', 'GET', self.s.qdrant_url + '/collections/' +
                                quote(self.s.collection, safe='') + '/exists', headers=self.headers)
        return bool((result.get('result') or {}).get('exists'))

    def schema_problems(self):
        vectors = self._call('GET')['result']['config']['params']['vectors']
        problems = []
        for name, size in (('visual', VISUAL_DIM), ('caption', CAPTION_DIM)):
            spec = vectors.get(name) if isinstance(vectors, dict) else None
            if not spec or spec.get('size') != size or str(spec.get('distance', '')).lower() != 'cosine':
                problems.append(f'{name} must be {size} values with Cosine distance')
        return problems

    def create_collection(self):
        # Two named vectors in separate embedding spaces; one point per photo.
        self._call('PUT', json={'vectors': {
            'visual': {'size': VISUAL_DIM, 'distance': 'Cosine'},
            'caption': {'size': CAPTION_DIM, 'distance': 'Cosine'}}})
        self._call('PUT', '/index', params={'wait': 'true'},
                   json={'field_name': 'source', 'field_schema': 'keyword'})

    def count(self):
        return self._call('POST', '/points/count', json={
            'exact': True, 'filter': {'must': [{'key': 'source', 'match': {'value': SOURCE}}]}})['result']['count']

    def point(self, uid):
        pid = point_id(uid)
        result = self._call('POST', '/points', json={'ids': [pid], 'with_payload': True, 'with_vector': True})
        points = result.get('result')
        if not isinstance(points, list) or len(points) > 1:
            raise ServiceError('Unexpected Qdrant retrieval response.')
        if not points:
            return None
        point = points[0]
        payload = point.get('payload') or {}
        if str(point.get('id')) != pid or payload.get('source') != SOURCE or payload.get('uid') != uid:
            raise ServiceError('Point identity conflict; stop all writers and reconcile.')
        if not isinstance(point.get('vector') or {}, dict):
            raise ServiceError('Expected named vectors in this collection.')
        return point

    def set_vector(self, uid, name, vector, payload, exists):
        if not is_valid_vector(vector, {'visual': VISUAL_DIM, 'caption': CAPTION_DIM}[name]):
            raise ServiceError('Refusing to write an invalid vector.')
        pid = point_id(uid)
        if exists:
            # Updates only this named vector; the other vector and the payload are preserved.
            self._write('PUT', '/points/vectors', {'points': [{'id': pid, 'vector': {name: vector}}]})
        else:
            # Single writer assumed (see worker lock): upsert has no compare-and-create.
            self._write('PUT', '/points', {'points': [{'id': pid, 'vector': {name: vector}, 'payload': payload}]})

    def set_payload(self, uid, payload):
        # Merges the given keys; unknown existing payload keys are kept.
        self._write('POST', '/points/payload', {'points': [point_id(uid)], 'payload': payload})

    def snapshot(self):
        self._call('POST', '/snapshots', params={'wait': 'true'})


class Embedder:
    def __init__(self, settings, http):
        self.s, self.http = settings, http

    def image(self, jpeg_bytes):
        result = self.http.json('SigLIP', 'POST', self.s.siglip_url + '/embed/image',
                                files={'file': ('photo.jpg', jpeg_bytes, 'image/jpeg')})
        vector = result.get('embedding') if isinstance(result, dict) else None
        if not is_valid_vector(vector, VISUAL_DIM):
            raise ServiceError('SigLIP returned an invalid image vector.')
        return vector

    def caption(self, text):
        headers = {'Authorization': 'Bearer ' + self.s.embeddings_key} if self.s.embeddings_key else {}
        # The caption is sent exactly as stored: no prefix, title or labels.
        result = self.http.json('Embeddings', 'POST', self.s.embeddings_url + '/embeddings', headers=headers,
                                json={'model': self.s.embeddings_model, 'input': text})
        try:
            vector = result['data'][0]['embedding']
        except (KeyError, IndexError, TypeError):
            raise ServiceError('Embeddings API returned an invalid response.') from None
        if not is_valid_vector(vector, CAPTION_DIM):
            raise ServiceError('Embeddings API returned an invalid caption vector.')
        return vector


class NativePhotoPrism:
    """PhotoPrism CLI inside its container. Only used when PHOTOPRISM_CONTAINER is set."""

    def __init__(self, settings, run=subprocess.run):
        self.s, self._run = settings, run

    @property
    def enabled(self):
        return bool(self.s.photoprism_container)

    def _exec(self, arguments, timeout):
        try:
            result = self._run(['docker', 'exec', self.s.photoprism_container, 'photoprism', *arguments],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ServiceError('PhotoPrism command timed out; check the container before resuming.') from None
        except OSError:
            raise ServiceError('Cannot run docker exec for the PhotoPrism container.') from None
        if result.returncode:
            raise ServiceError('PhotoPrism command failed; inspect the container logs.')
        return result

    def vision(self, uid, model):
        if model not in ('caption', 'labels') or not re.fullmatch(r'[A-Za-z0-9_-]+', uid):
            raise ServiceError('Invalid native vision selection.')
        arguments = ['vision', 'run', '--models=' + model, '--source=openai', '--count=1']
        if model == 'labels':
            # Indexing usually adds built-in labels already; without --force the
            # labels run would skip nearly every photo.
            arguments.append('--force')
        self._exec([*arguments, 'uid:' + uid], self.s.vision_timeout)

    def index(self):
        # Normal discovery only: no --force/rescan or cleanup flags.
        self._exec(['index'], 6 * 3600)

    def backup_database(self):
        self._exec(['backup', '-i'], 3600)
