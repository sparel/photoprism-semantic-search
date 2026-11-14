"""Read-only semantic photo search. It never writes to Qdrant, PhotoPrism or the photo mounts."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from io import BytesIO
import ipaddress
import math
from pathlib import Path, PurePosixPath
import re
import time
from typing import Literal
from urllib.parse import quote, urlencode, urlsplit
from uuid import UUID
import warnings

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..config import CAPTION_DIM, SOURCE, VISUAL_DIM, Settings
from ..media import confine, safe_relative
from ..vectors import InvalidVector, normalized

STATIC = Path(__file__).parent / 'static'
PHOTO_FILTER = {'must': [{'key': 'source', 'match': {'value': SOURCE}}]}
JPEG = {'.jpg', '.jpeg'}
RRF_K = 60
THUMBNAIL_EDGE = 640
Image.MAX_IMAGE_PIXELS = 60_000_000


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    query: str = Field(min_length=1, max_length=1000)
    mode: Literal['visual', 'caption', 'hybrid'] = 'hybrid'
    limit: int = Field(default=24, ge=1, le=60)

    @field_validator('query')
    @classmethod
    def trim_query(cls, value):
        value = value.strip()
        if not value:
            raise ValueError('Describe the photo you want to find.')
        return value


class UpstreamError(Exception):
    """Carries a safe service message only, never an upstream response body or key."""


def query_vector(value, dimension):
    try:
        return normalized(value, dimension)
    except InvalidVector as error:
        raise UpstreamError(str(error)) from None


def text(payload, *keys, maximum=4000):
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:maximum]
    return ''


def parse_point_id(value):
    value = str(value)
    if value.isascii() and value.isdigit() and len(value) <= 20 and int(value) <= 2**64 - 1:
        return int(value)
    try:
        return str(UUID(value))
    except ValueError:
        raise HTTPException(404, 'Photo not found.') from None


def photo_link(settings, payload):
    uid = text(payload, 'uid', maximum=100)
    if re.fullmatch(r'[A-Za-z0-9_-]{6,100}', uid):
        # PhotoPrism's documented uid: search filter; the browser uses its own PhotoPrism login.
        return settings.photoprism_public_url + '/library/browse?' + urlencode({'q': 'uid:' + uid})
    return None


def public_photo(settings, point, score, scores):
    """Allowlisted display fields only; never the raw payload or a server path."""
    p = point.get('payload') or {}
    filename = PurePosixPath(text(p, 'filename', maximum=1000).replace('\\', '/')).name
    folder = text(p, 'folder', maximum=1000).replace('\\', '/')
    if safe_relative(folder) is None:
        folder = PurePosixPath(folder).name
    return {
        'id': str(point['id']), 'uid': text(p, 'uid', maximum=100),
        'title': text(p, 'title', maximum=300), 'caption': text(p, 'caption'),
        'filename': filename, 'folder': folder, 'score': score, 'scores': scores,
        'thumbnail': '/api/thumbnail/' + quote(str(point['id']), safe=''),
        'photoprism_url': photo_link(settings, p),
    }


def fuse(settings, rankings, limit, mode):
    """Reciprocal rank fusion: each ranking adds 1 / (60 + rank), ranks start at 1.

    Raw cosine scores from two unrelated models are on different scales and are
    never added together. They are returned per mode for display only.
    """
    rows = {}
    for name, points in rankings.items():
        seen = set()
        for rank, point in enumerate(points, 1):
            if (point.get('payload') or {}).get('source') != SOURCE:
                continue
            pid = str(point['id'])
            if pid in seen:
                continue
            seen.add(pid)
            raw = point.get('score')
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                raise UpstreamError('Qdrant returned an invalid score.')
            row = rows.setdefault(pid, {'point': point, 'rrf': 0.0, 'scores': {}})
            row['rrf'] += 1 / (RRF_K + rank)
            row['scores'][name] = float(raw)

    def score(row):
        return row['rrf'] if mode == 'hybrid' else row['scores'][mode]

    ordered = sorted(rows.values(), key=lambda row: (-score(row), str(row['point']['id'])))[:limit]
    return [public_photo(settings, row['point'], score(row), row['scores']) for row in ordered]


def image_candidates(settings, payload):
    """JPEG paths for a payload, confined to the two read-only roots."""
    roots = {'sidecar': settings.sidecar_root, 'originals': settings.originals_root}
    found = []
    image = payload.get('image')
    if isinstance(image, dict) and image.get('root') in roots:
        found.append(confine(roots[image['root']], image.get('name')))
    folder, filename = text(payload, 'folder', maximum=2000), text(payload, 'filename', maximum=2000)
    if filename and '/' not in filename.replace('\\', '/'):
        relative = f"{folder.rstrip('/')}/{filename}" if folder else filename
        found.extend(confine(root, relative) for root in roots.values())
    unique = []
    for path in found:
        if path is not None and path.suffix.lower() in JPEG and path not in unique:
            unique.append(path)
    return unique


def render_thumbnail(settings, payload):
    for path in image_candidates(settings, payload):
        try:
            if not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(path) as image:
                    if image.format != 'JPEG':
                        continue
                    image.draft('RGB', (THUMBNAIL_EDGE, THUMBNAIL_EDGE))
                    image = ImageOps.exif_transpose(image)
                    image.thumbnail((THUMBNAIL_EDGE, THUMBNAIL_EDGE), Image.Resampling.LANCZOS)
                    output = BytesIO()
                    # New JPEG without the original EXIF block (no GPS, camera serials, ...).
                    image.convert('RGB').save(output, 'JPEG', quality=82)
                    return output.getvalue()
        except (OSError, ValueError, UnidentifiedImageError,
                Image.DecompressionBombError, Image.DecompressionBombWarning):
            continue
    return None


class Backend:
    def __init__(self, settings, client):
        self.s, self.client = settings, client
        self.base = settings.qdrant_url + '/collections/' + quote(settings.collection, safe='')
        self.qheaders = {'api-key': settings.qdrant_key} if settings.qdrant_key else {}

    async def request(self, service, method, url, **kwargs):
        try:
            response = await self.client.request(method, url, **kwargs)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError):
            # Upstream text may contain secrets, paths or a traceback. Never relay it.
            raise UpstreamError(service + ' is unavailable or returned an invalid response.') from None

    async def ranking(self, mode, query, limit):
        if mode == 'visual':
            data = await self.request('SigLIP', 'POST', self.s.siglip_url + '/embed/text', json={'text': query})
            vector = query_vector(data.get('embedding') if isinstance(data, dict) else None, VISUAL_DIM)
        else:
            headers = {'Authorization': 'Bearer ' + self.s.embeddings_key} if self.s.embeddings_key else {}
            data = await self.request('Embeddings', 'POST', self.s.embeddings_url + '/embeddings',
                                      headers=headers, json={'model': self.s.embeddings_model, 'input': query})
            try:
                raw = data['data'][0]['embedding']
            except (KeyError, TypeError, IndexError):
                raise UpstreamError('Embeddings API returned an invalid response.') from None
            vector = query_vector(raw, CAPTION_DIM)
        result = await self.request('Qdrant', 'POST', self.base + '/points/query', headers=self.qheaders, json={
            'query': vector, 'using': mode, 'limit': limit, 'filter': PHOTO_FILTER,
            'with_payload': True, 'with_vector': False})
        try:
            points = result['result']['points']
            if not isinstance(points, list):
                raise TypeError
            return points
        except (KeyError, TypeError):
            raise UpstreamError('Qdrant returned an invalid search response.') from None

    async def payload(self, pid):
        result = await self.request('Qdrant', 'POST', self.base + '/points', headers=self.qheaders,
                                    json={'ids': [pid], 'with_payload': True, 'with_vector': False})
        points = result.get('result') or []
        if not points or (points[0].get('payload') or {}).get('source') != SOURCE:
            raise HTTPException(404, 'Photo not found.')
        return points[0]['payload']


def create_app(settings=None, client=None):
    settings = settings or Settings.from_env()
    networks = [ipaddress.ip_network(n) for n in settings.allowed_networks]
    for url in (settings.qdrant_url, settings.siglip_url, settings.embeddings_url, settings.photoprism_public_url):
        parsed = urlsplit(url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError('Configure HTTP(S) service URLs without embedded credentials.')

    @asynccontextmanager
    async def lifespan(application):
        if client is not None:
            application.state.backend = Backend(settings, client)
            yield
        else:
            async with httpx.AsyncClient(timeout=settings.timeout, trust_env=False, follow_redirects=False,
                                         limits=httpx.Limits(max_connections=16)) as upstream:
                application.state.backend = Backend(settings, upstream)
                yield

    application = FastAPI(title='Photo search', lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))
    search_slots, thumb_slots = asyncio.Semaphore(2), asyncio.Semaphore(2)
    cache = OrderedDict()

    @application.middleware('http')
    async def access_and_headers(request: Request, call_next):
        # Simple network boundary. This app does NOT apply PhotoPrism's per-user permissions.
        try:
            peer = ipaddress.ip_address(request.client.host)
            if isinstance(peer, ipaddress.IPv6Address) and peer.ipv4_mapped:
                peer = peer.ipv4_mapped
            allowed = any(peer in network for network in networks)
        except (ValueError, AttributeError):
            allowed = False
        if not allowed:
            response = JSONResponse({'detail': 'Access from this network is not allowed.'}, status_code=403)
        elif request.method == 'POST' and (
                request.headers.get('sec-fetch-site') == 'cross-site' or
                (request.headers.get('origin') and request.headers['origin'] != str(request.base_url).rstrip('/'))):
            response = JSONResponse({'detail': 'Same-origin requests only.'}, status_code=403)
        else:
            if request.method == 'POST':
                body = bytearray()
                async for chunk in request.stream():
                    body.extend(chunk)
                    if len(body) > 8192:
                        return JSONResponse({'detail': 'Request too large.'}, status_code=413)
                request._body = bytes(body)
            response = await call_next(request)
        response.headers.update({
            'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
            'Referrer-Policy': 'no-referrer', 'X-Frame-Options': 'DENY',
            'Cross-Origin-Resource-Policy': 'same-origin',
            'Content-Security-Policy': "default-src 'self'; img-src 'self'; style-src 'self'; script-src 'self'; "
                                       "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
                                       "form-action 'self'",
        })
        return response

    @application.exception_handler(UpstreamError)
    async def upstream_error(request, exc):
        return JSONResponse({'detail': str(exc)}, status_code=502)

    @application.get('/healthz')
    async def health():
        return {'status': 'ok'}  # liveness only; /api/status checks the index

    @application.get('/api/status')
    async def status(request: Request):
        backend = request.app.state.backend
        result = await backend.request('Qdrant', 'GET', backend.base, headers=backend.qheaders)
        try:
            vectors = result['result']['config']['params']['vectors']
            valid = all(vectors[name]['size'] == size and vectors[name]['distance'].lower() == 'cosine'
                        for name, size in (('visual', VISUAL_DIM), ('caption', CAPTION_DIM)))
        except (KeyError, TypeError, AttributeError):
            valid = False
        if not valid:
            raise UpstreamError('Collection must contain visual 768 and caption 1024 Cosine vectors.')
        count = await backend.request('Qdrant', 'POST', backend.base + '/points/count', headers=backend.qheaders,
                                      json={'exact': True, 'filter': PHOTO_FILTER})
        return {'status': 'ok', 'photos': count['result']['count']}

    @application.post('/api/search')
    async def search(body: SearchRequest, request: Request):
        if search_slots.locked():
            raise HTTPException(429, 'Two searches are already running. Try again shortly.')
        async with search_slots:
            started = time.monotonic()
            modes = ['visual', 'caption'] if body.mode == 'hybrid' else [body.mode]
            candidates = max(60, body.limit * 3) if body.mode == 'hybrid' else body.limit
            results = await asyncio.gather(*(request.app.state.backend.ranking(name, body.query, candidates)
                                             for name in modes), return_exceptions=True)
            for result in results:
                # Hybrid fails explicitly if either side fails; it never silently changes mode.
                if isinstance(result, UpstreamError):
                    raise result
                if isinstance(result, BaseException):
                    raise UpstreamError('Search returned an invalid upstream response.')
            photos = fuse(settings, dict(zip(modes, results)), body.limit, body.mode)
            return {'mode': body.mode, 'score_type': 'rrf' if body.mode == 'hybrid' else 'cosine',
                    'elapsed_ms': round((time.monotonic() - started) * 1000), 'results': photos}

    @application.get('/api/thumbnail/{pid}')
    async def thumbnail(pid: str, request: Request):
        pid = parse_point_id(pid)  # browser URLs carry point IDs, never paths
        cached = cache.get(str(pid))
        if cached and cached[0] > time.monotonic():
            cache.move_to_end(str(pid))
            return Response(cached[1], media_type='image/jpeg')
        async with thumb_slots:
            payload = await request.app.state.backend.payload(pid)
            data = await run_in_threadpool(render_thumbnail, settings, payload)
            if data is None:
                return FileResponse(STATIC / 'unavailable.svg', media_type='image/svg+xml')
            cache[str(pid)] = (time.monotonic() + 300, data)
            cache.move_to_end(str(pid))
            while len(cache) > 64:
                cache.popitem(last=False)
            return Response(data, media_type='image/jpeg')

    @application.get('/')
    async def index():
        return FileResponse(STATIC / 'index.html')

    application.mount('/static', StaticFiles(directory=STATIC), name='static')
    return application


def app():
    """ASGI factory: `uvicorn --factory photosearch.web.app:app`."""
    return create_app()
