import asyncio
from dataclasses import replace
import json

import httpx
import pytest

from photosearch.config import Settings
from photosearch.web.app import create_app

SETTINGS = replace(Settings(), qdrant_url='http://qdrant:6333', siglip_url='http://siglip:8083',
                   embeddings_url='http://embed:8080/v1', embeddings_key='test-key',
                   photoprism_public_url='http://photos.local:2342')


def upstream(calls, *, fail=None, vector_size=None):
    def handler(request):
        url = str(request.url)
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, url, body, dict(request.headers)))
        if fail and fail in url:
            return httpx.Response(500, text='Traceback ... secret-key-123 /srv/private/path')
        if url == 'http://siglip:8083/embed/text':
            return httpx.Response(200, json={'embedding': [0.1] * (vector_size or 768)})
        if url == 'http://embed:8080/v1/embeddings':
            return httpx.Response(200, json={'data': [{'embedding': [0.2] * 1024}]})
        if url.endswith('/points/query'):
            using = body['using']
            ids = [1, 2] if using == 'visual' else [2, 3]
            return httpx.Response(200, json={'result': {'points': [
                {'id': i, 'score': 0.5 - i / 10, 'payload': {'source': 'photoprism', 'uid': f'pquid0000{i}',
                                                             'title': f'Photo {i}'}} for i in ids]}})
        if url == 'http://qdrant:6333/collections/photoprism_photos':
            return httpx.Response(200, json={'result': {'config': {'params': {'vectors': {
                'visual': {'size': 768, 'distance': 'Cosine'}, 'caption': {'size': 1024, 'distance': 'Cosine'}}}}}})
        if url.endswith('/points/count'):
            return httpx.Response(200, json={'result': {'count': 3}})
        return httpx.Response(404)
    return httpx.MockTransport(handler)


def call(method, path, *, peer='127.0.0.1', fail=None, vector_size=None, **kwargs):
    calls = []

    async def run():
        async with httpx.AsyncClient(transport=upstream(calls, fail=fail, vector_size=vector_size)) as client:
            app = create_app(SETTINGS, client)
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app, client=(peer, 50000))
                async with httpx.AsyncClient(transport=transport, base_url='http://localhost') as browser:
                    return await browser.request(method, path, **kwargs)

    return asyncio.run(run()), calls


def test_hybrid_search_request_shapes_and_fusion():
    response, calls = call('POST', '/api/search', json={'query': '  waterfall  ', 'mode': 'hybrid', 'limit': 5})
    assert response.status_code == 200
    body = response.json()
    assert body['score_type'] == 'rrf'
    assert [r['id'] for r in body['results']] == ['2', '1', '3']
    by_url = {c[1]: c for c in calls}
    assert by_url['http://siglip:8083/embed/text'][2] == {'text': 'waterfall'}
    embed = by_url['http://embed:8080/v1/embeddings']
    assert embed[2] == {'model': SETTINGS.embeddings_model, 'input': 'waterfall'}
    assert embed[3]['authorization'] == 'Bearer test-key'
    queries = [c[2] for c in calls if c[1].endswith('/points/query')]
    assert {q['using'] for q in queries} == {'visual', 'caption'}
    assert all(q['limit'] == 60 and q['filter']['must'][0]['match']['value'] == 'photoprism' for q in queries)
    assert all(abs(sum(x * x for x in q['query']) - 1) < 1e-9 for q in queries)  # normalized
    assert body['results'][0]['photoprism_url'] == 'http://photos.local:2342/library/browse?q=uid%3Apquid00002'


def test_upstream_failure_is_explicit_and_redacted():
    response, _ = call('POST', '/api/search', fail='embeddings', json={'query': 'waterfall', 'mode': 'hybrid'})
    assert response.status_code == 502
    text = response.text
    assert 'Embeddings' in text and 'secret-key' not in text and '/srv/private' not in text


def test_wrong_dimension_from_model_is_rejected():
    response, _ = call('POST', '/api/search', vector_size=512, json={'query': 'waterfall', 'mode': 'visual'})
    assert response.status_code == 502
    assert 'dimension' in response.json()['detail']


def test_status_checks_schema_and_counts():
    response, _ = call('GET', '/api/status')
    assert response.json() == {'status': 'ok', 'photos': 3}


def test_clients_outside_allowed_networks_are_refused():
    response, calls = call('POST', '/api/search', peer='203.0.113.5', json={'query': 'waterfall'})
    assert response.status_code == 403 and calls == []


def test_cross_origin_post_is_refused():
    response, calls = call('POST', '/api/search', json={'query': 'waterfall'},
                           headers={'Origin': 'http://evil.example'})
    assert response.status_code == 403 and calls == []


@pytest.mark.parametrize('body', [{'query': '   '}, {'query': 'x', 'mode': 'all'}, {'query': 'x', 'limit': 500},
                                  {'query': 'x', 'extra': 1}])
def test_invalid_requests_are_rejected(body):
    response, calls = call('POST', '/api/search', json=body)
    assert response.status_code == 422 and calls == []


def test_unknown_host_header_is_refused():
    response, _ = call('GET', '/healthz', headers={'Host': 'attacker.example'})
    assert response.status_code == 400


def test_security_headers_present():
    response, _ = call('GET', '/healthz')
    assert response.headers['cache-control'] == 'no-store'
    assert "default-src 'self'" in response.headers['content-security-policy']
