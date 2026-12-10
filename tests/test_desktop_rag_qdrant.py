"""Qdrant REST contract tests with an in-memory HTTP transport only."""
import os
from pathlib import Path
import uuid

import httpx
import pytest

from desktop_rag import RagConfig, RagService
from desktop_rag.errors import BackendUnavailable
from desktop_rag.qdrant import QdrantStore
from test_desktop_rag import Encoder


def store_with_transport(tmp_path, handler):
    config = RagConfig(data=tmp_path / 'state', model=tmp_path / 'model',
                       work_index=tmp_path / 'work.sqlite3', work_root=tmp_path)
    store = QdrantStore(config)
    store.http.close()
    store.http = httpx.Client(base_url=config.qdrant_url, transport=httpx.MockTransport(handler))
    return store


def test_paged_payload_waits_for_each_page_and_uses_server_cursor(tmp_path):
    import json
    requests = []
    selector = {'must': [{'key': 'source_id', 'match': {'value': 'large'}},
                         {'key': 'revision', 'match': {'value': 'v2'}}]}

    def handle(request):
        body = json.loads(request.content)
        requests.append((request.url.path, dict(request.url.params), body))
        if request.url.path.endswith('/scroll'):
            assert body['with_payload'] is False and body['with_vector'] is False
            assert body['filter'] == selector and body['limit'] == 2
            if 'offset' not in body:
                result = {'points': [{'id': 0}, {'id': 1}], 'next_page_offset': 3}
            elif body['offset'] == 3:
                result = {'points': [{'id': 3}, {'id': 4}], 'next_page_offset': 8}
            else:
                assert body['offset'] == 8
                result = {'points': [{'id': 8}], 'next_page_offset': None}
        else:
            assert dict(request.url.params) == {'wait': 'true'}
            assert 'filter' not in body
            assert body['payload'] == {'published': True}
            assert len(body['points']) <= 2
            result = {'operation_id': len(requests), 'status': 'completed'}
        return httpx.Response(200, json={'status': 'ok', 'result': result})

    store = store_with_transport(tmp_path, handle)
    try:
        assert store.set_payload_batched({'published': True}, selector, batch_size=2) == 5
        assert [path.rsplit('/', 1)[-1] for path, _, _ in requests] == ['scroll', 'payload'] * 3
        assert [body['points'] for path, _, body in requests if path.endswith('/payload')] == [[0, 1], [3, 4], [8]]
    finally:
        store.close()


def test_paged_payload_failure_is_retryable_and_does_not_confirm_partial_completion(tmp_path):
    import json
    applied, failed, attempts = set(), False, []

    def handle(request):
        nonlocal failed
        body = json.loads(request.content)
        if request.url.path.endswith('/scroll'):
            start = body.get('offset', 0)
            result = {'points': [{'id': start}, {'id': start + 1}],
                      'next_page_offset': 2 if start == 0 else None}
        else:
            attempts.append(body['points'])
            if body['points'] == [2, 3] and not failed:
                failed = True
                return httpx.Response(503, json={'status': {'error': 'busy'}})
            applied.update(body['points'])
            result = {'operation_id': len(attempts), 'status': 'completed'}
        return httpx.Response(200, json={'status': 'ok', 'result': result})

    store = store_with_transport(tmp_path, handle)
    try:
        selector = {'must': [{'key': 'revision', 'match': {'value': 'staged'}}]}
        with pytest.raises(BackendUnavailable):
            store.set_payload_batched({'published': True}, selector, batch_size=2)
        assert applied == {0, 1}
        assert store.set_payload_batched({'published': True}, selector, batch_size=2) == 4
        assert applied == {0, 1, 2, 3}
        assert attempts == [[0, 1], [2, 3], [0, 1], [2, 3]]
    finally:
        store.close()


def test_write_barrier_rejects_acknowledgement_without_completion(tmp_path):
    def handle(request):
        return httpx.Response(200, json={'status': 'ok', 'result': {'operation_id': 9, 'status': 'acknowledged'}})
    store = store_with_transport(tmp_path, handle)
    try:
        with pytest.raises(BackendUnavailable, match='completion'):
            store.upsert([{'id': 1, 'vector': [0.0] * 384, 'payload': {'published': False}}])
        with pytest.raises(BackendUnavailable, match='completion'):
            store.set_payload_ids({'published': True}, [1])
    finally:
        store.close()


def test_paged_payload_rejects_nonadvancing_cursor(tmp_path):
    def handle(request):
        if request.url.path.endswith('/scroll'):
            result = {'points': [{'id': 1}], 'next_page_offset': 1}
        else:
            result = {'status': 'completed'}
        return httpx.Response(200, json={'status': 'ok', 'result': result})
    store = store_with_transport(tmp_path, handle)
    try:
        with pytest.raises(BackendUnavailable, match='advance'):
            store.set_payload_batched({'published': True}, {'must': [{'key': 'source_id', 'match': {'value': 'large'}}]})
    finally:
        store.close()


def publication_store(tmp_path, positions, *, already_published=(), update_results=()):
    import json
    rows = [{'source_id': 'large', 'revision': 'v2', 'position': position,
             'published': position in already_published} for position in positions]
    # Neither a different source nor an older revision may be touched.
    rows.extend([{'source_id': 'other', 'revision': 'v2', 'position': 0, 'published': False},
                 {'source_id': 'large', 'revision': 'v1', 'position': 0, 'published': False}])
    updates, statuses = [], iter(update_results)

    def matches(row, condition):
        if 'key' in condition:
            value = row.get(condition['key'])
            if 'match' in condition:
                return value == condition['match']['value']
            bounds = condition['range']
            return (value is not None and value >= bounds.get('gte', value)
                    and value < bounds.get('lt', value + 1))
        return (all(matches(row, item) for item in condition.get('must', []))
                and not any(matches(row, item) for item in condition.get('must_not', [])))

    def handle(request):
        body = json.loads(request.content)
        if request.url.path.endswith('/count'):
            assert body['exact'] is True
            result = {'count': sum(matches(row, body['filter']) for row in rows)}
        else:
            assert request.url.path.endswith('/payload'), 'position publication must not scroll UUIDs'
            assert dict(request.url.params) == {'wait': 'true'}
            assert body['payload'] == {'published': True} and 'points' not in body
            updates.append(body['filter'])
            outcome = next(statuses, 'completed')
            if outcome == 503:
                return httpx.Response(503, json={'status': {'error': 'busy'}})
            if outcome == 'completed':
                for row in rows:
                    if matches(row, body['filter']):
                        row.update(body['payload'])
            result = {'operation_id': len(updates), 'status': outcome}
        return httpx.Response(200, json={'status': 'ok', 'result': result})

    return store_with_transport(tmp_path, handle), rows, updates


def revision_selector():
    return {'must': [{'key': 'source_id', 'match': {'value': 'large'}},
                     {'key': 'revision', 'match': {'value': 'v2'}}]}


def test_revision_publication_uses_bounded_position_ranges_and_skips_completed_pages(tmp_path):
    store, rows, updates = publication_store(tmp_path, range(10), already_published=range(4))
    selector = revision_selector()
    try:
        assert store.publish_revision(selector, expected_count=10, batch_size=4) == 10
        assert [page['must'][1]['range'] for page in updates] == [{'gte': 4, 'lt': 8}, {'gte': 8, 'lt': 10}]
        assert all(page['must'][0] == selector for page in updates)
        assert all(page['must_not'] == [{'key': 'published', 'match': {'value': True}}] for page in updates)
        assert all(row['published'] is True for row in rows[:10])
        assert all(row['published'] is False for row in rows[10:])
        assert store.publish_revision(selector, expected_count=10, batch_size=4) == 10
        assert len(updates) == 2
    finally:
        store.close()


def test_revision_publication_count_mismatch_cannot_start_writes(tmp_path):
    store, rows, updates = publication_store(tmp_path, range(3))
    try:
        with pytest.raises(BackendUnavailable, match='before publication'):
            store.publish_revision(revision_selector(), expected_count=4)
        assert updates == [] and all(row['published'] is False for row in rows)
        with pytest.raises(ValueError, match='source and revision'):
            store.publish_revision({'must': [{'key': 'revision', 'match': {'value': 'v2'}}]}, expected_count=3)
    finally:
        store.close()


def test_revision_publication_rejects_points_outside_dense_position_domain(tmp_path):
    store, rows, updates = publication_store(tmp_path, [0, 1, 7])
    try:
        with pytest.raises(BackendUnavailable, match='publication point count mismatch'):
            store.publish_revision(revision_selector(), expected_count=3, batch_size=2)
        assert rows[2]['position'] == 7 and rows[2]['published'] is False
        assert all(row['published'] is False for row in rows[3:])
    finally:
        store.close()


def test_revision_publication_does_not_accept_wal_acknowledgement_as_completion(tmp_path):
    store, rows, updates = publication_store(tmp_path, range(5), update_results=['acknowledged'])
    try:
        with pytest.raises(BackendUnavailable, match='completion'):
            store.publish_revision(revision_selector(), expected_count=5, batch_size=2)
        assert len(updates) == 1 and all(row['published'] is False for row in rows)
    finally:
        store.close()


def test_revision_publication_retries_failed_range_without_rewriting_completed_range(tmp_path):
    store, rows, updates = publication_store(tmp_path, range(10), update_results=['completed', 503])
    try:
        with pytest.raises(BackendUnavailable):
            store.publish_revision(revision_selector(), expected_count=10, batch_size=4)
        assert [row['published'] for row in rows[:10]] == [True] * 4 + [False] * 6
        assert store.publish_revision(revision_selector(), expected_count=10, batch_size=4) == 10
        assert [page['must'][1]['range'] for page in updates] == [
            {'gte': 0, 'lt': 4}, {'gte': 4, 'lt': 8}, {'gte': 4, 'lt': 8}, {'gte': 8, 'lt': 10}]
        assert all(row['published'] is True for row in rows[:10])
        assert all(row['published'] is False for row in rows[10:])
    finally:
        store.close()


