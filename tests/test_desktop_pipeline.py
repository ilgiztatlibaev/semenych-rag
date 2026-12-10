"""Deterministic ingestion concurrency tests; no GPU or production collection."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest

from desktop_rag import RagConfig, RagService
from desktop_rag.errors import BackendUnavailable
from desktop_rag.pipeline import PreparedGroups, UploadPipeline
from test_desktop_rag import Vectors


def wait(event):
    # A deadlock guard, never a throughput/timing assertion.
    assert event.wait(5), 'ingestion stage did not reach its synchronization point'


class OneSpanEncoder:
    dimension = 384
    identity = 'fixture-e5-shape'

    def spans_many(self, texts, *args):
        return [[(0, len(text), text)] if text else [] for text in texts]

    def encode(self, texts, query=False):
        return [[1.0] + [0.0] * 383 for _ in texts]


def points(batch):
    return [{'id': f'{batch}-{i}', 'payload': {'published': False}, 'embedding_text': str(i)} for i in range(2)]


def config(tmp_path, **kwargs):
    return RagConfig(data=tmp_path / 'state', model=tmp_path / 'model',
                     work_index=tmp_path / 'work.sqlite3', work_root=tmp_path,
                     batch_size=2, **kwargs)


def test_upload_overlaps_next_encode_but_backpressures_third_batch():
    first_write_started, release_first_write, second_encoded = Event(), Event(), Event()
    encoded, written = [], []

    class Encoder(OneSpanEncoder):
        def encode(self, texts, query=False):
            encoded.append(list(texts))
            if len(encoded) == 2:
                second_encoded.set()
            return super().encode(texts, query)

    class Store:
        def upsert(self, batch):
            written.append([point['id'] for point in batch])
            if len(written) == 1:
                first_write_started.set()
                wait(release_first_write)

    batches = [points(i) for i in range(3)]

    def ingest():
        with UploadPipeline(Encoder(), Store()) as uploader:
            for batch in batches:
                uploader.upload(batch)

    with ThreadPoolExecutor(max_workers=1) as caller:
        future = caller.submit(ingest)
        try:
            wait(first_write_started)
            wait(second_encoded)
            assert len(encoded) == 2 and len(written) == 1
        finally:
            release_first_write.set()
        future.result(timeout=5)
    assert len(encoded) == len(written) == 3
    assert all('embedding_text' in point for batch in batches for point in batch)


def test_preparation_reads_only_one_group_ahead():
    second_preparing, release_second = Event(), Event()
    consumed = []

    def source():
        for value in range(4):
            consumed.append(value)
            yield value

    def prepare(value):
        if value == 1:
            second_preparing.set()
            wait(release_second)
        return value * 10

    with PreparedGroups(source(), prepare) as groups:
        assert next(groups) == (0, 0)
        try:
            wait(second_preparing)
            assert consumed == [0, 1]
        finally:
            release_second.set()
        assert next(groups) == (1, 10)


def test_service_checkpoint_waits_for_confirmed_write(tmp_path):
    writing, release_write = Event(), Event()

    class Store(Vectors):
        def upsert(self, batch):
            writing.set()
            wait(release_write)
            super().upsert(batch)

    rag = RagService(config(tmp_path), encoder=OneSpanEncoder(), vector_store=Store())
    path = tmp_path / 'source.txt'
    path.write_text('original', encoding='utf-8')
    data = [{'text': 'one'}, {'text': 'two'}]
    with ThreadPoolExecutor(max_workers=1) as caller:
        future = caller.submit(rag.index_text, path, data, source_id='barrier', max_points=2)
        try:
            wait(writing)
            checkpoint = rag.pending_ingestions()[0]
            assert checkpoint['points'] == 0 and checkpoint['next_piece'] == 0
            assert rag._row('barrier') is None
        finally:
            release_write.set()
        assert future.result(timeout=5)['status'] == 'deferred'
    checkpoint = rag.pending_ingestions()[0]
    assert checkpoint['points'] == 2 and checkpoint['next_piece'] == 2
    assert all(point['payload']['published'] is False for point in rag.vectors.points.values())


def test_encoder_failure_settles_write_before_cleanup_and_stream_close(tmp_path):
    writing, release_write, encode_failed, write_finished, stream_closed = (Event() for _ in range(5))

    class Encoder(OneSpanEncoder):
        calls = 0

        def encode(self, texts, query=False):
            self.calls += 1
            if self.calls == 2:
                wait(writing)
                encode_failed.set()
                raise ValueError('bad document batch')
            return super().encode(texts, query)

    class Store(Vectors):
        def upsert(self, batch):
            writing.set()
            wait(release_write)
            super().upsert(batch)
            write_finished.set()

        def delete_revision(self, source_id, revision):
            assert write_finished.is_set(), 'cleanup raced a pending Qdrant write'
            super().delete_revision(source_id, revision)

    rag = RagService(config(tmp_path), encoder=Encoder(), vector_store=Store())
    path = tmp_path / 'source.txt'
    path.write_text('original', encoding='utf-8')

    def stream(*args):
        try:
            # Keep a third group unread so the generator is closed explicitly,
            # rather than naturally exhausted by the one-group-ahead reader.
            for i in range(40):
                yield i, {'text': f'piece {i}'}, 0
        finally:
            assert write_finished.is_set(), 'stream closed before writes settled'
            stream_closed.set()

    rag._piece_stream = stream
    with ThreadPoolExecutor(max_workers=1) as caller:
        future = caller.submit(rag.index_text, path, [{'text': 'unused'}], source_id='bad')
        try:
            wait(encode_failed)
            assert not stream_closed.is_set()
        finally:
            release_write.set()
        with pytest.raises(ValueError, match='bad document batch'):
            future.result(timeout=5)
    assert stream_closed.is_set() and rag.vectors.points == {}
    assert rag.pending_ingestions() == []


def test_backend_failure_replays_deterministic_ids_without_advancing_checkpoint(tmp_path):
    class Encoder(OneSpanEncoder):
        calls = 0

        def encode(self, texts, query=False):
            self.calls += 1
            if self.calls == 2:
                raise BackendUnavailable('encoder unavailable')
            return super().encode(texts, query)

    rag = RagService(config(tmp_path), encoder=Encoder(), vector_store=Vectors())
    path = tmp_path / 'source.txt'
    path.write_text('original', encoding='utf-8')
    data = [{'text': f'piece {i}'} for i in range(20)]
    with pytest.raises(BackendUnavailable):
        rag.index_text(path, data, source_id='retry')
    first_identifiers = set(rag.vectors.points)
    assert len(first_identifiers) == 2
    checkpoint = rag.pending_ingestions()[0]
    assert checkpoint['points'] == 0 and checkpoint['next_piece'] == 0
    assert rag.index_text(path, data, source_id='retry')['points'] == 20
    assert len(rag.vectors.points) == 20 and first_identifiers <= set(rag.vectors.points)
    # The optimization flag is deliberately absent from the source revision.
    baseline = RagService(replace(rag.config, data=tmp_path / 'serial-state', ingestion_pipeline=False),
                          encoder=OneSpanEncoder(), vector_store=Vectors())
    assert baseline.index_text(path, data, source_id='retry')['points'] == 20
    assert set(baseline.vectors.points) == set(rag.vectors.points)


@pytest.mark.parametrize('mode', ['defer', 'read_ahead_error'])
def test_source_generator_is_closed_after_prefetch_on_defer_or_error(tmp_path, mode):
    closed = Event()

    class Encoder(OneSpanEncoder):
        calls = 0

        def spans_many(self, texts, *args):
            self.calls += 1
            if mode == 'read_ahead_error' and self.calls == 2:
                raise BackendUnavailable('read-ahead tokenizer unavailable')
            return super().spans_many(texts, *args)

    def pieces():
        try:
            for i in range(40):
                yield {'text': f'piece {i}'}
        finally:
            closed.set()

    rag = RagService(config(tmp_path), encoder=Encoder(), vector_store=Vectors())
    path = tmp_path / 'source.txt'
    path.write_text('original', encoding='utf-8')
    source = rag._prepare(path, source_id='close')
    held_generator = pieces()
    try:
        if mode == 'defer':
            assert rag._index(source, held_generator, max_points=2)['status'] == 'deferred'
        else:
            with pytest.raises(BackendUnavailable, match='read-ahead'):
                rag._index(source, held_generator)
        assert closed.is_set(), 'source generator/cursor leaked after index quantum'
    finally:
        held_generator.close()


def test_partial_publication_keeps_metadata_unready_and_releases_global_lock(tmp_path):
    publishing, release_publish, metadata_accessible = Event(), Event(), Event()

    class Store(Vectors):
        fail_once = True

        def set_payload_batched(self, payload, filters):
            selected = [point for point in self.points.values() if self.matches(point['payload'], filters)]
            if self.fail_once:
                self.fail_once = False
                selected[0]['payload'].update(payload)
                publishing.set()
                wait(release_publish)
                raise BackendUnavailable('publication page unavailable')
            for point in selected:
                point['payload'].update(payload)
            return len(selected)

    rag = RagService(config(tmp_path), encoder=OneSpanEncoder(), vector_store=Store())
    path = tmp_path / 'source.txt'
    path.write_text('original', encoding='utf-8')
    data = [{'text': f'piece {i}'} for i in range(6)]

    def other_metadata_writer():
        with rag._writer():
            metadata_accessible.set()

    with ThreadPoolExecutor(max_workers=2) as caller:
        future = caller.submit(rag.index_text, path, data, source_id='publishing')
        try:
            wait(publishing)
            metadata_future = caller.submit(other_metadata_writer)
            wait(metadata_accessible)
            metadata_future.result(timeout=5)
            assert rag._row('publishing') is None
            assert rag.search('вопрос', user_role='owner') == []
            assert rag.search('вопрос', user_role='guest') == []
        finally:
            release_publish.set()
        with pytest.raises(BackendUnavailable, match='publication page'):
            future.result(timeout=5)
    assert rag.pending_ingestions()[0]['points'] == 6
    assert rag.index_text(path, data, source_id='publishing')['status'] == 'ready'
    assert rag.search('вопрос', user_role='owner')
    assert rag.search('вопрос', user_role='guest')
    assert rag.pending_ingestions() == []


def test_publication_count_mismatch_keeps_durable_checkpoint_and_metadata_unready(tmp_path):
    class Store(Vectors):
        def set_payload_batched(self, payload, filters):
            selected = [point for point in self.points.values() if self.matches(point['payload'], filters)]
            for point in selected:
                point['payload'].update(payload)
            return len(selected) - 1

    rag = RagService(config(tmp_path), encoder=OneSpanEncoder(), vector_store=Store())
    path = tmp_path / 'source.txt'
    path.write_text('original', encoding='utf-8')
    with pytest.raises(BackendUnavailable, match='count mismatch'):
        rag.index_text(path, [{'text': 'one'}, {'text': 'two'}], source_id='incomplete')
    assert rag._row('incomplete') is None
    assert rag.pending_ingestions()[0]['points'] == 2
    assert rag.search('вопрос') == []


def test_staged_publication_is_excluded_before_ann_limit_and_retry_restores_it(tmp_path):
    class Store(Vectors):
        fail_once = True

        def upsert(self, batch):
            super().upsert(batch)
            # Uncommitted points would rank ahead of every usable result.
            for point in batch:
                if point['payload']['source_id'] == 'crowd':
                    self.points[point['id']]['vector'][0] = 10.0

        def set_payload_batched(self, payload, filters):
            selected = [point for point in self.points.values() if self.matches(point['payload'], filters)]
            if selected[0]['payload']['source_id'] == 'crowd' and self.fail_once:
                self.fail_once = False
                for point in selected[:20]:
                    point['payload'].update(payload)
                raise BackendUnavailable('publication interrupted after a page')
            for point in selected:
                point['payload'].update(payload)
            return len(selected)

    rag = RagService(config(tmp_path, candidate_limit=16), encoder=OneSpanEncoder(), vector_store=Store())
    ready = tmp_path / 'ready.txt'
    ready.write_text('ready original', encoding='utf-8')
    assert rag.index_text(ready, 'ready evidence', source_id='ready')['status'] == 'ready'
    crowd = tmp_path / 'crowd.txt'
    crowd.write_text('crowd original', encoding='utf-8')
    data = [{'text': f'crowd evidence {i}'} for i in range(33)]
    with pytest.raises(BackendUnavailable, match='publication interrupted'):
        rag.index_text(crowd, data, source_id='crowd')
    assert rag._row('crowd') is None
    assert rag.pending_ingestions()[0]['points'] == 33
    for role in ('owner', 'guest'):
        assert [hit['source_id'] for hit in rag.search('вопрос', user_role=role)] == ['ready']
        # A caller-side _hit() rejection is insufficient: unusable points must
        # fail the actual ANN selector before its candidate_limit is applied.
        staged = next(point for point in rag.vectors.points.values()
                      if point['payload']['source_id'] == 'crowd' and point['payload']['published'])
        assert not rag.vectors.matches(staged['payload'], rag.vectors.last_query)
    assert rag.index_text(crowd, data, source_id='crowd')['status'] == 'ready'
    assert any(hit['source_id'] == 'crowd' for hit in rag.search('вопрос'))
    assert rag.pending_ingestions() == []


def test_staged_revision_filter_preserves_previous_ready_revision_of_same_source(tmp_path):
    class Store(Vectors):
        fail_once = True

        def upsert(self, batch):
            super().upsert(batch)
            for point in batch:
                if point['payload']['text'].startswith('new'):
                    self.points[point['id']]['vector'][0] = 10.0

        def set_payload_batched(self, payload, filters):
            selected = [point for point in self.points.values() if self.matches(point['payload'], filters)]
            if len(selected) > 1 and self.fail_once:
                self.fail_once = False
                for point in selected[:20]:
                    point['payload'].update(payload)
                raise BackendUnavailable('publication interrupted after a page')
            for point in selected:
                point['payload'].update(payload)
            return len(selected)

    rag = RagService(config(tmp_path, candidate_limit=16), encoder=OneSpanEncoder(), vector_store=Store())
    path = tmp_path / 'source.txt'
    path.write_text('unchanged physical original', encoding='utf-8')
    assert rag.index_text(path, 'old evidence', source_id='versioned')['status'] == 'ready'
    previous_revision = rag._row('versioned')['revision']
    # Changed extracted content creates a new revision without invalidating the
    # physically unchanged original; the old committed revision stays usable.
    data = [{'text': f'new evidence {i}'} for i in range(33)]
    with pytest.raises(BackendUnavailable, match='publication interrupted'):
        rag.index_text(path, data, source_id='versioned')
    assert rag._row('versioned')['revision'] == previous_revision
    for role in ('owner', 'guest'):
        hits = rag.search('вопрос', user_role=role)
        assert [hit['text'] for hit in hits] == ['old evidence']
        for point in rag.vectors.points.values():
            if point['payload']['published']:
                assert rag.vectors.matches(point['payload'], rag.vectors.last_query) is (
                    point['payload']['revision'] == previous_revision)
    assert rag.index_text(path, data, source_id='versioned')['status'] == 'ready'
    assert rag._row('versioned')['revision'] != previous_revision
    assert all(point['payload']['revision'] != previous_revision for point in rag.vectors.points.values())
    assert all(hit['text'].startswith('new') for hit in rag.search('вопрос'))


def test_pipeline_flag_is_configurable_without_changing_revision_contract(monkeypatch, tmp_path):
    monkeypatch.setenv('RAG_DATA', str(tmp_path / 'env-state'))
    monkeypatch.setenv('RAG_PIPELINE', '0')
    assert RagConfig.from_env().ingestion_pipeline is False
    monkeypatch.setenv('RAG_PIPELINE', '1')
    assert RagConfig.from_env().ingestion_pipeline is True
