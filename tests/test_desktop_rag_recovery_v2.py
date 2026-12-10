import copy
import time

import pytest

from desktop_rag import RagService
from desktop_rag.locking import writer_file_lock
from test_desktop_rag import Encoder, Vectors, rag


def test_cold_search_does_not_wait_for_ingestion_writer(rag, tmp_path):
    path = tmp_path / 'contract.txt'; path.write_text('SMTP original', encoding='utf-8')
    rag.index_file(path, source_id='original')
    cold = RagService(rag.config, encoder=Encoder(), vector_store=rag.vectors)
    with writer_file_lock(rag.config.data / 'metadata.lock', .1):
        started = time.monotonic()
        assert cold.search('SMTP')[0]['source_id'] == 'original'
        assert time.monotonic() - started < 1


def test_unpublished_vectors_are_filtered_before_candidate_limit(rag, tmp_path):
    path = tmp_path / 'contract.txt'; path.write_text('SMTP original', encoding='utf-8')
    rag.index_file(path, source_id='original')
    point = next(iter(rag.vectors.points.values()))
    for number in range(150):
        staged = copy.deepcopy(point)
        staged.update(id='orphan-' + str(number), vector=[10.0] + [0.0] * 383)
        staged['payload'].update(source_id='missing', published=False)
        rag.vectors.points[staged['id']] = staged
    assert {hit['source_id'] for hit in rag.search('SMTP')} == {'original'}
    assert {'key': 'published', 'match': {'value': True}} in rag.vectors.last_query['must']


def test_document_failure_cleans_staged_revision_but_keeps_published_original(rag, tmp_path):
    path = tmp_path / 'original.txt'; path.write_text('SMTP original', encoding='utf-8')
    rag.index_file(path, source_id='original')
    old_ids = set(rag.vectors.points)
    old_revision = rag._row('original')['revision']
    def broken():
        for number in range(20):
            yield {'locator': str(number), 'text': 'SMTP changed-' + str(number)}
        raise ValueError('invalid worksheet')
    source = rag._prepare(path, source_id='original', revision_hint='changed extract')
    with pytest.raises(ValueError, match='worksheet'):
        rag._index(source, broken())
    assert set(rag.vectors.points) == old_ids
    assert rag._row('original')['revision'] == old_revision
    assert rag.pending_ingestions() == []


def test_quantum_resumes_without_reembedding_committed_pieces(rag, tmp_path):
    class Counting(Encoder):
        def __init__(self): self.embedded = []
        def encode(self, texts, query=False):
            if not query: self.embedded.extend(texts)
            return super().encode(texts, query)
    rag.encoder = Counting()
    path = tmp_path / 'blocks.txt'; path.write_text('source binary', encoding='utf-8')
    pieces = [{'locator': str(i), 'text': 'SMTP block-' + str(i)} for i in range(20)]
    first = rag.index_text(path, pieces, source_id='blocks', max_points=3)
    assert first['status'] == 'deferred' and first['points'] == 16
    assert rag.search('SMTP') == []
    first_embeddings = list(rag.encoder.embedded)
    second = rag.index_text(path, pieces, source_id='blocks')
    assert second['status'] == 'ready' and second['new_points'] == 4
    assert len(rag.vectors.points) == 20
    assert len(rag.encoder.embedded) == 20
    assert all(rag.encoder.embedded.count(value) == 1 for value in first_embeddings)
    assert [p['payload']['position'] for p in rag.vectors.points.values()] == list(range(20))


def test_spool_resume_seeks_saved_byte_offset_without_reading_excel_again(rag, tmp_path):
    path = tmp_path / 'large.xlsx'; path.write_bytes(b'0' * (2 * 1024 * 1024))
    source = rag._prepare(path, source_id='large', title='Friendly title without extension', revision_hint='stable')
    pieces = [{'text': 'SMTP block-' + str(i), 'locator': str(i)} for i in range(20)]
    first = rag._index(source, iter(pieces), max_points=3)
    assert first['status'] == 'deferred'
    checkpoint = rag.pending_ingestions()[0]
    assert checkpoint['next_piece'] == 16 and checkpoint['next_offset'] > 0
    def must_not_extract_again():
        raise AssertionError('openpyxl extraction must not restart')
        yield
    second = rag._index(source, must_not_extract_again())
    assert second['status'] == 'ready' and second['new_points'] == 4
    assert len(rag.vectors.points) == 20


def test_publication_migration_removes_garbage_and_preserves_checkpoint(rag, tmp_path):
    path = tmp_path / 'original.txt'; path.write_text('SMTP original', encoding='utf-8')
    rag.index_file(path, source_id='original')
    ready = set(rag.vectors.points)
    other = tmp_path / 'pending.txt'; other.write_text('different', encoding='utf-8')
    rag.index_text(other, [{'text': 'SMTP staged-' + str(i)} for i in range(10)], source_id='pending', max_points=3)
    staged = set(rag.vectors.points) - ready
    orphan = copy.deepcopy(next(iter(rag.vectors.points.values())))
    orphan['id'] = 'orphan'; orphan['payload'].update(source_id='old-error', published=False)
    rag.vectors.points['orphan'] = orphan
    for key in ready:
        rag.vectors.points[key]['payload'].pop('published')  # Legacy collection.
    result = rag.reconcile_publication(cleanup=True)
    assert result['removed_unpublished_points'] == 1
    assert set(rag.vectors.points) == ready | staged
    assert all(rag.vectors.points[key]['payload']['published'] for key in ready)
    assert all(not rag.vectors.points[key]['payload']['published'] for key in staged)


def test_legacy_publication_migration_does_not_rewrite_all_missing_flags(rag, tmp_path):
    path = tmp_path / 'original.txt'; path.write_text('SMTP original', encoding='utf-8')
    rag.index_file(path, source_id='original')
    for point in rag.vectors.points.values():
        point['payload'].pop('published')
    calls = []
    original = rag.vectors.set_payload
    def recorded(payload, filters):
        calls.append((payload, filters))
        return original(payload, filters)
    rag.vectors.set_payload = recorded
    result = rag.reconcile_publication()
    assert result['published_sources'] == 1
    assert calls and all(payload != {'published': False} for payload, _ in calls)
    assert all(filters for _, filters in calls)
    assert rag.search('SMTP')


def test_generated_evidence_is_separate_from_primary_source(rag, tmp_path):
    path = tmp_path / 'letter.txt'; path.write_text('SMTP specification', encoding='utf-8')
    rag.index_text(path, 'SMTP specification', source_id='primary')
    result = rag.index_text(path, 'SMTP specification', source_id='draft', evidence_kind='generated_draft')
    assert result['status'] == 'ready' and not result.get('duplicate')
    assert {hit['source_id'] for hit in rag.search('SMTP')} == {'primary'}
    assert {hit['source_id'] for hit in rag.search('SMTP', include_generated=True)} == {'primary'}  # Exact text de-dup.
    assert rag.search('SMTP', source_ids=['draft'], include_generated=True)[0]['evidence_kind'] == 'generated_draft'
    assert rag.set_evidence_kind('primary', 'generated_summary') == {'exists': True, 'updated': True}
    assert rag.search('SMTP') == []


def test_inference_runs_without_global_metadata_lock(rag, tmp_path):
    class Checked(Encoder):
        def encode(self, texts, query=False):
            with writer_file_lock(rag.config.data / 'metadata.lock', .05):
                pass
            return super().encode(texts, query)
    rag.encoder = Checked()
    path = tmp_path / 'file.txt'; path.write_text('SMTP text', encoding='utf-8')
    assert rag.index_file(path)['status'] == 'ready'


def test_alias_provenance_change_does_not_relabel_canonical(rag, tmp_path):
    path = tmp_path / 'letter.txt'; path.write_text('SMTP same content', encoding='utf-8')
    rag.index_text(path, 'SMTP same content', source_id='original')
    assert rag.index_text(path, 'SMTP same content', source_id='copy')['duplicate']
    assert rag.set_evidence_kind('copy', 'generated_draft') == {'exists': False, 'updated': False}
    assert rag._row('original')['evidence_kind'] == 'source'
    rag.index_text(path, 'SMTP same content', source_id='copy', evidence_kind='generated_draft')
    assert rag._row('copy')['evidence_kind'] == 'generated_draft'
    assert rag._row('original')['evidence_kind'] == 'source'


def test_source_busy_returns_deferred_instead_of_waiting_for_whole_document(rag, tmp_path, monkeypatch):
    from contextlib import contextmanager
    from desktop_rag.service import SourceBusy
    @contextmanager
    def busy(identifier):
        raise SourceBusy('busy')
        yield
    monkeypatch.setattr(rag, '_source_writer', busy)
    path = tmp_path / 'file.txt'; path.write_text('SMTP', encoding='utf-8')
    result = rag.index_file(path)
    assert result['status'] == 'deferred' and result['busy'] and result['points'] == 0


def test_controlled_interruption_keeps_last_durable_checkpoint(rag, tmp_path):
    path = tmp_path / 'file.txt'; path.write_text('SMTP source', encoding='utf-8')
    source = rag._prepare(path, source_id='interrupted')
    def interrupted():
        for i in range(16):
            yield {'text': 'SMTP block-' + str(i)}
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        rag._index(source, interrupted())
    checkpoints = rag.pending_ingestions()
    assert len(checkpoints) == 1 and checkpoints[0]['points'] == 16
    assert len(rag.vectors.points) == 16
    assert rag.search('SMTP') == []


def test_short_pieces_are_one_group_rpc_even_when_time_budget_expires(rag, tmp_path, monkeypatch):
    from dataclasses import replace
    elapsed = {'started_tokenizing': False}
    encoded, uploaded = [], []
    class Counting(Encoder):
        def spans(self, *args, **kwargs):
            elapsed['started_tokenizing'] = True
            return super().spans(*args, **kwargs)
        def encode(self, texts, query=False):
            if not query: encoded.append(len(texts))
            return super().encode(texts, query)
    class Recorded(Vectors):
        def upsert(self, points):
            uploaded.append(len(points))
            return super().upsert(points)
    rag.config = replace(rag.config, batch_size=128)
    rag.encoder, rag.vectors = Counting(), Recorded()
    monkeypatch.setattr('desktop_rag.service.time.monotonic',
                        lambda: 1.0 if elapsed['started_tokenizing'] else 0.0)
    path = tmp_path / 'short.txt'; path.write_text('Source', encoding='utf-8')
    pieces = [{'locator': str(i), 'text': 'SMTP block-' + str(i)} for i in range(20)]
    first = rag.index_text(path, pieces, source_id='short', time_budget=.1)
    assert first['status'] == 'deferred' and first['next_piece'] == 16
    assert encoded == [16] and uploaded == [16]
    second = rag.index_text(path, pieces, source_id='short')
    assert second['status'] == 'ready' and len(rag.vectors.points) == 20
    assert encoded == [16, 4] and uploaded == [16, 4]


def test_unchanged_evidence_annotation_does_not_wait_for_writer(rag, tmp_path):
    path = tmp_path / 'letter.txt'; path.write_text('SMTP original', encoding='utf-8')
    rag.index_file(path, source_id='original')
    with writer_file_lock(rag.config.data / 'metadata.lock', .1):
        assert rag.set_evidence_kind('original', 'source') == {'exists': True, 'updated': False}
