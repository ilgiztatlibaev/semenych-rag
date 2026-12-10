import copy
import hashlib
from pathlib import Path
import sqlite3

import pytest

from desktop_rag import RagConfig, RagService
from desktop_rag.sources import WorkIndex


class Encoder:
    dimension = 384
    identity = 'fixture-e5-shape'

    def spans(self, text, tokens=350, overlap=48):
        for start in range(0, len(text), 30):
            yield start, min(start + 36, len(text)), text[start:start + 36]
            if start + 36 >= len(text):
                break

    def encode(self, texts, query=False):
        return [[float('SMTP' in text), float('СНИЛС' in text)] + [0.0] * 382 for text in texts]


class Vectors:
    def __init__(self):
        self.points = {}
        self.fail_upload = False
        self.last_query = None

    def ensure(self, dimension):
        assert dimension == 384

    def upsert(self, points):
        if self.fail_upload:
            raise RuntimeError('Qdrant fixture unavailable')
        self.points.update({point['id']: copy.deepcopy(point) for point in points})

    def delete_source(self, source_id, except_revision=None):
        self.points = {key: value for key, value in self.points.items()
                       if value['payload']['source_id'] != source_id or value['payload']['revision'] == except_revision}

    def query(self, vector, limit, filters):
        self.last_query = filters
        return sorted([dict(point, score=sum(a * b for a, b in zip(vector, point['vector'])))
                       for point in self.points.values() if self.matches(point['payload'], filters)],
                      key=lambda point: point['score'], reverse=True)[:limit]

    @classmethod
    def matches(cls, payload, filters):
        if 'key' in filters:
            match = filters['match']; value = payload.get(filters['key'])
            if 'value' in match: return value == match['value']
            if 'any' in match: return value in match['any']
            if 'text' in match: return match['text'].casefold() in str(value).casefold()
        return (all(cls.matches(payload, item) for item in filters.get('must', []))
                and (not filters.get('should') or any(cls.matches(payload, item) for item in filters['should']))
                and not any(cls.matches(payload, item) for item in filters.get('must_not', [])))

    def set_payload(self, payload, filters):
        for point in self.points.values():
            if self.matches(point['payload'], filters): point['payload'].update(payload)

    def delete_revision(self, source_id, revision):
        self.delete_filter({'must': [{'key': 'source_id', 'match': {'value': source_id}},
                                     {'key': 'revision', 'match': {'value': revision}}]})

    def delete_filter(self, filters):
        self.points = {key: value for key, value in self.points.items() if not self.matches(value['payload'], filters)}

    def count_filter(self, filters):
        return sum(self.matches(point['payload'], filters) for point in self.points.values())

    def get(self, identifier):
        return self.points.get(identifier)

    def scroll(self, source_id, limit=24, offset=None):
        points = [point for point in self.points.values() if point['payload']['source_id'] == source_id]
        start = int(offset or 0)
        return {'points': points[start:start + limit], 'next_page_offset': start + limit if start + limit < len(points) else None}

    def info(self):
        return {'collection_exists': True, 'points_count': len(self.points)}

    def count_source(self, source_id, revision):
        return sum(point['payload']['source_id'] == source_id and point['payload']['revision'] == revision
                   for point in self.points.values())

    def close(self):
        pass


@pytest.fixture
def rag(tmp_path):
    config = RagConfig(data=tmp_path / 'state', model=tmp_path / 'model',
                       work_index=tmp_path / 'work.sqlite3', work_root=tmp_path,
                       batch_size=2)
    return RagService(config, encoder=Encoder(), vector_store=Vectors())


def test_real_source_is_retrieved_with_exact_locator_and_offsets(rag, tmp_path):
    path = tmp_path / 'contract.txt'
    text = 'SMTP: тестовый модуль передаёт команды. Контроллер останавливает привод.'
    path.write_text(text, encoding='utf-8')
    result = rag.index_text(path, [{'locator': 'пункт 3.1.1.4', 'text': text}])
    hits = rag.search('SMTP', k=8)
    assert result['status'] == 'ready' and hits
    for hit in hits:
        assert hit['locator'] == 'пункт 3.1.1.4'
        assert hit['text'] == text[hit['offset']:hit['end_offset']]
        assert hit['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert rag.vectors.last_query['must'][0]['key'] == 'model'


def test_incremental_reindex_is_idempotent_and_replaces_old_vectors(rag, tmp_path):
    path = tmp_path / 'version.txt'
    path.write_text('SMTP версия первая', encoding='utf-8')
    first = rag.index_file(path)
    identifiers = set(rag.vectors.points)
    assert rag.index_file(path)['status'] == 'unchanged'
    assert set(rag.vectors.points) == identifiers
    path.write_text('СНИЛС версия вторая', encoding='utf-8')
    rag.index_file(path)
    assert not identifiers.intersection(rag.vectors.points)
    assert rag.search('СНИЛС')[0]['text'] == 'СНИЛС версия вторая'


def test_failed_new_revision_does_not_publish_partial_vectors(rag, tmp_path):
    path = tmp_path / 'version.txt'
    path.write_text('SMTP версия первая', encoding='utf-8')
    result = rag.index_file(path)
    before = rag._row(result['source_id'])['revision']
    path.write_text('СНИЛС версия вторая', encoding='utf-8')
    rag.vectors.fail_upload = True
    with pytest.raises(RuntimeError):
        rag.index_file(path)
    assert rag._row(result['source_id'])['revision'] == before
    # A physically changed original may not be cited using the old text.
    assert rag.search('SMTP') == []


def test_private_and_email_sources_do_not_leak_to_guest(rag, tmp_path):
    path = tmp_path / 'mail.msg'
    path.write_text('SMTP контакты', encoding='utf-8')
    shared = rag.index_text(path, 'SMTP контакты', source_id='mail', kind='email')
    assert rag.search('SMTP', user_role='guest') == []
    assert rag.search('SMTP', user_role='owner')
    rag.index_text(path, 'SMTP личное вложение', source_id='private', user_id='alice', visibility='private')
    assert not any(hit['source_id'] == 'private' for hit in rag.search('SMTP', user_role='owner', user_id='bob'))
    assert any(hit['source_id'] == 'private' for hit in rag.search('SMTP', user_role='member', user_id='alice'))
    with pytest.raises(PermissionError):
        rag.get_source(shared['source_id'], user_role='guest')


def test_pst_mail_never_downloads_the_archive_as_the_message(rag, tmp_path):
    archive = tmp_path / 'primary.pst'
    archive.write_bytes(b'PST ORIGINAL NOT AN INDIVIDUAL MAIL')
    source = rag._prepare(archive, source_id='wk_10', title='Письмо', kind='email',
                          original_available=False, sha256=hashlib.sha256(b'email body').hexdigest())
    rag._index(source, [{'locator': 'Входящие', 'text': 'SMTP исходное письмо'}])
    result = rag.get_source('wk_10', user_role='owner')
    assert result['path'] is None and result['original_available'] is False
    assert rag.source_passages('wk_10')[0]['text'] == 'SMTP исходное письмо'


def test_deleted_source_is_not_retrieved_and_bad_scope_is_rejected(rag, tmp_path):
    path = tmp_path / 'file.txt'; path.write_text('SMTP', encoding='utf-8')
    source = rag.index_file(path)
    rag.delete_source(source['source_id'])
    assert rag.search('SMTP') == []
    with pytest.raises(ValueError):
        rag.index_file(tmp_path.parent / 'elsewhere.txt')
    with pytest.raises(ValueError):
        RagConfig(data=tmp_path, model=tmp_path, work_index=tmp_path, work_root=tmp_path,
                  qdrant_url='https://external.invalid')


def test_work_adapter_reads_primary_only_and_leaves_source_database_unchanged(tmp_path):
    path = tmp_path / 'work.sqlite3'
    with sqlite3.connect(path) as connection:
        connection.executescript('''CREATE TABLE documents(id INTEGER,source_key TEXT,relative_path TEXT,status TEXT);
                                   CREATE TABLE chunks(id INTEGER,document_id INTEGER,ordinal INTEGER,locator TEXT,content TEXT);''')
        connection.executemany('INSERT INTO documents VALUES(?,?,?,?)', [
            (1, 'file:contract', 'project/contract.docx', 'indexed'),
            (2, 'pst:primary.pst:message:1', 'current', 'indexed'),
            (3, 'pst:historical.pst:message:1', 'old', 'indexed'),
            (4, 'file:generated', 'outputs/generated.txt', 'indexed'),
            (5, 'file:scan', 'scan.pdf', 'metadata_only'),
            (6, 'file:generated-backslash', r'outputs\generated\fake.txt', 'indexed'),
            (7, 'file:generated-case', r'OUTPUTS\SE\fake.txt', 'indexed'),
            (8, 'file:generated-nested', r'project\outputs\fake.txt', 'indexed'),
        ])
        connection.execute('INSERT INTO chunks VALUES(1,1,1,?,?)', ('пункт 1', 'SMTP текст'))
    before = path.read_bytes()
    adapter = WorkIndex(path)
    assert [row['id'] for row in adapter.documents()] == [1, 2]
    assert list(adapter.pieces(1))[0]['locator'] == 'пункт 1'
    assert path.read_bytes() == before


def test_exact_binary_duplicates_share_vectors_and_preserve_both_paths(rag, tmp_path):
    first = tmp_path / 'first.txt'; second = tmp_path / 'second.txt'
    first.write_text('SMTP один и тот же оригинал', encoding='utf-8')
    second.write_bytes(first.read_bytes())
    source = rag.index_file(first, source_id='first')
    count = len(rag.vectors.points)
    duplicate = rag.index_file(second, source_id='second')
    assert duplicate['duplicate'] is True and len(rag.vectors.points) == count
    assert rag.get_source('second')['path'] == str(second)
    assert rag.get_source('first')['aliases'] == [str(second)]
    assert rag.source_passages('second')[0]['text'] == 'SMTP один и тот же оригинал'
    first.unlink()
    assert rag.search('SMTP')[0]['path'] == str(second)
    rag.delete_source('second')
    assert rag.search('SMTP') == []


def test_selected_attachment_scope_does_not_fall_back_to_other_documents(rag, tmp_path):
    first = tmp_path / 'first.txt'; second = tmp_path / 'second.txt'
    first.write_text('SMTP договор проекта', encoding='utf-8')
    second.write_text('СНИЛС приложенный отчет', encoding='utf-8')
    rag.index_file(first, source_id='first')
    rag.index_file(second, source_id='second')
    results = rag.search('проанализируй', source_ids=['second'])
    assert results and {hit['source_id'] for hit in results} == {'second'}
    assert rag.vectors.last_query['must'][-1] == {'key': 'source_id', 'match': {'any': ['second']}}
    assert rag.search('SMTP', source_ids=['missing']) == []


def test_http_encoder_preserves_unicode_offsets_and_never_switches_model(tmp_path):
    import httpx
    from desktop_rag.embedding import HTTPEncoder
    key = tmp_path / 'key'; key.write_text('a' * 40)
    encoder = HTTPEncoder('http://127.0.0.1:28868', key)
    encoder.http.close()
    calls = []
    def serve(request):
        import json
        if request.url.path == '/health':
            return httpx.Response(200, json={'ready': True, 'model': 'cuda-e5-fixed', 'dimension': 384})
        body = json.loads(request.content)
        calls.append((request.url.path, body))
        if request.url.path == '/spans':
            return httpx.Response(200, json={'model': 'cuda-e5-fixed', 'spans': [[0, len(body['text']), body['text']]]})
        return httpx.Response(200, json={'model': 'cuda-e5-fixed', 'dimension': 384,
                                        'vectors': [[0.0] * 384 for _ in body['texts']]})
    encoder.http = httpx.Client(base_url='http://127.0.0.1:28868', transport=httpx.MockTransport(serve))
    assert list(encoder.spans('СНИЛС и SMTP')) == [(0, 12, 'СНИЛС и SMTP')]
    assert len(encoder.encode(['SMTP'] * 65, query=True)) == 65
    batches = [body for path, body in calls if path == '/encode']
    assert [len(body['texts']) for body in batches] == [65]
    assert all(body['query'] is True for body in batches)
    encoder.http = httpx.Client(base_url='http://127.0.0.1:28868', transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={'model': 'different-model', 'dimension': 384, 'vectors': [[0.0] * 384]})))
    with pytest.raises(RuntimeError, match='model changed'):
        encoder.encode(['SMTP'])
    encoder.close()


def _lock_child(path, marker, timeout):
    from desktop_rag.locking import writer_file_lock
    try:
        with writer_file_lock(path, timeout):
            Path(marker).write_text('acquired')
    except TimeoutError:
        Path(marker).write_text('busy')


def test_ingestion_lock_serializes_independent_processes(tmp_path):
    import multiprocessing
    from desktop_rag.locking import writer_file_lock
    path = tmp_path / 'metadata.lock'; marker = tmp_path / 'marker'
    context = multiprocessing.get_context('spawn')
    with writer_file_lock(path):
        child = context.Process(target=_lock_child, args=(str(path), str(marker), 0.2))
        child.start(); child.join(10)
        assert child.exitcode == 0 and marker.read_text() == 'busy'
    child = context.Process(target=_lock_child, args=(str(path), str(marker), 1))
    child.start(); child.join(10)
    assert child.exitcode == 0 and marker.read_text() == 'acquired'


def test_service_writer_is_reentrant_for_lazy_initialization(rag):
    with rag._writer():
        rag.initialize()
        with rag._writer():
            assert rag._initialized


def test_corrected_ocr_text_is_not_aliased_to_an_older_same_binary_extract(rag, tmp_path):
    path = tmp_path / 'scan.pdf'; path.write_bytes(b'unchanged PDF binary')
    rag.index_text(path, 'SMTP первоначальное ошибочное распознавание', source_id='original')
    rag.index_text(path, 'SMTP первоначальное ошибочное распознавание', source_id='copy')
    assert rag._row('copy') is None  # Exact text+binary duplicate is represented by an alias.
    result = rag.index_text(path, 'СНИЛС исправленный текст', source_id='copy')
    assert result['status'] == 'ready'
    assert rag._row('copy')['extraction_key'] != rag._row('original')['extraction_key']
    assert rag.search('СНИЛС', source_ids=['copy'])[0]['text'] == 'СНИЛС исправленный текст'


def test_empty_vector_collection_invalidates_old_ready_metadata(rag, tmp_path):
    path = tmp_path / 'file.txt'; path.write_text('SMTP', encoding='utf-8')
    rag.index_file(path, source_id='file')
    replacement = RagService(rag.config, encoder=Encoder(), vector_store=Vectors())
    replacement.initialize()
    assert replacement._row('file')['status'] == 'needs_reindex'
    assert replacement.status()['published_points'] == 0


def test_reconcile_detects_only_incomplete_source_revisions(rag, tmp_path):
    first = tmp_path / 'first.txt'; second = tmp_path / 'second.txt'
    first.write_text('SMTP ' * 30, encoding='utf-8'); second.write_text('СНИЛС второй файл', encoding='utf-8')
    rag.index_file(first, source_id='first'); rag.index_file(second, source_id='second')
    lost = next(identifier for identifier, point in rag.vectors.points.items() if point['payload']['source_id'] == 'first')
    del rag.vectors.points[lost]
    result = rag.reconcile_sources()
    assert result == {'checked': 2, 'invalidated': ['first']}
    assert rag._row('first')['status'] == 'needs_reindex' and rag._row('second')['status'] == 'ready'


def test_existing_qdrant_payload_indexes_are_not_recreated(rag):
    import httpx
    from desktop_rag.qdrant import QdrantStore
    store = QdrantStore(rag.config)
    store.http.close(); calls = []
    fields = ('source_id', 'revision', 'model', 'visibility', 'owner_id', 'mail_source', 'min_role')
    def serve(request):
        calls.append(request.method)
        return httpx.Response(200, json={'result': {
            'config': {'params': {'vectors': {'size': 384, 'distance': 'Cosine'}}},
            'payload_schema': dict({field: {'data_type': 'keyword'} for field in (*fields, 'evidence_kind')},
                                   position={'data_type': 'integer'}, text={'data_type': 'text'}, published={'data_type': 'bool'})}})
    store.http = httpx.Client(base_url='http://127.0.0.1:26333', transport=httpx.MockTransport(serve))
    assert store.ensure() == {'created': False}
    assert calls == ['GET']
    store.close()


def test_repaired_canonical_can_become_an_alias_without_a_stale_row_shadow(rag, tmp_path):
    first = tmp_path / 'first.txt'; second = tmp_path / 'second.txt'
    first.write_text('SMTP восстановленный оригинал', encoding='utf-8'); second.write_bytes(first.read_bytes())
    rag.index_file(first, source_id='first')
    with rag.db() as connection:
        connection.execute("UPDATE sources SET status='needs_reindex' WHERE source_id='first'")
    rag.index_file(second, source_id='second')
    result = rag.index_file(first, source_id='first')
    assert result['duplicate'] is True
    assert rag.get_source('first')['canonical_id'] == 'second'
    assert rag.search('SMTP', source_ids=['first'])[0]['source_id'] == 'first'


def test_pst_attachments_inherit_owner_scope(rag, tmp_path):
    path = tmp_path / 'mail-attachment.txt'; path.write_text('SMTP рабочее вложение', encoding='utf-8')
    source = rag._prepare(path, source_id='attachment', kind='attachment', mail_source='primary.pst')
    rag._index(source, [{'locator': 'вложение', 'text': 'SMTP рабочее вложение'}])
    assert rag.search('SMTP', user_role='guest') == []
    assert rag.search('SMTP', user_role='owner')


def test_backend_failure_does_not_advance_the_work_cursor(rag, monkeypatch):
    from desktop_rag.errors import BackendUnavailable
    import desktop_rag.service as module
    class Adapter:
        def __init__(self, path): pass
        def documents(self, *args):
            yield {'id': 1}
            yield {'id': 2}
    monkeypatch.setattr(module, 'WorkIndex', Adapter)
    def unavailable(*args): raise BackendUnavailable('GPU unavailable')
    monkeypatch.setattr(rag, 'index_document', unavailable)
    with pytest.raises(BackendUnavailable):
        rag.index_work_index()
    with rag.db() as connection:
        assert connection.execute("SELECT value FROM state WHERE key='work_cursor'").fetchone() is None
        assert connection.execute("SELECT count(*) FROM events WHERE action='source_error'").fetchone()[0] == 0
    def extraction(document, adapter):
        if document['id'] == 1: raise ValueError('Unsupported source format')
        return {'status': 'ready', 'points': 1}
    monkeypatch.setattr(rag, 'index_document', extraction)
    result = rag.index_work_index()
    assert result['errors'] == 1 and result['indexed'] == 1 and result['after'] == 2
    with rag.db() as connection:
        assert connection.execute("SELECT value FROM state WHERE key='work_cursor'").fetchone()[0] == '2'


def test_generic_rare_identifier_ranking_precedes_source_diversity():
    from desktop_rag.ranking import rerank, technical_anchors
    candidates = [{'source_id': 'same-doc', 'title': 'Техническое задание', 'text': 'Исполнитель должен обработать заявку.', 'score': 0.90 - index * 0.001} for index in range(20)]
    candidates[11]['text'] = 'Исполнитель обеспечивает сервер SMTP и предоставляет спецификацию ресурсов.'
    ranked = rerank('Что должен обеспечить исполнитель по SMTP-серверу?', candidates, Encoder(), 'lexical')
    assert 'SMTP' in ranked[0]['text']
    assert technical_anchors('Покажи СНИЛС, ISO и письмо №965 за 2026 год') == ['снилс', 'iso', '965']


def test_backend_upload_failure_is_not_persisted_as_a_document_error(rag, tmp_path):
    path = tmp_path / 'good-source.txt'; path.write_text('SMTP исходный текст', encoding='utf-8')
    rag.vectors.fail_upload = True
    with pytest.raises(RuntimeError, match='Qdrant'):
        rag.index_file(path, source_id='good')
    assert rag._row('good') is None


def test_generated_work_index_entry_is_hidden_but_explicit_upload_is_allowed(rag, tmp_path):
    folder = tmp_path / 'outputs'; folder.mkdir()
    path = folder / 'report.txt'; path.write_text('SMTP отчет пользователя', encoding='utf-8')
    rag.index_text(path, 'SMTP копия проекта', source_id='wk_9', kind='document')
    assert rag.search('SMTP', source_ids=['wk_9']) == []
    with pytest.raises(PermissionError):
        rag.get_source('wk_9')
    rag.index_text(path, 'SMTP загруженный пользователем отчет', source_id='upload_9', kind='upload')
    assert rag.search('SMTP', source_ids=['upload_9'])
