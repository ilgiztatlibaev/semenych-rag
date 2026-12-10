import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
import itertools
import math
import time
from pathlib import Path
import sqlite3
import threading
import uuid

from .config import RagConfig
from .embedding import OnnxEncoder, HTTPEncoder
from .qdrant import QdrantStore
from .locking import writer_file_lock
from .ranking import technical_anchors, rerank
from .errors import BackendUnavailable, is_backend_failure
from .pipeline import PreparedGroups, UploadPipeline
from .sources import WorkIndex, checked_path, sensitive_path, generated_path, sha_file, extract_file, discover_files, PRIMARY_PST, extractor_version


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest_text(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


class SourceBusy(TimeoutError):
    pass


class RagService:
    def __init__(self, config=None, *, encoder=None, vector_store=None):
        self.config = config or RagConfig.from_env()
        self.config.data.mkdir(parents=True, exist_ok=True)
        self.database = self.config.data / 'rag-metadata.sqlite3'
        self.encoder = encoder or (HTTPEncoder(self.config.embedding_url, self.config.embedding_key_file)
                                   if self.config.encoder_backend == 'http'
                                   else OnnxEncoder(self.config.model, self.config.threads))
        self.vectors = vector_store or QdrantStore(self.config)
        self._write_lock = threading.RLock()
        self._writer_state = threading.local()
        self._initialized = False
        self._read_initialized = False
        self._source_locks = {}
        with self.db() as connection:
            connection.executescript('''
                CREATE TABLE IF NOT EXISTS sources(
                    source_id TEXT PRIMARY KEY,path TEXT NOT NULL,title TEXT NOT NULL,kind TEXT NOT NULL,
                    sha256 TEXT NOT NULL,revision TEXT NOT NULL DEFAULT '',model TEXT NOT NULL DEFAULT '',
                    visibility TEXT NOT NULL DEFAULT 'shared',owner_id TEXT,min_role TEXT NOT NULL DEFAULT 'guest',
                    mail_source TEXT NOT NULL DEFAULT '',original_available INTEGER NOT NULL DEFAULT 1,
                    size INTEGER NOT NULL DEFAULT 0,mtime_ns INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending',point_count INTEGER NOT NULL DEFAULT 0,
                    error TEXT,indexed_at TEXT,document_id INTEGER,logical_path TEXT NOT NULL DEFAULT '');
                CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,at TEXT,action TEXT,source_id TEXT,detail TEXT);
                CREATE TABLE IF NOT EXISTS aliases(alias_id TEXT PRIMARY KEY,canonical_id TEXT NOT NULL,body TEXT NOT NULL,created_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS aliases_canonical_id ON aliases(canonical_id);
                CREATE INDEX IF NOT EXISTS sources_document_id ON sources(document_id);
                CREATE TABLE IF NOT EXISTS ingestions(
                    source_id TEXT PRIMARY KEY,revision TEXT NOT NULL,source_json TEXT NOT NULL,
                    next_piece INTEGER NOT NULL DEFAULT 0,next_offset INTEGER NOT NULL DEFAULT 0,
                    points INTEGER NOT NULL DEFAULT 0,status TEXT NOT NULL DEFAULT 'paused',updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS publication_inflight(
                    source_id TEXT PRIMARY KEY,revision TEXT NOT NULL);
            ''')
            if 'extraction_key' not in {row['name'] for row in connection.execute('PRAGMA table_info(sources)')}:
                connection.execute("ALTER TABLE sources ADD COLUMN extraction_key TEXT NOT NULL DEFAULT ''")
            if 'evidence_kind' not in {row['name'] for row in connection.execute('PRAGMA table_info(sources)')}:
                connection.execute("ALTER TABLE sources ADD COLUMN evidence_kind TEXT NOT NULL DEFAULT 'source'")

    @classmethod
    def from_env(cls):
        return cls(RagConfig.from_env())

    @contextlib.contextmanager
    def db(self):
        connection = sqlite3.connect(self.database, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA busy_timeout=30000')
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self, read_only=False):
        if read_only:
            if self._initialized or self._read_initialized:
                return
            # Searching an existing collection never waits behind an ingesting file.
            identity = self.encoder.identity
            with self.db() as connection:
                previous = connection.execute("SELECT value FROM state WHERE key='embedding_model'").fetchone()
            if previous and previous[0] != identity:
                raise BackendUnavailable('Embedding model changed; use a new collection and metadata directory')
            self._read_initialized = True
            return
        if self._initialized:
            return
        with self._writer():
            if not self._initialized:
                ensured = self.vectors.ensure(self.encoder.dimension) or {}
                identity = self.encoder.identity
                with self.db() as connection:
                    previous = connection.execute("SELECT value FROM state WHERE key='embedding_model'").fetchone()
                    if previous and previous[0] != identity:
                        raise BackendUnavailable('Embedding model changed; use a new collection and metadata directory')
                    published = connection.execute("SELECT count(*) FROM sources WHERE status='ready'").fetchone()[0]
                    empty = bool(published and self.vectors.info().get('points_count') == 0)
                    if published and (ensured.get('created') or empty):
                        connection.execute("UPDATE sources SET status='needs_reindex',error='vector_collection_reset' WHERE status='ready'")
                        connection.execute('INSERT OR REPLACE INTO state VALUES(?,?)', ('work_cursor', '0'))
                        connection.execute('INSERT INTO events(at,action,source_id,detail) VALUES(?,?,?,?)',
                                           (stamp(), 'collection_reset_detected', '', str(published)))
                    connection.execute('INSERT OR REPLACE INTO state VALUES(?,?)', ('embedding_model', identity))
                self._initialized = True

    @contextlib.contextmanager
    def _writer(self):
        # Schema/publication maintenance only; extraction and inference never hold it.
        with self._write_lock:
            depth = getattr(self._writer_state, 'depth', 0)
            if depth:
                self._writer_state.depth = depth + 1
                try:
                    yield
                finally:
                    self._writer_state.depth -= 1
            else:
                timeout = float(os.environ.get('RAG_WRITE_LOCK_TIMEOUT', '120'))
                with writer_file_lock(self.config.data / 'metadata.lock', timeout):
                    self._writer_state.depth = 1
                    try:
                        yield
                    finally:
                        self._writer_state.depth = 0

    @contextlib.contextmanager
    def _source_writer(self, source_id):
        with self._write_lock:
            lock = self._source_locks.setdefault(source_id, threading.RLock())
        if not lock.acquire(timeout=2):
            raise SourceBusy('This source is already being indexed')
        try:
            with contextlib.ExitStack() as stack:
                try:
                    stack.enter_context(writer_file_lock(self.config.data / ('source-' + digest_text(source_id) + '.lock'), 2))
                except TimeoutError as error:
                    raise SourceBusy('This source is already being indexed') from error
                yield
        finally:
            lock.release()

    def _row(self, source_id):
        with self.db() as connection:
            result = connection.execute('SELECT * FROM sources WHERE source_id=?', (source_id,)).fetchone()
            return dict(result) if result else None

    def _lookup_source(self, source_id):
        row = self._row(source_id)
        with self.db() as connection:
            if row is None:
                alias = connection.execute('SELECT canonical_id,body FROM aliases WHERE alias_id=?', (source_id,)).fetchone()
                if not alias:
                    return None
                canonical = connection.execute('SELECT * FROM sources WHERE source_id=?', (alias['canonical_id'],)).fetchone()
                if not canonical:
                    return None
                row = dict(canonical)
                row.update(json.loads(alias['body']))
                row['source_id'] = source_id
                row['canonical_id'] = alias['canonical_id']
                return row
            # One missing/changed duplicate path does not invalidate another exact copy.
            if row['status'] == 'ready' and not self._file_current(row):
                for alias in connection.execute('SELECT body FROM aliases WHERE canonical_id=? ORDER BY created_at', (source_id,)):
                    candidate = dict(row, **json.loads(alias['body']))
                    candidate['source_id'] = source_id
                    if self._file_current(candidate):
                        return candidate
            return row

    def _duplicate_source(self, source, identity):
        if not source['original_available'] or source['kind'] == 'email':
            return None
        with self.db() as connection:
            rows = connection.execute("""SELECT * FROM sources WHERE sha256=? AND model=? AND kind=?
                        AND visibility=? AND owner_id IS ? AND min_role=? AND extraction_key=? AND evidence_kind=? AND status='ready' AND source_id!=?
                        ORDER BY indexed_at LIMIT 32""", (source['sha256'], identity, source['kind'], source['visibility'],
                        source['owner_id'], source['min_role'], source['extraction_key'], source.get('evidence_kind', 'source'), source['source_id'])).fetchall()
            for candidate in rows:
                if self._file_current(dict(candidate)):
                    # Preserve every location while indexing the exact binary artifact once.
                    body = {key: value for key, value in source.items() if key != 'revision_hint'}
                    connection.execute('INSERT OR REPLACE INTO aliases VALUES(?,?,?,?)',
                                       (source['source_id'], candidate['source_id'], json.dumps(body, ensure_ascii=False), stamp()))
                    # A repaired/reindexed duplicate may previously have been a canonical row.
                    # Move its locations as one group, so a stale row cannot shadow the alias.
                    connection.execute('UPDATE aliases SET canonical_id=? WHERE canonical_id=?',
                                       (candidate['source_id'], source['source_id']))
                    connection.execute('DELETE FROM sources WHERE source_id=?', (source['source_id'],))
                    return dict(candidate)
        return None

    @staticmethod
    def _allowed(row, role, user_id):
        if role not in ('owner', 'member', 'guest'):
            return False
        if row.get('min_role') == 'owner' and role != 'owner':
            return False
        # Owner status does not automatically expose somebody else's private files.
        return row.get('visibility') != 'private' or bool(user_id and row.get('owner_id') == user_id)

    def _file_current(self, row, verify_hash=False):
        if not row['original_available']:
            return True
        try:
            path = checked_path(row['path'], self.config.work_root)
            stat = path.stat()
            if stat.st_size != row['size'] or stat.st_mtime_ns != row['mtime_ns']:
                return False
            return not verify_hash or sha_file(path) == row['sha256']
        except (OSError, ValueError):
            return False

    def get_source(self, source_id, user_role='owner', user_id=None, verify_hash=True):
        row = self._lookup_source(source_id)
        if not row or row['status'] != 'ready' or not self._allowed(row, user_role, user_id):
            raise PermissionError('Source is unavailable in this scope')
        if source_id.startswith('wk_') and (generated_path(row['path']) or generated_path(row['logical_path'])):
            raise PermissionError('Generated workspace is not an original corpus source')
        if not self._file_current(row, verify_hash):
            raise FileNotFoundError('Source changed or is unavailable; reindex required')
        result = dict(row)
        if not row['original_available']:
            result['path'] = None  # A PST archive is never served as an individual email.
        result['id'] = source_id
        result['original_available'] = bool(row['original_available'])
        with self.db() as connection:
            canonical = row.get('canonical_id', source_id)
            result['aliases'] = [json.loads(item['body'])['logical_path'] or json.loads(item['body'])['path']
                                 for item in connection.execute('SELECT body FROM aliases WHERE canonical_id=?', (canonical,))]
        return result

    def _prepare(self, path, source_id=None, title=None, kind='document', user_id=None,
                 visibility='shared', sha256=None, original_available=True, document_id=None,
                 logical_path='', mail_source='', revision_hint='', evidence_kind='source'):
        if visibility not in ('shared', 'private') or visibility == 'private' and not user_id:
            raise ValueError('Private sources require an owner')
        if evidence_kind not in ('source', 'generated_draft', 'generated_summary'):
            raise ValueError('Invalid evidence kind')
        actual = checked_path(path, self.config.work_root)
        stat = actual.stat()
        source_id = source_id or 'file_' + digest_text(str(actual).casefold())[:32]
        if not isinstance(source_id, str) or not source_id or len(source_id) > 160:
            raise ValueError('Invalid source id')
        return {
            'source_id': source_id, 'path': str(actual), 'title': str(title or actual.name)[:500],
            'kind': kind, 'sha256': sha256 or sha_file(actual),
            'visibility': visibility, 'owner_id': user_id,
            'min_role': 'owner' if kind == 'email' or mail_source or sensitive_path(actual) else 'guest',
            'mail_source': mail_source, 'original_available': int(original_available),
            'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
            'document_id': document_id, 'logical_path': logical_path,
            'revision_hint': revision_hint,
            'evidence_kind': evidence_kind,
            'extraction_key': 'file-extractor-v1:' + str(sha256 or '') + ':' + Path(title or actual.name).suffix.casefold(),
        }

    @staticmethod
    def _revision_filter(source_id, revision):
        return {'must': [{'key': 'source_id', 'match': {'value': source_id}},
                         {'key': 'revision', 'match': {'value': revision}}]}

    def _checkpoint(self, source, revision, count, next_piece, next_offset, progress=None):
        with self.db() as connection:
            connection.execute('INSERT OR REPLACE INTO ingestions VALUES(?,?,?,?,?,?,?,?)', (
                source['source_id'], revision, json.dumps(source, ensure_ascii=False),
                next_piece, next_offset, count, 'paused', stamp()))
        if progress:
            progress({'phase': 'embedding', 'source_id': source['source_id'], 'points': count,
                      'next_piece': next_piece, 'updated_at': stamp()})

    def pending_ingestions(self, limit=100):
        with self.db() as connection:
            rows = connection.execute('SELECT * FROM ingestions ORDER BY updated_at LIMIT ?',
                                      (max(1, min(int(limit), 10000)),)).fetchall()
        return [dict(row, source=json.loads(row['source_json'])) for row in rows]

    def _piece_stream(self, source, revision, pieces, next_piece, next_offset, progress):
        # Spooling large tables makes a later quantum seek directly to a byte offset;
        # openpyxl/XML and tokenization of prior blocks are not repeated on resume.
        suffix = (Path(source['path']).suffix or Path(source['title']).suffix).casefold()
        use_spool = suffix in ('.xlsx', '.xls') and source['size'] >= 2 * 1024 * 1024
        if use_spool:
            folder = self.config.data / 'spool'; folder.mkdir(exist_ok=True)
            target = folder / (digest_text(source['source_id']) + '-' + revision + '.jsonl')
            if not target.is_file():
                temporary = target.with_suffix('.tmp')
                try:
                    with temporary.open('wb') as stream:
                        for ordinal, piece in enumerate(pieces):
                            stream.write(json.dumps(piece, ensure_ascii=False).encode('utf-8') + b'\n')
                            if progress and ordinal % 128 == 0:
                                progress({'phase': 'extracting', 'source_id': source['source_id'],
                                          'extracted_blocks': ordinal + 1, 'updated_at': stamp()})
                        stream.flush(); os.fsync(stream.fileno())
                    # Reject a source edited during extraction rather than caching stale text.
                    if not self._file_current(source, verify_hash=True):
                        raise ValueError('Source changed during extraction')
                    temporary.replace(target)
                finally:
                    if temporary.exists(): temporary.unlink()
            with target.open('rb') as stream:
                stream.seek(next_offset)
                ordinal = next_piece
                while line := stream.readline():
                    yield ordinal, json.loads(line), stream.tell()
                    ordinal += 1
        else:
            for ordinal, piece in enumerate(pieces):
                if ordinal >= next_piece:
                    yield ordinal, piece, 0

    def _index(self, source, pieces, *, max_points=None, time_budget=None, progress=None):
        try:
            return self._index_quantum(source, pieces, max_points=max_points, time_budget=time_budget, progress=progress)
        except SourceBusy:
            with self.db() as connection:
                checkpoint = connection.execute('SELECT points FROM ingestions WHERE source_id=?', (source['source_id'],)).fetchone()
            return {'source_id': source['source_id'], 'status': 'deferred',
                    'points': checkpoint['points'] if checkpoint else 0, 'new_points': 0, 'busy': True}

    def _index_quantum(self, source, pieces, *, max_points=None, time_budget=None, progress=None):
        self.initialize()
        started = time.monotonic()
        if max_points is not None and int(max_points) < 1:
            raise ValueError('max_points must be positive')
        if time_budget is not None and float(time_budget) <= 0:
            raise ValueError('time_budget must be positive')
        identity = self.encoder.identity
        source = dict(source)
        signature = {'sha256': source['sha256'], 'hint': source.pop('revision_hint', ''),
                     'model': identity, 'tokens': self.config.chunk_tokens, 'overlap': self.config.overlap_tokens,
                     'chunk_schema': 'rag-passage-v2', 'extraction_key': source.get('extraction_key', ''),
                     'visibility': source['visibility'], 'owner_id': source['owner_id'], 'min_role': source['min_role']}
        if source.get('evidence_kind', 'source') != 'source':
            signature['evidence_kind'] = source['evidence_kind']
        revision = digest_text(json.dumps(signature, sort_keys=True, ensure_ascii=False))
        with self._source_writer(source['source_id']):
            previous = self._row(source['source_id'])
            if (previous and previous['status'] == 'ready' and previous['revision'] == revision
                    and previous['path'] == source['path'] and self._file_current(previous)):
                return {'source_id': source['source_id'], 'status': 'unchanged', 'points': previous['point_count']}
            if previous and previous['status'] == 'ready' and not self._file_current(previous):
                # The old bytes cannot be cited after an in-place source edit. Keep
                # their vectors for rollback, but do not let them occupy ANN slots.
                self.vectors.set_payload({'published': False}, self._revision_filter(source['source_id'], previous['revision']))
                with self.db() as connection:
                    connection.execute("UPDATE sources SET status='needs_reindex',error='source_changed' WHERE source_id=?",
                                       (source['source_id'],))
            with self._writer():
                duplicate = self._duplicate_source(source, identity)
                if duplicate:
                    self.vectors.delete_source(source['source_id'])
                    with self.db() as connection:
                        connection.execute('DELETE FROM ingestions WHERE source_id=?', (source['source_id'],))
                        connection.execute('DELETE FROM publication_inflight WHERE source_id=?', (source['source_id'],))
                    return {'source_id': source['source_id'], 'canonical_source_id': duplicate['source_id'],
                            'status': 'unchanged', 'duplicate': True, 'points': 0}
            with self.db() as connection:
                checkpoint = connection.execute('SELECT * FROM ingestions WHERE source_id=?', (source['source_id'],)).fetchone()
            if checkpoint and checkpoint['revision'] != revision:
                self.vectors.delete_revision(source['source_id'], checkpoint['revision'])
                with self.db() as connection:
                    connection.execute('DELETE FROM publication_inflight WHERE source_id=?', (source['source_id'],))
                checkpoint = None
            count = checkpoint['points'] if checkpoint else 0
            next_piece = checkpoint['next_piece'] if checkpoint else 0
            next_offset = checkpoint['next_offset'] if checkpoint else 0
            resumed_points = count
            pending = []
            self._checkpoint(source, revision, count, next_piece, next_offset, progress)
            try:
                stream = self._piece_stream(source, revision, pieces, next_piece, next_offset, progress)
                # Prepare just one group ahead while CUDA encodes the current
                # group and Qdrant writes the previous batch. Point identity,
                # passage boundaries and durable checkpoints remain unchanged.
                def prepare(group):
                    texts = [piece.get('text', '') for _, piece, _ in group]
                    if hasattr(self.encoder, 'spans_many'):
                        spans = self.encoder.spans_many(texts, self.config.chunk_tokens, self.config.overlap_tokens)
                    else:
                        spans = [list(self.encoder.spans(text, self.config.chunk_tokens, self.config.overlap_tokens))
                                 if isinstance(text, str) and text.strip() else [] for text in texts]
                    if len(spans) != len(group):
                        raise BackendUnavailable('Tokenizer batch length mismatch')
                    return spans

                try:
                    with PreparedGroups(itertools.batched(stream, 16), prepare,
                                        self.config.ingestion_pipeline) as groups, \
                         UploadPipeline(self.encoder, self.vectors, self.config.ingestion_pipeline) as uploader:
                        for group, spans in groups:
                            for (ordinal, piece, offset_after), part_spans in zip(group, spans):
                                locator = str(piece.get('locator') or 'текст')[:1000]
                                for start, end, passage in part_spans:
                                    point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, '|'.join([
                                        source['source_id'], revision, str(ordinal), str(start), str(end), digest_text(passage)])))
                                    payload = {key: source[key] for key in ('source_id', 'title', 'kind', 'sha256', 'visibility',
                                                                            'owner_id', 'min_role', 'mail_source', 'logical_path')}
                                    payload.update(revision=revision, model=identity, text=passage, locator=locator,
                                                   offset=start, end_offset=end, ordinal=ordinal, position=count + len(pending),
                                                   published=False, evidence_kind=source.get('evidence_kind', 'source'),
                                                   source_status='catalog_only' if source['kind'] == 'archive' else 'text')
                                    pending.append({'id': point_id, 'payload': payload,
                                                    'embedding_text': source['title'][:140] + '\n' + passage})
                                    if len(pending) >= self.config.batch_size:
                                        uploader.upload(pending); count += len(pending); pending = []
                                next_piece, next_offset = ordinal + 1, offset_after
                            if pending:
                                uploader.upload(pending); count += len(pending); pending = []
                            # No offset advances beyond a write acknowledged by
                            # Qdrant. A crash can replay deterministic IDs safely.
                            uploader.drain()
                            self._checkpoint(source, revision, count, next_piece, next_offset, progress)
                            deferred = ((max_points is not None and count - resumed_points >= int(max_points))
                                        or (time_budget is not None and time.monotonic() - started >= float(time_budget)))
                            if deferred:
                                return {'source_id': source['source_id'], 'status': 'deferred', 'points': count,
                                        'new_points': count - resumed_points, 'next_piece': next_piece, 'revision': revision}
                finally:
                    # The preparation thread has settled before generator close.
                    try:
                        stream.close()
                    finally:
                        close_pieces = getattr(pieces, 'close', None)
                        if close_pieces:
                            close_pieces()
                if not count:
                    raise ValueError('No extracted text; OCR or supported extraction is required')
                if not self._file_current(source, verify_hash=True):
                    raise ValueError('Source changed during indexing')
                # Large-table publication is bounded and does not hold the
                # global metadata lock. Until every page completes, read-side
                # source/revision validation rejects the staged revision.
                filters = self._revision_filter(source['source_id'], revision)
                with self.db() as connection:
                    connection.execute('INSERT OR REPLACE INTO publication_inflight VALUES(?,?)',
                                       (source['source_id'], revision))
                if hasattr(self.vectors, 'publish_revision'):
                    applied = self.vectors.publish_revision(filters, count)
                    if applied != count:
                        raise BackendUnavailable('Publication point count mismatch')
                elif hasattr(self.vectors, 'set_payload_batched'):
                    applied = self.vectors.set_payload_batched({'published': True}, filters)
                    if applied != count:
                        raise BackendUnavailable('Publication point count mismatch')
                else:
                    self.vectors.set_payload({'published': True}, filters)
                # Only the short metadata transaction blocks other writers.
                with self._writer():
                    saved = dict(source, revision=revision, model=identity, status='ready', point_count=count,
                                 error=None, indexed_at=stamp())
                    with self.db() as connection:
                        columns = list(saved)
                        connection.execute('DELETE FROM aliases WHERE alias_id=?', (source['source_id'],))
                        connection.execute('INSERT OR REPLACE INTO sources(' + ','.join(columns) + ') VALUES(' + ','.join('?' for _ in columns) + ')',
                                           [saved[key] for key in columns])
                        connection.execute('DELETE FROM ingestions WHERE source_id=?', (source['source_id'],))
                        connection.execute('DELETE FROM publication_inflight WHERE source_id=?', (source['source_id'],))
                        connection.execute('INSERT INTO events(at,action,source_id,detail) VALUES(?,?,?,?)',
                                           (stamp(), 'indexed', source['source_id'], str(count)))
                    self.vectors.delete_source(source['source_id'], except_revision=revision)
                if progress:
                    progress({'phase': 'published', 'source_id': source['source_id'], 'points': count, 'updated_at': stamp()})
                return {'source_id': source['source_id'], 'status': 'ready', 'points': count,
                        'new_points': count - resumed_points}
            except BaseException as error:
                if not is_backend_failure(error) and not isinstance(error, (KeyboardInterrupt, SystemExit, GeneratorExit)):
                    # A deterministic document failure removes its staged revision, never the old published one.
                    self.vectors.delete_revision(source['source_id'], revision)
                    with self.db() as connection:
                        connection.execute('DELETE FROM ingestions WHERE source_id=?', (source['source_id'],))
                        connection.execute('DELETE FROM publication_inflight WHERE source_id=?', (source['source_id'],))
                        if not previous or previous['status'] != 'ready':
                            saved = dict(source, revision='', model=identity, status='error', point_count=0,
                                         error=type(error).__name__, indexed_at=stamp())
                            columns = list(saved)
                            connection.execute('INSERT OR REPLACE INTO sources(' + ','.join(columns) + ') VALUES(' + ','.join('?' for _ in columns) + ')',
                                               [saved[key] for key in columns])
                # Backend errors preserve the last durable checkpoint for a retry.
                raise

    def _upload(self, pending):
        values = self.encoder.encode([point.pop('embedding_text') for point in pending])
        if len(values) != len(pending):
            raise ValueError('Embedding batch length mismatch')
        self.vectors.upsert([dict(point, vector=vector) for point, vector in zip(pending, values)])

    def index_file(self, path, source_id=None, title=None, kind='upload', user_id=None, visibility='shared',
                   *, evidence_kind='source', max_points=None, time_budget=None, progress=None):
        source = self._prepare(path, source_id, title, kind, user_id, visibility, evidence_kind=evidence_kind)
        suffix = (Path(source['path']).suffix or Path(title or '').suffix).casefold()
        source['extraction_key'] = extractor_version(suffix) + ':' + source['sha256'] + ':' + suffix
        return self._index(source, extract_file(source['path'], title), max_points=max_points,
                           time_budget=time_budget, progress=progress)

    def index_text(self, path, text, source_id=None, title=None, kind='upload', user_id=None, visibility='shared',
                   *, evidence_kind='source', max_points=None, time_budget=None, progress=None):
        pieces = [{'locator': 'извлечённый текст', 'text': text}] if isinstance(text, str) else text
        if not isinstance(pieces, (list, tuple)):
            raise ValueError('Expected extracted text or passage records')
        source = self._prepare(path, source_id, title, kind, user_id, visibility,
                               revision_hint=digest_text(json.dumps(pieces, ensure_ascii=False, sort_keys=True)),
                               evidence_kind=evidence_kind)
        source['extraction_key'] = 'extracted-text-v1:' + digest_text(json.dumps(pieces, ensure_ascii=False, sort_keys=True))
        return self._index(source, iter(pieces), max_points=max_points, time_budget=time_budget, progress=progress)

    def index_document(self, document, adapter=None, *, max_points=None, time_budget=None, progress=None):
        adapter = adapter or WorkIndex(self.config.work_index)
        if generated_path(document['relative_path']) or generated_path(document['physical_path']):
            raise ValueError('Generated workspace is not an original corpus source')
        is_pst = document['source_key'].startswith('pst:')
        pst_email = is_pst and document['kind'] == 'email'
        signature = document.get('sha256') or ''
        hasher = hashlib.sha256()
        for piece in adapter.pieces(document['id']):
            hasher.update(json.dumps(piece, ensure_ascii=False, sort_keys=True).encode())
        if pst_email:
            signature = hasher.hexdigest()
        source = self._prepare(
            document['physical_path'], source_id='wk_' + str(document['id']),
            title=document['title'] or Path(document['relative_path']).name,
            kind=document['kind'], sha256=signature or None, original_available=not pst_email,
            document_id=document['id'], logical_path=document['relative_path'],
            mail_source=PRIMARY_PST if is_pst else '', revision_hint=document.get('indexed_at', ''),
        )
        source['extraction_key'] = 'prepared-text-v1:' + hasher.hexdigest()
        # Prepared extraction may be stale; do not bind old text to a modified original.
        if not pst_email and (document.get('size') != source['size'] or document.get('mtime_ns') != source['mtime_ns']):
            # Keep mail-owner restrictions and the prepared source ID when a raw
            # attachment changed; a generic index_file call would lose mail_source.
            source['sha256'] = sha_file(source['path'])
            source['revision_hint'] = ''
            suffix = (Path(source['path']).suffix or Path(source['title']).suffix).casefold()
            source['extraction_key'] = extractor_version(suffix) + ':' + source['sha256'] + ':' + suffix
            return self._index(source, extract_file(source['path'], source['title']), max_points=max_points,
                               time_budget=time_budget, progress=progress)
        return self._index(source, adapter.pieces(document['id']), max_points=max_points,
                           time_budget=time_budget, progress=progress)

    def index_work_index(self, limit=None, after=0, path_contains=None, resume=False):
        adapter = WorkIndex(self.config.work_index)
        if resume and not after and not path_contains:
            with self.db() as connection:
                row = connection.execute("SELECT value FROM state WHERE key='work_cursor'").fetchone()
                after = int(row[0]) if row else 0
        report = {'indexed': 0, 'unchanged': 0, 'errors': 0, 'points': 0, 'after': after}
        for document in adapter.documents(after, limit, path_contains):
            try:
                result = self.index_document(document, adapter)
                report['unchanged' if result['status'] == 'unchanged' else 'indexed'] += 1
                report['points'] += result['points']
            except Exception as error:
                if is_backend_failure(error):
                    raise
                report['errors'] += 1
                with self.db() as connection:
                    connection.execute('INSERT INTO events(at,action,source_id,detail) VALUES(?,?,?,?)',
                                       (stamp(), 'source_error', 'wk_' + str(document['id']), type(error).__name__))
            report['after'] = document['id']
            if not path_contains:
                with self.db() as connection:
                    connection.execute('INSERT OR REPLACE INTO state VALUES(?,?)', ('work_cursor', str(document['id'])))
        with self.db() as connection:
            connection.execute('INSERT OR REPLACE INTO state VALUES(?,?)', ('last_work_batch', json.dumps(dict(report, at=stamp()))))
        return report

    def index_new_files(self, limit=None):
        adapter = WorkIndex(self.config.work_index)
        known = adapter.known_paths() if self.config.work_index.exists() else {}
        report = {'indexed': 0, 'unchanged': 0, 'errors': 0}
        for path in discover_files(self.config.work_root):
            stat = path.stat()
            previous = known.get(str(path).casefold())
            if previous == (stat.st_size, stat.st_mtime_ns):
                continue
            try:
                result = self.index_file(path, kind='document')
                report['unchanged' if result['status'] == 'unchanged' else 'indexed'] += 1
            except Exception as error:
                if is_backend_failure(error):
                    raise
                report['errors'] += 1
            if limit is not None and report['indexed'] + report['unchanged'] + report['errors'] >= limit:
                break
        return report

    def delete_source(self, source_id):
        with self._source_writer(source_id), self._writer():
            with self.db() as connection:
                alias = connection.execute('SELECT canonical_id FROM aliases WHERE alias_id=?', (source_id,)).fetchone()
                if alias and not connection.execute('SELECT source_id FROM sources WHERE source_id=?', (source_id,)).fetchone():
                    connection.execute('DELETE FROM aliases WHERE alias_id=?', (source_id,))
                    return {'source_id': source_id, 'status': 'deleted', 'duplicate_location_only': True}
            # Hide first; failed remote deletion cannot make the source visible again.
            with self.db() as connection:
                connection.execute("UPDATE sources SET status='deleted' WHERE source_id=?", (source_id,))
                connection.execute('DELETE FROM ingestions WHERE source_id=?', (source_id,))
                connection.execute('DELETE FROM publication_inflight WHERE source_id=?', (source_id,))
            self.vectors.delete_source(source_id)
        return {'source_id': source_id, 'status': 'deleted'}

    def set_evidence_kind(self, source_id, evidence_kind):
        if evidence_kind not in ('source', 'generated_draft', 'generated_summary'):
            raise ValueError('Invalid evidence kind')
        # Migration scans mostly unchanged uploads. A read-only no-op must not
        # queue behind publication of an unrelated large document.
        source = self._lookup_source(source_id)
        if not source or source['status'] != 'ready':
            return {'exists': False, 'updated': False}
        canonical = source.get('canonical_id', source_id)
        canonical_row = self._row(canonical)
        current_kind = (canonical_row or {}).get('evidence_kind', 'source')
        if canonical != source_id and current_kind != evidence_kind:
            return {'exists': False, 'updated': False}
        if current_kind == evidence_kind:
            return {'exists': True, 'updated': False}
        with self._writer():
            source = self._lookup_source(source_id)
            if not source or source['status'] != 'ready':
                return {'exists': False, 'updated': False}
            canonical = source.get('canonical_id', source_id)
            canonical_row = self._row(canonical)
            if canonical != source_id and canonical_row.get('evidence_kind', 'source') != evidence_kind:
                # Reindex this alias as a separate provenance scope; do not relabel an original.
                return {'exists': False, 'updated': False}
            if canonical_row.get('evidence_kind', 'source') == evidence_kind:
                return {'exists': True, 'updated': False}
            self.vectors.set_payload({'evidence_kind': evidence_kind},
                                     {'must': [{'key': 'source_id', 'match': {'value': canonical}}]})
            with self.db() as connection:
                connection.execute('UPDATE sources SET evidence_kind=? WHERE source_id=?', (evidence_kind, canonical))
            return {'exists': True, 'updated': True}

    def reconcile_publication(self, cleanup=False):
        """One-off migration/repair. Stop ingesting workers before calling globally.

        Existing committed revisions receive the published flag. Staged/error/old
        points stay invisible; cleanup retains resumable checkpoint revisions.
        No originals, blobs or ready revisions are deleted.
        """
        self.initialize()
        with self._writer():
            with self.db() as connection:
                ready = [dict(row) for row in connection.execute("SELECT source_id,revision,point_count FROM sources WHERE status='ready'")]
            # Missing/false legacy flags already fail the search predicate. Do
            # not rewrite every historical point: that can monopolize a large
            # collection for minutes. Only previously published points need reset.
            previously_published = {'must': [{'key': 'published', 'match': {'value': True}}]}
            if self.vectors.count_filter(previously_published):
                self.vectors.set_payload({'published': False}, previously_published)
            published, invalidated = 0, []
            for row in ready:
                current = self._lookup_source(row['source_id'])
                if (not current or not self._file_current(current)
                        or self.vectors.count_source(row['source_id'], row['revision']) != row['point_count']):
                    invalidated.append(row['source_id'])
                    continue
                self.vectors.set_payload({'published': True}, self._revision_filter(row['source_id'], row['revision']))
                published += 1
            if invalidated:
                with self.db() as connection:
                    connection.executemany("UPDATE sources SET status='needs_reindex',error='vector_revision_incomplete' WHERE source_id=?",
                                           [(identifier,) for identifier in invalidated])
                    if any(identifier.startswith('wk_') for identifier in invalidated):
                        connection.execute('INSERT OR REPLACE INTO state VALUES(?,?)', ('work_cursor', '0'))
            with self.db() as connection:
                connection.execute('INSERT OR REPLACE INTO state VALUES(?,?)', ('publication_schema', 'bool-v1'))
            removed = self.cleanup_unpublished() if cleanup else 0
            return {'published_sources': published, 'invalidated': invalidated, 'removed_unpublished_points': removed}

    def cleanup_unpublished(self):
        """Remove invisible garbage, preserving exact revisions with durable checkpoints."""
        with self._writer():
            filters = {'must_not': [{'key': 'published', 'match': {'value': True}}]}
            with self.db() as connection:
                checkpoints = connection.execute('SELECT source_id,revision FROM ingestions').fetchall()
            if checkpoints:
                filters['must_not'].append({'should': [self._revision_filter(row['source_id'], row['revision']) for row in checkpoints]})
            count = self.vectors.count_filter(filters)
            if count:
                self.vectors.delete_filter(filters)
            return count

    def reconcile_sources(self, source_ids=None, limit=1000):
        """Detect metadata whose exact published vector revision was lost/reset."""
        self.initialize()
        with self._writer():
            with self.db() as connection:
                if source_ids is None:
                    rows = connection.execute("SELECT source_id,revision,point_count FROM sources WHERE status='ready' ORDER BY indexed_at LIMIT ?", (max(1, min(int(limit), 10000)),)).fetchall()
                else:
                    source_ids = list(dict.fromkeys(source_ids))[:10000]
                    rows = [connection.execute("SELECT source_id,revision,point_count FROM sources WHERE source_id=? AND status='ready'", (identifier,)).fetchone() for identifier in source_ids]
                    rows = [row for row in rows if row]
            invalidated = []
            for row in rows:
                present = self.vectors.count_source(row['source_id'], row['revision'])
                if present != row['point_count']:
                    invalidated.append(row['source_id'])
            if invalidated:
                with self.db() as connection:
                    connection.executemany("UPDATE sources SET status='needs_reindex',error='vector_revision_incomplete' WHERE source_id=?", [(identifier,) for identifier in invalidated])
                    if any(identifier.startswith('wk_') for identifier in invalidated):
                        connection.execute('INSERT OR REPLACE INTO state VALUES(?,?)', ('work_cursor', '0'))
                    connection.execute('INSERT INTO events(at,action,source_id,detail) VALUES(?,?,?,?)',
                                       (stamp(), 'vector_metadata_reconciled', '', json.dumps(invalidated)))
            return {'checked': len(rows), 'invalidated': invalidated}

    def _hit(self, point, user_role, user_id):
        payload = point.get('payload') or {}
        if payload.get('published') is not True:
            return None
        row = self._lookup_source(payload.get('source_id'))
        if (not row or row['status'] != 'ready' or row['revision'] != payload.get('revision')
                or not self._allowed(row, user_role, user_id) or not self._file_current(row)):
            return None
        if row['source_id'].startswith('wk_') and (generated_path(row['path']) or generated_path(row['logical_path'])):
            return None
        return {'id': str(point['id']), 'source_id': row['source_id'], 'score': point.get('score'),
                'text': payload.get('text', ''), 'path': row['path'] if row['original_available'] else None,
                'logical_path': row['logical_path'], 'title': row['title'], 'locator': payload.get('locator', ''),
                'sha256': row['sha256'], 'offset': payload.get('offset'), 'end_offset': payload.get('end_offset'),
                'ordinal': payload.get('ordinal'), 'position': payload.get('position'),
                'kind': row['kind'], 'mail_source': row['mail_source'], 'source_status': payload.get('source_status', 'text'),
                'evidence_kind': row.get('evidence_kind', 'source')}

    def _retrieval_filter(self, user_role, user_id, include_generated=False):
        """Shared visibility barriers, applied before ANN candidate selection."""
        filters = {'must': [{'key': 'model', 'match': {'value': self.encoder.identity}},
                            {'key': 'published', 'match': {'value': True}}],
                   'should': [{'key': 'visibility', 'match': {'value': 'shared'}}]}
        if user_id:
            filters['should'].append({'key': 'owner_id', 'match': {'value': user_id}})
        if user_role != 'owner':
            filters['must_not'] = [{'key': 'min_role', 'match': {'value': 'owner'}}]
        if not include_generated:
            filters.setdefault('must_not', []).append({'key': 'evidence_kind', 'match': {
                'any': ['generated_draft', 'generated_summary']}})
        # A paged publication interrupted by a backend failure may already have
        # flipped some flags. Exclude its checkpoint before ANN candidate selection
        # so staged points cannot displace valid published documents.
        with self.db() as connection:
            staged = connection.execute('''
                SELECT i.source_id,i.revision,s.status,s.revision AS ready_revision
                FROM publication_inflight i LEFT JOIN sources s ON s.source_id=i.source_id
            ''').fetchall()
        blocked = [row['source_id'] for row in staged if row['status'] != 'ready']
        if blocked:
            filters.setdefault('must_not', []).append({'key': 'source_id', 'match': {'any': blocked}})
        for row in staged:
            if row['status'] == 'ready':
                filters.setdefault('must_not', []).append(self._revision_filter(row['source_id'], row['revision']))
        return filters

    def search(self, query, k=8, user_role='owner', user_id=None, source_ids=None, include_generated=False):
        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            raise ValueError('Query must contain 1–4000 characters')
        if user_role not in ('owner', 'member', 'guest'):
            raise PermissionError('Unknown user role')
        k = max(1, min(int(k), 20))
        self.initialize(read_only=True)
        filters = self._retrieval_filter(user_role, user_id, include_generated)
        requested = {}
        if source_ids is not None:
            if not isinstance(source_ids, (list, tuple)) or len(source_ids) > 50:
                raise ValueError('Expected at most 50 selected source identifiers')
            for identifier in source_ids:
                if not isinstance(identifier, str):
                    raise ValueError('Invalid selected source identifier')
                try:
                    source = self.get_source(identifier, user_role, user_id, verify_hash=False)
                except (PermissionError, FileNotFoundError):
                    continue
                requested[source.get('canonical_id', identifier)] = identifier
            if not requested:
                return []
            filters['must'].append({'key': 'source_id', 'match': {'any': list(requested)}})
        vector = self.encoder.encode([query.strip()], query=True)[0]
        candidates = self.vectors.query(vector, self.config.candidate_limit, filters)
        anchors = technical_anchors(query)
        if anchors:
            anchor_filter = json.loads(json.dumps(filters))
            anchor_filter['must'].append({'should': [{'key': 'text', 'match': {'text': value}} for value in anchors]})
            anchored = self.vectors.query(vector, 32, anchor_filter)
            seen = {str(point['id']) for point in candidates}
            candidates.extend(point for point in anchored if str(point['id']) not in seen)
        valid = []
        for index, point in enumerate(candidates[:128]):
            hit = self._hit(point, user_role, user_id)
            if hit is None:
                continue
            if requested and hit['source_id'] not in requested:
                continue
            if requested:
                hit['source_id'] = requested[hit['source_id']]
            hit['retrieval_rank'] = index + 1
            valid.append(hit)
        ranked = rerank(query, valid, self.encoder, self.config.reranker_backend)
        results, per_source, seen_text = [], {}, set()
        for hit in ranked:
            content_key = (hit['sha256'], digest_text(hit['text']))
            if content_key in seen_text:
                continue
            # Preserve source diversity without lexical substitution for vector retrieval.
            count = per_source.get(hit['source_id'], 0)
            if count >= (k if requested else 3):
                continue
            results.append(hit)
            seen_text.add(content_key)
            per_source[hit['source_id']] = count + 1
            if len(results) >= k:
                break
        return results

    @staticmethod
    def document_file_type(source):
        """Metadata classification, independent of the query text."""
        if source.get('kind') == 'email':
            return 'email'
        aliases = {'doc': 'docx', 'odt': 'docx', 'xls': 'xlsx', 'xlsm': 'xlsx',
                   'ppt': 'pptx', 'odp': 'pptx', 'md': 'txt', 'log': 'txt',
                   'msg': 'email', 'eml': 'email', 'pst': 'email'}
        suffixes = []
        for field in ('title', 'logical_path', 'path'):
            suffix = Path(source.get(field) or '').suffix.casefold().lstrip('.')
            if suffix:
                suffixes.append(suffix)
            value = aliases.get(suffix, suffix)
            if value in {'pdf', 'docx', 'xlsx', 'pptx', 'txt', 'email'}:
                return value
        return suffixes[0] if suffixes else source.get('kind', 'document')

    def search_documents(self, query, top_k=10, file_type='all', min_score=0.0,
                         rerank=False, user_role='owner', user_id=None,
                         source_ids=None, include_generated=False):
        """Dense-vector document search with optional local cross-encoder ranking.

        Document type, access and selected-source constraints are metadata
        filters. Neither SQL text matching nor lexical retrieval/ranking is used.
        Source revisions, embeddings and published data remain unchanged.
        """
        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            raise ValueError('Query must contain 1–4000 characters')
        if type(top_k) is not int or not 1 <= top_k <= 30:
            raise ValueError('Expected 1–30 documents')
        if user_role not in ('owner', 'member', 'guest'):
            raise PermissionError('Unknown user role')
        if file_type not in {'all', 'pdf', 'docx', 'xlsx', 'txt', 'email', 'pptx'}:
            raise ValueError('Unknown document type')
        if (type(min_score) not in (int, float) or not math.isfinite(min_score)
                or not 0 <= min_score <= 1):
            raise ValueError('Minimum cosine similarity must be between zero and one')
        if type(rerank) is not bool:
            raise ValueError('Reranking must be enabled or disabled')
        if source_ids is not None and (not isinstance(source_ids, (list, tuple))
                or len(source_ids) > 50 or any(not isinstance(i, str) or not i for i in source_ids)):
            raise ValueError('Expected at most 50 selected source identifiers')
        self.initialize(read_only=True)
        filters = self._retrieval_filter(user_role, user_id, include_generated)
        limit = min(512, max(96, top_k * 20))
        stats = {'engine': 'Qdrant', 'retrieval': 'dense_vector', 'candidate_limit': limit,
                 'retrieved_chunks': 0, 'matched_chunks': 0, 'returned_documents': 0,
                 'rerank': rerank, 'rerank_candidates': 0}

        selected = None
        if source_ids is not None:
            selected = set()
            for identifier in dict.fromkeys(source_ids):
                try:
                    source = self.get_source(identifier, user_role, user_id, verify_hash=False)
                except (PermissionError, FileNotFoundError):
                    continue
                if file_type == 'all' or self.document_file_type(source) == file_type:
                    selected.add(source.get('canonical_id', source['source_id']))
        elif file_type != 'all':
            # This is a type/ACL metadata restriction, never a keyword search.
            # Existing source_id payload indexes avoid reindexing stored vectors.
            with self.db() as connection:
                typed = [dict(row) for row in connection.execute('''
                    SELECT source_id,title,path,logical_path,kind,visibility,owner_id,min_role
                    FROM sources WHERE status='ready' AND point_count>0
                ''')]
            selected = {row['source_id'] for row in typed
                        if self._allowed(row, user_role, user_id)
                        and self.document_file_type(row) == file_type}
        if selected is not None:
            if not selected:
                return {'documents': [], 'stats': stats}
            filters['must'].append({'key': 'source_id', 'match': {'any': sorted(selected)}})

        vector = self.encoder.encode([query.strip()], query=True)[0]
        candidates = self.vectors.query(vector, limit, filters)
        stats['retrieved_chunks'] = len(candidates)
        valid, seen = [], set()
        for index, point in enumerate(candidates):
            score = point.get('score')
            if type(score) not in (int, float) or not math.isfinite(score) or score < min_score:
                continue
            hit = self._hit(point, user_role, user_id)
            if hit is None or selected is not None and hit['source_id'] not in selected:
                continue
            if file_type != 'all' and self.document_file_type(hit) != file_type:
                continue
            if not include_generated and hit.get('evidence_kind') != 'source':
                continue
            key = (hit['source_id'], digest_text(hit['text']))
            if key in seen:
                continue
            seen.add(key)
            hit['retrieval_rank'] = index + 1
            valid.append(hit)
        stats['matched_chunks'] = len(valid)

        if rerank and valid:
            if self.config.reranker_backend != 'http' or not hasattr(self.encoder, 'rerank'):
                raise BackendUnavailable('Local cross-encoder reranking is unavailable')
            # Keep document diversity before the worker's bounded 128-pair call.
            pool, per_source = [], {}
            for hit in valid:
                count = per_source.get(hit['source_id'], 0)
                if count < 3:
                    pool.append(hit)
                    per_source[hit['source_id']] = count + 1
                if len(pool) == 128:
                    break
            scores = self.encoder.rerank(query, [hit['title'][:180] + '\n' + hit['text'] for hit in pool])
            if len(scores) != len(pool) or any(type(score) not in (int, float) or not math.isfinite(score) for score in scores):
                raise BackendUnavailable('Invalid local cross-encoder scores')
            ranked = sorted(range(len(pool)), key=lambda i: (scores[i], pool[i]['score']), reverse=True)
            valid = [dict(pool[i], rerank_score=scores[i], rerank_rank=rank + 1,
                          reranker=getattr(self.encoder, 'reranker_identity', 'local_cross_encoder'))
                     for rank, i in enumerate(ranked)]
            stats['rerank_candidates'] = len(pool)

        documents, by_content = [], {}
        for hit in valid:
            content_key = (hit['sha256'], hit.get('evidence_kind', 'source'))
            document = by_content.get(content_key)
            if document is None:
                if len(documents) == top_k:
                    continue
                url = 'rag://passage/' + hit['id'] + '/open'
                document = {'source_id': hit['source_id'], 'title': hit['title'], 'kind': hit['kind'],
                            'file_type': self.document_file_type(hit), 'score': hit['score'],
                            'sha256': hit['sha256'], 'logical_path': hit.get('logical_path', ''),
                            'evidence_kind': hit.get('evidence_kind', 'source'),
                            'locators': [], 'excerpts': [], 'url': url,
                            'download_url': 'rag://original/' + hit['id'] + '/download' if hit.get('path') else None}
                if 'rerank_score' in hit:
                    document.update(rerank_score=hit['rerank_score'], reranker=hit['reranker'])
                by_content[content_key] = document
                documents.append(document)
            # A single card has a single authoritative source. Do not mix snippet
            # IDs from another extraction/copy into its selected-document scope.
            if document['source_id'] != hit['source_id'] or len(document['excerpts']) >= 3:
                continue
            excerpt = {key: hit[key] for key in ('id', 'text', 'locator', 'score')}
            excerpt['url'] = 'rag://passage/' + hit['id'] + '/open'
            if 'rerank_score' in hit:
                excerpt['rerank_score'] = hit['rerank_score']
            document['excerpts'].append(excerpt)
            if hit['locator'] not in document['locators']:
                document['locators'].append(hit['locator'])
        stats['returned_documents'] = len(documents)
        return {'documents': documents, 'stats': stats}

    def retrieve_passages(self, query, source_ids, k=32, user_role='owner', user_id=None,
                          include_generated=False):
        """Retrieve question-relevant passages only inside selected documents.

        This context path deliberately has no per-card excerpt cap and does not
        collapse equal text from different positions. A single E5/Qdrant ANN
        query is constrained by authorized canonical source AND ready revision.
        """
        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            raise ValueError('Query must contain 1–4000 characters')
        if type(k) is not int or not 1 <= k <= 128:
            raise ValueError('Expected 1–128 passages')
        if user_role not in ('owner', 'member', 'guest'):
            raise PermissionError('Unknown user role')
        if (not isinstance(source_ids, (list, tuple)) or len(source_ids) > 50
                or any(not isinstance(i, str) or not i for i in source_ids)):
            raise ValueError('Expected at most 50 selected source identifiers')
        if not source_ids:
            return []
        selected = {}
        for identifier in dict.fromkeys(source_ids):
            try:
                source = self.get_source(identifier, user_role, user_id, verify_hash=False)
            except (PermissionError, FileNotFoundError):
                continue
            if not include_generated and source.get('evidence_kind', 'source') != 'source':
                continue
            selected[source.get('canonical_id', source['source_id'])] = source['revision']
        if not selected:
            return []
        self.initialize(read_only=True)
        filters = self._retrieval_filter(user_role, user_id, include_generated)
        revisions = [self._revision_filter(identifier, revision) for identifier, revision in selected.items()]
        if len(revisions) == 1:
            filters['must'].extend(revisions[0]['must'])
        else:
            filters['must'].append({'should': revisions})
        vector = self.encoder.encode([query.strip()], query=True)[0]
        candidates = self.vectors.query(vector, k, filters)
        results, seen_ids = [], set()
        for rank, point in enumerate(candidates, 1):
            if str(point['id']) in seen_ids:
                continue
            hit = self._hit(point, user_role, user_id)
            if hit is None or hit['source_id'] not in selected:
                continue
            if point.get('payload', {}).get('revision') != selected[hit['source_id']]:
                continue
            if not include_generated and hit.get('evidence_kind') != 'source':
                continue
            hit['retrieval_rank'] = rank
            results.append(hit)
            seen_ids.add(hit['id'])
        return results

    def read_indexed_window(self, source_id, start=0, limit=24, user_role='owner', user_id=None):
        """Read one bounded position window without scanning earlier passages.

        Qdrant's ordered scroll uses position.start_from directly. All returned
        points still pass current source/revision, publication and ACL checks.
        """
        if not isinstance(source_id, str) or not source_id:
            raise ValueError('Invalid source identifier')
        if type(start) is not int or start < 0:
            raise ValueError('Window start must be a non-negative position')
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError('Expected a window of 1–200 passages')
        if user_role not in ('owner', 'member', 'guest'):
            raise PermissionError('Unknown user role')
        source = self.get_source(source_id, user_role, user_id, verify_hash=False)
        canonical = source.get('canonical_id', source_id)
        with self.db() as connection:
            if connection.execute('SELECT 1 FROM publication_inflight WHERE source_id=? AND revision=?',
                                  (canonical, source['revision'])).fetchone():
                return []
        page = self.vectors.scroll(canonical, limit=limit, offset=start)
        results, seen_ids = [], set()
        for point in page.get('points', []):
            payload = point.get('payload', {})
            position = payload.get('position')
            if (payload.get('revision') != source['revision'] or type(position) is not int
                    or not start <= position < start + limit or str(point['id']) in seen_ids):
                continue
            hit = self._hit(point, user_role, user_id)
            if hit is not None and hit['source_id'] == canonical:
                results.append(hit)
                seen_ids.add(hit['id'])
        return sorted(results, key=lambda hit: (hit['position'], hit.get('offset') or 0))

    def document_views(self, source_id, user_role='owner', user_id=None):
        """Authorized text indexes of the exact same original binary artifact.

        Prepared imports and direct Office extraction can have different chunk
        layouts. Selecting a richer layout does not select another document or
        change stored embeddings. Mail messages without an individual original
        are never joined by their archive path or extracted-text fingerprint.
        """
        if not isinstance(source_id, str) or not source_id:
            raise ValueError('Invalid source identifier')
        if user_role not in ('owner', 'member', 'guest'):
            raise PermissionError('Unknown user role')
        source = self.get_source(source_id, user_role, user_id, verify_hash=False)
        if not source['original_available'] or source['kind'] == 'email':
            return [source]
        canonical = source.get('canonical_id', source['source_id'])
        views = {canonical: source}
        evidence = source.get('evidence_kind', 'source')
        with self.db() as connection:
            candidates = [row['source_id'] for row in connection.execute('''
                SELECT source_id FROM sources
                WHERE status='ready' AND point_count>0 AND original_available=1
                  AND kind!='email' AND sha256=? AND model=? AND evidence_kind=?
            ''', (source['sha256'], source['model'], evidence))]
        for identifier in candidates:
            if identifier in views:
                continue
            try:
                candidate = self.get_source(identifier, user_role, user_id, verify_hash=False)
            except (PermissionError, FileNotFoundError):
                continue
            # Recheck after the metadata snapshot in case of a concurrent edit.
            if (candidate['sha256'] != source['sha256'] or candidate['model'] != source['model']
                    or candidate.get('evidence_kind', 'source') != evidence
                    or not candidate['original_available'] or candidate['kind'] == 'email'):
                continue
            views[candidate.get('canonical_id', candidate['source_id'])] = candidate

        def priority(view):
            structured_office = (self.document_file_type(view) in {'docx', 'xlsx', 'pptx'}
                                 and view.get('extraction_key', '').startswith('file-extractor-v'))
            return (not structured_office, -int(view.get('point_count') or 0),
                    view.get('canonical_id', view['source_id']))
        return sorted(views.values(), key=priority)

    def get_passage(self, point_id, user_role='owner', user_id=None):
        try:
            uuid.UUID(str(point_id))
        except ValueError:
            raise ValueError('Invalid passage identifier')
        point = self.vectors.get(str(point_id))
        hit = self._hit(point, user_role, user_id) if point else None
        if not hit:
            raise PermissionError('Passage is unavailable in this scope')
        return hit

    def source_passages(self, source_id, limit=24, offset=0, user_role='owner', user_id=None):
        source = self.get_source(source_id, user_role, user_id, verify_hash=False)
        canonical = source.get('canonical_id', source_id)
        limit, offset = max(1, min(int(limit), 200)), max(0, min(int(offset), 10000))
        collected, cursor = [], None
        while len(collected) < offset + limit:
            page = self.vectors.scroll(canonical, limit=min(256, offset + limit - len(collected)), offset=cursor)
            for point in page.get('points', []):
                hit = self._hit(point, user_role, user_id)
                if hit:
                    collected.append(hit)
            cursor = page.get('next_page_offset')
            if cursor is None:
                break
        collected.sort(key=lambda hit: (hit.get('position') or 0, hit.get('offset') or 0))
        return collected[offset:offset + limit]

    def status(self):
        with self.db() as connection:
            grouped = dict(connection.execute('SELECT status,count(*) FROM sources GROUP BY status').fetchall())
            total = connection.execute("SELECT coalesce(sum(point_count),0) FROM sources WHERE status='ready'").fetchone()[0]
            aliases = connection.execute('SELECT count(*) FROM aliases').fetchone()[0]
            state = {row['key']: row['value'] for row in connection.execute('SELECT key,value FROM state')}
        try:
            qdrant = self.vectors.info()
            qdrant['available'] = True
        except Exception as error:
            qdrant = {'available': False, 'error_type': type(error).__name__}
        return {'architecture': 'classical_rag', 'vector_database': 'Qdrant', 'collection': self.config.collection,
                'embedding_model': state.get('embedding_model', 'intfloat/multilingual-e5-small (not loaded)'),
                'dimension': 384, 'distance': 'Cosine', 'sources': grouped, 'published_points': total,
                'duplicate_locations': aliases,
                'embedding_backend': self.config.encoder_backend,
                'reranker_backend': self.config.reranker_backend, 'candidate_limit': self.config.candidate_limit,
                'publication_schema': state.get('publication_schema', 'migration_required'),
                'qdrant': qdrant, 'chunk_tokens': self.config.chunk_tokens, 'overlap_tokens': self.config.overlap_tokens,
                'mail_policy': {'indexed_pst': PRIMARY_PST, 'historical_pst_excluded': True},
                'last_work_batch': json.loads(state['last_work_batch']) if state.get('last_work_batch') else None,
                'coverage': 'Only sources with status=ready and a published revision participate in retrieval.'}

    def close(self):
        self.vectors.close()
        if hasattr(self.encoder, 'close'):
            self.encoder.close()
