"""Persistent scheduling and coverage accounting; vectors remain in Qdrant."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from .sources import WorkIndex, discover_files, extractor_version
from .pending_groups import select_plan


def skip_errors():
    return os.environ.get('RAG_SKIP_ERRORS', '0') == '1'


class IngestionQueue:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS queue(
                    source_id TEXT PRIMARY KEY, domain TEXT NOT NULL, payload TEXT NOT NULL,
                    fingerprint TEXT NOT NULL, expected_size INTEGER, expected_mtime INTEGER,
                    status TEXT NOT NULL DEFAULT 'pending', last_attempt REAL NOT NULL DEFAULT 0,
                    next_attempt REAL NOT NULL DEFAULT 0, error TEXT, inventory_at REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS queue_schedule ON queue(domain,status,next_attempt,last_attempt);
                CREATE TABLE IF NOT EXISTS excluded_sources(
                    source_id TEXT PRIMARY KEY,reason TEXT NOT NULL,excluded_at REAL NOT NULL);
            ''')

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def recover_interrupted(self):
        with self.db() as db:
            db.execute("UPDATE queue SET status='deferred' WHERE status='working'")

    def upsert(self, entries, inventory_at=None):
        at = inventory_at or time.time()
        with self.db() as db:
            for entry in entries:
                payload = json.dumps(entry['payload'], ensure_ascii=False, sort_keys=True)
                signature = hashlib.sha256((payload+'|queue-v2|'+entry.get('extractor', '')).encode()).hexdigest()
                old = db.execute('SELECT fingerprint FROM queue WHERE source_id=?', (entry['source_id'],)).fetchone()
                if old and old['fingerprint'] == signature:
                    db.execute('UPDATE queue SET inventory_at=?,expected_size=?,expected_mtime=? WHERE source_id=?',
                               (at, entry.get('size'), entry.get('mtime_ns'), entry['source_id']))
                else:
                    db.execute('INSERT OR REPLACE INTO queue(source_id,domain,payload,fingerprint,expected_size,expected_mtime,inventory_at) VALUES(?,?,?,?,?,?,?)',
                               (entry['source_id'], entry['domain'], payload, signature, entry.get('size'), entry.get('mtime_ns'), at))
            db.execute('DELETE FROM queue WHERE inventory_at!=?', (at,))
            db.execute("""UPDATE queue SET status='excluded',next_attempt=0,error=NULL
                          WHERE source_id IN (SELECT source_id FROM excluded_sources)""")

    def exclude(self, source_ids, reason):
        """An explicit user decision survives refreshes and edited file versions."""
        identifiers = sorted(set(source_ids))
        if not isinstance(reason, str) or not reason.strip() or any(not isinstance(i, str) or not i for i in identifiers):
            raise ValueError('Exclusion requires source identifiers and a reason')
        with self.db() as db:
            db.executemany('INSERT OR REPLACE INTO excluded_sources VALUES(?,?,?)',
                           [(identifier, reason, time.time()) for identifier in identifiers])
            db.executemany("UPDATE queue SET status='excluded',next_attempt=0,error=NULL WHERE source_id=?",
                           [(identifier,) for identifier in identifiers])

    def refresh(self, service):
        config = service.config
        adapter = WorkIndex(config.work_index)
        entries, stats = [], {}

        def stat(path):
            key = str(path).casefold()
            if key not in stats:
                try:
                    value = Path(path).stat()
                    stats[key] = (value.st_size, value.st_mtime_ns)
                except OSError:
                    stats[key] = (None, None)
            return stats[key]

        for document in (adapter.documents() if config.work_index.exists() else []):
            size, mtime = stat(document['physical_path'])
            entries.append({'source_id': 'wk_'+str(document['id']), 'domain': 'prepared',
                            'payload': document, 'size': size, 'mtime_ns': mtime})
        known, seen = (adapter.known_paths() if config.work_index.exists() else {}), set()
        for path in discover_files(config.work_root):
            key = str(path).casefold()
            if key in seen:
                continue
            seen.add(key)
            size, mtime = stat(path)
            if known.get(key) == (size, mtime):
                continue
            entries.append({'source_id': 'file_'+hashlib.sha256(key.encode()).hexdigest()[:32],
                            'domain': 'filesystem', 'payload': {'path': str(path), 'size': size, 'mtime_ns': mtime},
                            'size': size, 'mtime_ns': mtime, 'extractor': extractor_version(path.suffix)})
        self.upsert(entries)

    def next_item(self, domain):
        states = "('pending','deferred')" if skip_errors() else "('pending','deferred','error','skipped')"
        with self.db() as db:
            available = {r[0] for r in db.execute('SELECT source_id FROM queue WHERE domain=? AND status IN '+states, (domain,))}
            if not available:
                return None
            blocked = self._pending_duplicate_ids(available) if domain == 'filesystem' else set()
            sql = 'SELECT * FROM queue WHERE domain=? AND status IN '+states+' AND next_attempt<=?'
            args = [domain, time.time()]
            if blocked:
                sql += ' AND source_id NOT IN ('+','.join('?' for _ in blocked)+')'
                args.extend(sorted(blocked))
            row = db.execute(sql+' ORDER BY last_attempt,source_id LIMIT 1', args).fetchone()
        if row:
            item = dict(row)
            item['payload'] = json.loads(item['payload'])
            return item
        return None

    def _pending_duplicate_ids(self, available):
        """Finish one compatible staged copy, then let core alias the other paths."""
        metadata = self.path.parent / 'rag-metadata.sqlite3'
        if not metadata.is_file():
            return set()
        db = None
        try:
            db = sqlite3.connect(metadata.resolve().as_uri()+'?mode=ro', uri=True, timeout=2)
            db.row_factory = sqlite3.Row
            identity = db.execute("SELECT value FROM state WHERE key='embedding_model'").fetchone()
            if not identity:
                return set()
            checkpoints = [dict(r, model=identity[0]) for r in db.execute('SELECT source_id,source_json,points,next_offset FROM ingestions')]
            if len(checkpoints) < 2:
                return set()
            ready = [dict(r) for r in db.execute("SELECT source_id,sha256,model,size,extraction_key,kind,visibility,owner_id,min_role,evidence_kind,original_available,status,point_count FROM sources WHERE status='ready'")]
            blocked, _ = select_plan(checkpoints, ready, available)
            return blocked
        except (sqlite3.Error, OSError, ValueError, TypeError):
            # Missing/old metadata cannot hide a valid job from the scheduler.
            return set()
        finally:
            if db is not None:
                db.close()

    def claim(self, source_id):
        with self.db() as db:
            db.execute("UPDATE queue SET status='working',last_attempt=?,error=NULL WHERE source_id=? AND status!='excluded'", (time.time(), source_id))

    def finish(self, source_id, status):
        deferred = status == 'deferred'
        with self.db() as db:
            db.execute("UPDATE queue SET status=?,next_attempt=?,error=NULL WHERE source_id=? AND status!='excluded'",
                       ('deferred' if deferred else 'done', 0, source_id))

    def fail(self, source_id, error, transient=False):
        skipped = not transient and skip_errors()
        with self.db() as db:
            db.execute("UPDATE queue SET status=?,next_attempt=?,error=? WHERE source_id=? AND status!='excluded'",
                       ('deferred' if transient else 'skipped' if skipped else 'error',
                        0 if skipped else time.time()+(15 if transient else 3600), error, source_id))

    def coverage(self, service):
        with service.db() as db:
            sources = {r['source_id']: dict(r) for r in db.execute('SELECT source_id,status,size,mtime_ns,original_available,point_count FROM sources')}
            aliases = {r['alias_id']: (r['canonical_id'], json.loads(r['body'])) for r in db.execute('SELECT alias_id,canonical_id,body FROM aliases')}
        with self.db() as db:
            entries = [dict(r) for r in db.execute('SELECT source_id,domain,expected_size,expected_mtime,status,error FROM queue')]
        skip = skip_errors()
        groups = {name: {'name': label, 'total': 0, 'ready': 0, 'errors': 0, 'skipped': 0, 'excluded': 0} for name, label in
                  [('prepared', 'Документы и почта'), ('filesystem', 'Новые и изменённые файлы ПК')]}
        aliases_ready = 0
        for item in entries:
            group = groups[item['domain']]
            group['total'] += 1
            source_id = item['source_id']
            canonical, body = aliases.get(source_id, (source_id, {}))
            source = sources.get(canonical, {})
            effective = dict(source, **body)
            ready = source.get('status') == 'ready' and source.get('point_count', 0) > 0
            if ready and effective.get('original_available', True) and item['expected_size'] is not None:
                ready = (effective.get('size'), effective.get('mtime_ns')) == (item['expected_size'], item['expected_mtime'])
            if ready:
                group['ready'] += 1
                aliases_ready += int(canonical != source_id)
            elif item.get('status') == 'excluded':
                group['excluded'] += 1
                group['skipped'] += 1
            elif source.get('status') == 'error' or item.get('error'):
                group['errors'] += 1
                # A deferred/working attempt may retain an older source error.
                # It is still live work, including temporary backend failures.
                if skip and (item.get('status') in {'error', 'skipped'} or
                             (source.get('status') == 'error' and item.get('status') not in {'pending', 'deferred', 'working'})):
                    group['skipped'] += 1
        for group in groups.values():
            group['remaining'] = group['total'] - group['ready']
            group['pending'] = group['remaining'] - group['skipped']
        total, ready = sum(g['total'] for g in groups.values()), sum(g['ready'] for g in groups.values())
        skipped = sum(g['skipped'] for g in groups.values())
        return {'at': time.time(), 'total': total, 'ready': ready, 'remaining': total-ready,
                'errors': sum(g['errors'] for g in groups.values()),
                'ready_percent': round(100*ready/total, 2) if total else 0,
                'skip_errors': skip, 'skipped': skipped, 'eligible_total': total-skipped,
                'excluded': sum(g['excluded'] for g in groups.values()),
                'skipped_errors': skipped-sum(g['excluded'] for g in groups.values()),
                'pending': total-ready-skipped, 'complete': total-ready-skipped == 0,
                'processing_percent': round(100*(ready+skipped)/total, 2) if total else 0,
                'canonical_ready': sum(r['status']=='ready' for r in sources.values()),
                'aliases_ready': aliases_ready, 'groups': list(groups.values()),
                'unit': 'source_records_before_deduplication'}
