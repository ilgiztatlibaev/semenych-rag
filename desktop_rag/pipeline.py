"""Bounded ingestion stages; checkpoints follow confirmed writes only."""
from concurrent.futures import ThreadPoolExecutor


_END = object()


class PreparedGroups:
    """One group ahead, owned by a single CPU/tokenizer thread."""
    def __init__(self, groups, prepare, enabled=True):
        self.groups, self.prepare, self.enabled = iter(groups), prepare, enabled
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rag-prepare') if enabled else None
        self.future = None

    def _next(self):
        group = next(self.groups, _END)
        return _END if group is _END else (group, self.prepare(group))

    def __enter__(self):
        if self.pool:
            self.future = self.pool.submit(self._next)
        return self

    def __iter__(self):
        return self

    def __next__(self):
        value = self.future.result() if self.pool else self._next()
        if value is _END:
            raise StopIteration
        if self.pool:
            self.future = self.pool.submit(self._next)
        return value

    def __exit__(self, *_):
        if self.pool:
            # A generator must never be closed while its next() is running.
            self.pool.shutdown(wait=True, cancel_futures=True)


class UploadPipeline:
    """GPU in the caller, one previous Qdrant write in a separate thread.

    There are at most two encoded batches in memory. All writes settle before
    cleanup, publication, checkpointing or returning from a source quantum.
    """
    def __init__(self, encoder, vectors, enabled=True):
        self.encoder, self.vectors = encoder, vectors
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rag-write') if enabled else None
        self.future = None

    def __enter__(self):
        return self

    def upload(self, pending):
        values = self.encoder.encode([point['embedding_text'] for point in pending])
        if len(values) != len(pending):
            raise ValueError('Embedding batch length mismatch')
        points = [dict(id=point['id'], payload=point['payload'], vector=vector)
                  for point, vector in zip(pending, values)]
        if not self.pool:
            self.vectors.upsert(points)
            return
        # Encode overlaps the previous write. Backpressure then prevents an
        # unbounded queue if Qdrant slows down or a request fails.
        self.drain()
        self.future = self.pool.submit(self.vectors.upsert, points)

    def drain(self):
        future, self.future = self.future, None
        if future:
            future.result()

    def __exit__(self, error_type, *_):
        if self.pool:
            self.pool.shutdown(wait=True)
        if error_type is None:
            self.drain()
