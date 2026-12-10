class BackendUnavailable(RuntimeError):
    """Infrastructure/model failure: do not advance the document checkpoint."""


def is_backend_failure(error):
    if isinstance(error, (BackendUnavailable, TimeoutError, ConnectionError)):
        return True
    import sqlite3
    if isinstance(error, sqlite3.OperationalError) and any(value in str(error).casefold() for value in (
            'locked', 'busy', 'disk i/o', 'unable to open', 'malformed')):
        return True
    try:
        import httpx
        if isinstance(error, httpx.TransportError):
            return True
    except ImportError:
        pass
    # Compatibility with injected/older vector adapters; never inspect document text.
    return isinstance(error, RuntimeError) and any(value in str(error) for value in (
        'Qdrant', 'embedding worker', 'Embedding worker', 'reranker', 'Embedding model changed'))
