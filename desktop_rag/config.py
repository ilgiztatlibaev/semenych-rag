from dataclasses import dataclass
import os
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class RagConfig:
    data: Path
    model: Path
    work_index: Path
    work_root: Path
    qdrant_url: str = 'http://127.0.0.1:26333'
    qdrant_key_file: Path | None = None
    collection: str = 'rag_e5_small_v1'
    chunk_tokens: int = 350
    overlap_tokens: int = 48
    batch_size: int = 128
    threads: int = 4
    timeout: float = 45.0
    verify_search_files: bool = True
    encoder_backend: str = 'onnx'
    embedding_url: str = 'http://127.0.0.1:28868'
    embedding_key_file: Path | None = None
    candidate_limit: int = 96
    reranker_backend: str = 'none'
    ingestion_pipeline: bool = True

    def __post_init__(self):
        import re
        parsed = urlsplit(self.qdrant_url)
        if (parsed.scheme not in ('http', 'https') or parsed.hostname not in ('127.0.0.1', 'localhost', '::1')
                or parsed.username or parsed.password or parsed.path not in ('', '/') or parsed.query or parsed.fragment):
            raise ValueError('Qdrant must use a private loopback endpoint')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', self.collection):
            raise ValueError('Invalid collection name')
        if not 64 <= self.chunk_tokens <= 450 or not 0 <= self.overlap_tokens < self.chunk_tokens:
            raise ValueError('Invalid chunk limits')
        if not 1 <= self.batch_size <= 256 or not 1 <= self.threads <= 16:
            raise ValueError('Invalid inference limits')
        if self.encoder_backend not in ('onnx', 'http'):
            raise ValueError('Unknown embedding backend')
        if self.encoder_backend == 'http':
            endpoint = urlsplit(self.embedding_url)
            if (endpoint.scheme != 'http' or endpoint.hostname not in ('127.0.0.1', 'localhost', '::1')
                    or endpoint.username or endpoint.password or endpoint.path not in ('', '/') or endpoint.query or endpoint.fragment):
                raise ValueError('Embedding worker must use a private loopback endpoint')
            if not self.embedding_key_file:
                raise ValueError('Embedding worker authentication key is required')
        if self.reranker_backend not in ('lexical', 'http', 'none') or not 16 <= self.candidate_limit <= 128:
            raise ValueError('Invalid reranking configuration')
        if self.reranker_backend == 'http' and self.encoder_backend != 'http':
            raise ValueError('HTTP reranking requires the authenticated local GPU worker')

    @classmethod
    def from_env(cls):
        project = Path(__file__).resolve().parents[1]
        root = Path(os.environ.get('RAG_WORK_ROOT', str(project / 'examples' / 'corpus')))
        return cls(
            data=Path(os.environ.get('RAG_DATA', str(project / 'data' / 'rag'))),
            model=Path(os.environ.get('RAG_MODEL', str(project / 'models' / 'e5-small'))),
            work_index=Path(os.environ.get('RAG_WORK_INDEX', str(project / 'data' / 'prepared.sqlite3'))),
            work_root=root,
            qdrant_url=os.environ.get('RAG_QDRANT_URL', 'http://127.0.0.1:26333').rstrip('/'),
            qdrant_key_file=Path(os.environ['RAG_QDRANT_KEY_FILE']) if os.environ.get('RAG_QDRANT_KEY_FILE') else None,
            collection=os.environ.get('RAG_COLLECTION', 'rag_e5_small_v1'),
            chunk_tokens=int(os.environ.get('RAG_CHUNK_TOKENS', '350')),
            overlap_tokens=int(os.environ.get('RAG_OVERLAP_TOKENS', '48')),
            batch_size=int(os.environ.get('RAG_BATCH_SIZE', '128')),
            threads=int(os.environ.get('RAG_THREADS', '4')),
            encoder_backend=os.environ.get('RAG_ENCODER', 'onnx'),
            embedding_url=os.environ.get('RAG_EMBEDDING_URL', 'http://127.0.0.1:28868').rstrip('/'),
            embedding_key_file=Path(os.environ['RAG_EMBEDDING_KEY_FILE']) if os.environ.get('RAG_EMBEDDING_KEY_FILE') else None,
            candidate_limit=int(os.environ.get('RAG_CANDIDATES', '96')),
            reranker_backend=os.environ.get('RAG_RERANKER', 'none'),
            ingestion_pipeline=os.environ.get('RAG_PIPELINE', '1') != '0',
        )
