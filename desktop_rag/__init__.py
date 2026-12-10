"""Local classical RAG: ONNX embeddings, Qdrant vectors, verified sources."""
from .config import RagConfig
from .service import RagService

__all__ = ['RagConfig', 'RagService']
