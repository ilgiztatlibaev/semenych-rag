import asyncio
import json

import pytest

from desktop_rag.__main__ import ask, load_env, parser, run


def test_env_is_literal_and_does_not_override_process(tmp_path, monkeypatch):
    monkeypatch.setenv('RAG_COLLECTION', 'existing')
    monkeypatch.delenv('RAG_MODEL', raising=False)
    path = tmp_path / 'settings'
    path.write_text('RAG_COLLECTION=from_file\nRAG_MODEL="$(do-not-run)/model"\n', 'utf-8')
    load_env(path)
    import os
    assert os.environ['RAG_COLLECTION'] == 'existing'
    assert os.environ['RAG_MODEL'] == '$(do-not-run)/model'


def test_cli_rejects_bad_limits_before_constructing_backend(tmp_path, monkeypatch):
    def forbidden(*args):
        raise AssertionError('Backend must not be constructed')
    monkeypatch.setattr('desktop_rag.__main__.RagService', forbidden)
    arguments = parser().parse_args(['search', '--corpus', str(tmp_path), '-k', '0', 'query'])
    with pytest.raises(ValueError, match='1–20'):
        run(arguments)


def test_empty_retrieval_never_calls_language_model():
    class Empty:
        def search_documents(self, *args, **kwargs):
            return {'documents': []}
    class NoLLM:
        async def answer(self, *args, **kwargs):
            raise AssertionError('No evidence: no model request')
    result = asyncio.run(ask(Empty(), 'question', client=NoLLM()))
    assert result['sources'] == [] and result['proof'] == []


def test_ask_checks_model_quotes_against_actual_selected_source(rag, tmp_path, monkeypatch):
    from desktop_rag.local_qwen import LocalQwenError
    path = tmp_path / 'robot.txt'
    path.write_text('SMTP. Напряжение: 24 В.', 'utf-8')
    rag.index_file(path, source_id='robot')
    def forbidden(*args, **kwargs):
        raise AssertionError('The standalone CLI must use pure dense document search')
    monkeypatch.setattr(rag, 'search', forbidden)
    monkeypatch.setattr('desktop_rag.service.technical_anchors', forbidden)
    class LLM:
        def __init__(self, quote): self.quote = quote
        async def answer(self, messages, **kwargs):
            assert any('24 В' in item['content'] for item in messages)
            return {'answer': json.dumps({'evidence': [{'source': 'D1', 'quote': self.quote}],
                                         'answer': 'Напряжение 24 В [D1]'}, ensure_ascii=False)}
    result = asyncio.run(ask(rag, 'SMTP', client=LLM('Напряжение: 24 В.')))
    assert result['proof'] and '[D1]' in result['answer']
    with pytest.raises(LocalQwenError):
        asyncio.run(ask(rag, 'SMTP', client=LLM('Напряжение: 48 В.')))


# Reuse the deterministic encoder/vector fixtures that exercise the real service.
from test_desktop_rag import rag
