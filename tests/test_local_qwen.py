import asyncio
import json

import httpx
import pytest

from desktop_rag.local_qwen import LocalQwenClient, LocalQwenConfig, LocalQwenError


def client(tmp_path, handler, **overrides):
    path = tmp_path / 'key'
    path.write_text('synthetic-test-key-not-a-secret', encoding='utf-8')
    return LocalQwenClient(LocalQwenConfig(key_file=path, **overrides), transport=httpx.MockTransport(handler))


@pytest.mark.parametrize('url', [
    'https://remote.example/v1', 'http://192.0.2.1:28081/v1',
    'http://127.0.0.1:28081/v1?key=x', 'http://user:pass@127.0.0.1:28081/v1',
    'http://127.0.0.1:28081/other', 'http://127.0.0.1:80/v1',
])
def test_nonlocal_or_ambiguous_endpoint_is_rejected(url):
    with pytest.raises(ValueError):
        LocalQwenConfig(base_url=url)


def test_status_is_read_only_and_returns_only_public_model_metadata(tmp_path):
    requests = []
    def handler(request):
        requests.append(request)
        assert request.method == 'GET' and request.url.path == '/v1/models'
        return httpx.Response(200, json={'data': [{'id': 'local-model', 'status': {
            'value': 'unloaded', 'args': ['--api-key-file', '/synthetic/private/api.key', '--model',
                                        '/synthetic/models/Example-4B.gguf', '--ctx-size', '32768']}}]})
    result = asyncio.run(client(tmp_path, handler).status())
    assert result['available'] and result['ready'] and not result['loaded']
    assert result['file'] == 'Example-4B.gguf' and result['context_tokens'] == 32768
    assert 'api.key' not in json.dumps(result) and len(requests) == 1


def test_answer_uses_one_local_model_and_disables_thinking(tmp_path):
    requests = []
    def handler(request):
        requests.append(request)
        assert request.url.host == '127.0.0.1' and request.url.path == '/v1/chat/completions'
        body = json.loads(request.content)
        assert body['model'] == 'local-model'
        assert body['chat_template_kwargs'] == {'enable_thinking': False}
        assert body['temperature'] == 0
        assert body['response_format'] == {'type':'json_object'}
        assert body['stream'] is False and body['max_tokens'] == 900
        assert 'api' not in body and request.headers['Authorization'].startswith('Bearer ')
        return httpx.Response(200, json={'choices': [{'message': {'content': '<think>private</think>Ответ [D1]'},
                                                    'finish_reason': 'stop'}],
                                        'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'extra': 'hidden'},
                                        'timings': {'predicted_per_second': 42.375}})
    result = asyncio.run(client(tmp_path, handler).answer([{'role': 'user', 'content': 'Вопрос'}]))
    assert result['answer'] == 'Ответ [D1]' and result['local'] is True
    assert result['usage'] == {'prompt_tokens': 100, 'completion_tokens': 10}
    assert result['tokens_per_second'] == 42.38 and len(requests) == 1


def test_context_overflow_does_not_make_any_request(tmp_path):
    def handler(_):
        pytest.fail('oversized context must not reach a model')
    with pytest.raises(LocalQwenError) as error:
        asyncio.run(client(tmp_path, handler, max_input_chars=4000).answer([{'role': 'user', 'content': 'x' * 4001}]))
    assert error.value.code == 'context_limit' and error.value.http_status == 422


def test_server_error_has_no_cloud_fallback_or_secret_details(tmp_path):
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(503, json={'error': 'secret synthetic-test-key-not-a-secret private path'})
    with pytest.raises(LocalQwenError) as error:
        asyncio.run(client(tmp_path, handler).answer([{'role': 'user', 'content': 'Вопрос'}]))
    assert 'secret' not in str(error.value) and 'private' not in str(error.value)
    assert len(requests) == 1


def test_redirect_is_not_followed(tmp_path):
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(307, headers={'location': 'https://remote.example/v1/chat/completions'})
    with pytest.raises(LocalQwenError):
        asyncio.run(client(tmp_path, handler).answer([{'role': 'user', 'content': 'Вопрос'}]))
    assert len(requests) == 1


def test_missing_model_and_missing_key_have_safe_status(tmp_path):
    qwen = client(tmp_path, lambda _: httpx.Response(200, json={'data': []}))
    assert asyncio.run(qwen.status())['state'] == 'model_missing'
    qwen = LocalQwenClient(LocalQwenConfig(key_file=tmp_path / 'absent'))
    assert asyncio.run(qwen.status())['state'] == 'unavailable'
