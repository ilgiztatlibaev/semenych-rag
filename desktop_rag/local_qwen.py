"""Loopback-only Qwen inference. No remote provider or paid fallback exists here."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

import httpx


class LocalQwenError(RuntimeError):
    def __init__(self, message, *, code='local_model_unavailable', http_status=503):
        super().__init__(message)
        self.code, self.http_status = code, http_status


@dataclass(frozen=True)
class LocalQwenConfig:
    base_url: str = 'http://127.0.0.1:28081/v1'
    model: str = 'local-model'
    key_file: Path = Path('secrets/llm.key')
    timeout: float = 180.0
    max_input_chars: int = 42000

    def __post_init__(self):
        try:
            parsed = urlsplit(self.base_url)
            port = parsed.port
        except ValueError:
            raise ValueError('Invalid local Qwen endpoint') from None
        if (parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost', '::1')
                or parsed.username or parsed.password or parsed.path.rstrip('/') != '/v1'
                or parsed.query or parsed.fragment or port is None or not 1024 <= port <= 65535):
            raise ValueError('Qwen must use a private loopback /v1 endpoint')
        if not re.fullmatch(r'[A-Za-z0-9._/-]{1,120}', self.model):
            raise ValueError('Invalid local Qwen model identifier')
        if not 5 <= self.timeout <= 300 or not 4000 <= self.max_input_chars <= 80000:
            raise ValueError('Invalid local Qwen request limits')

    @classmethod
    def from_env(cls):
        return cls(
            base_url=os.environ.get('RAG_LLM_URL', cls.base_url).rstrip('/'),
            model=os.environ.get('RAG_LLM_MODEL', cls.model),
            key_file=Path(os.environ.get('RAG_LLM_KEY_FILE', str(cls.key_file))),
            timeout=float(os.environ.get('RAG_LLM_TIMEOUT', '180')),
            max_input_chars=int(os.environ.get('RAG_LLM_INPUT_CHARS', '42000')),
        )


class LocalQwenClient:
    def __init__(self, config=None, *, transport=None):
        self.config = config or LocalQwenConfig.from_env()
        self.transport = transport

    def _client(self, *, status=False):
        try:
            path = Path(self.config.key_file)
            if path.stat().st_size > 8192:
                raise ValueError('key too large')
            key = path.read_text('utf-8').strip()
            if not re.fullmatch(r'[!-~]{16,512}', key):
                raise ValueError('invalid key')
        except (OSError, UnicodeError, ValueError):
            raise LocalQwenError('Не найден ключ доступа к локальной Qwen.', code='local_model_configuration') from None
        return httpx.AsyncClient(
            base_url=self.config.base_url.rstrip('/')+'/',
            headers={'Authorization': 'Bearer '+key},
            timeout=httpx.Timeout(5.0 if status else self.config.timeout, connect=3.0, write=15.0, pool=5.0),
            trust_env=False, follow_redirects=False, transport=self.transport,
        )

    async def status(self):
        """List registered models without loading weights or generating tokens."""
        result = {'local': True, 'provider': 'llama.cpp', 'model': self.config.model,
                  'available': False, 'ready': False, 'loaded': False, 'state': 'unavailable'}
        try:
            async with self._client(status=True) as client:
                response = await client.get('models')
            if response.status_code != 200:
                return result
            data = response.json()
            models = data.get('data', [])
            model = next((item for item in models if item.get('id') == self.config.model), None)
            if model is None:
                return dict(result, state='model_missing')
            state = model.get('status', {})
            state = state.get('value', 'registered') if isinstance(state, dict) else str(state)
            result.update(available=True, ready=True, loaded=state in ('loaded', 'running', 'ready'), state=state)
            args = model.get('status', {}).get('args', []) if isinstance(model.get('status'), dict) else []
            if isinstance(args, list):
                for flag, public_key in (('--model', 'file'), ('--ctx-size', 'context_tokens')):
                    if flag in args and args.index(flag)+1 < len(args):
                        value = args[args.index(flag)+1]
                        if public_key == 'file':
                            result[public_key] = str(value).replace('\\', '/').rsplit('/', 1)[-1]
                        else:
                            try:
                                result[public_key] = int(value)
                            except (ValueError, TypeError):
                                pass
            return result
        except (httpx.HTTPError, ValueError, TypeError, AttributeError, LocalQwenError):
            return result

    async def answer(self, messages, *, max_tokens=900):
        if not isinstance(messages, (list, tuple)) or not 1 <= len(messages) <= 24:
            raise LocalQwenError('Нет вопроса для локальной Qwen.', code='invalid_messages', http_status=422)
        clean = []
        for item in messages:
            if (not isinstance(item, dict) or item.get('role') not in ('system', 'user', 'assistant')
                    or not isinstance(item.get('content'), str) or not item['content'].strip()):
                raise LocalQwenError('Неверный формат вопроса.', code='invalid_messages', http_status=422)
            clean.append({'role': item['role'], 'content': item['content']})
        if clean[-1]['role'] != 'user':
            raise LocalQwenError('Последним сообщением должен быть вопрос.', code='invalid_messages', http_status=422)
        if sum(len(item['content']) for item in clean) > self.config.max_input_chars:
            raise LocalQwenError('Выберите меньше документов или сократите вопрос.', code='context_limit', http_status=422)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 32 <= max_tokens <= 1800:
            raise ValueError('Invalid local Qwen output limit')
        body = {'model': self.config.model, 'messages': clean, 'max_tokens': max_tokens,
                'temperature': 0.0, 'stream': False,
                'response_format': {'type': 'json_object'},
                'chat_template_kwargs': {'enable_thinking': False}}
        started = time.monotonic()
        try:
            async with self._client() as client:
                response = await client.post('chat/completions', json=body)
        except httpx.TimeoutException:
            raise LocalQwenError('Локальная Qwen не успела ответить. Выберите меньше документов и повторите вопрос.',
                                 code='local_model_timeout', http_status=504) from None
        except httpx.HTTPError:
            raise LocalQwenError('Нет связи с локальной Qwen. Проверьте запуск модели на компьютере.') from None
        if response.status_code in (400, 413):
            raise LocalQwenError('Локальная Qwen не смогла обработать выбранный объём текста. Выберите меньше документов.',
                                 code='context_limit', http_status=422)
        if response.status_code == 429:
            raise LocalQwenError('Локальная Qwen занята. Повторите вопрос через несколько секунд.', code='local_model_busy', http_status=429)
        if response.status_code != 200:
            raise LocalQwenError('Локальная Qwen временно недоступна.')
        try:
            data = response.json()
            text = data['choices'][0]['message']['content']
            if not isinstance(text, str):
                raise ValueError('non-text response')
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
            if not text:
                raise ValueError('empty response')
            usage = {key: value for key, value in data.get('usage', {}).items()
                     if key in ('prompt_tokens', 'completion_tokens', 'total_tokens') and type(value) is int and value >= 0}
            result = {'answer': text, 'model': self.config.model, 'local': True, 'usage': usage,
                      'elapsed_ms': round((time.monotonic()-started)*1000),
                      'finish_reason': str(data['choices'][0].get('finish_reason') or '')}
            speed = data.get('timings', {}).get('predicted_per_second')
            if isinstance(speed, (int, float)) and math.isfinite(speed) and speed >= 0:
                result['tokens_per_second'] = round(speed, 2)
            return result
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            raise LocalQwenError('Локальная Qwen вернула пустой или непонятный ответ.', code='local_model_response') from None


async def answer(messages, *, max_tokens=900):
    return await LocalQwenClient().answer(messages, max_tokens=max_tokens)


async def status():
    return await LocalQwenClient().status()
