"""Checked local ONNX embeddings plus an optional authenticated loopback worker."""
import hashlib
import json
from pathlib import Path
import threading
from .errors import BackendUnavailable


class OnnxEncoder:
    dimension = 384

    def __init__(self, directory: Path, threads=4):
        self.directory, self.threads = Path(directory), threads
        self._session = self._tokenizer = self._identity = None
        self._lock = threading.RLock()

    def _load(self):
        try:
            self._load_checked_model()
        except BackendUnavailable:
            raise
        except Exception as error:
            raise BackendUnavailable('Local embedding model unavailable: ' + type(error).__name__) from error

    def _load_checked_model(self):
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            import onnxruntime as ort
            from tokenizers import Tokenizer
            manifest = json.loads((self.directory / 'manifest.json').read_text('utf-8'))
            if manifest.get('repository') != 'intfloat/multilingual-e5-small':
                raise ValueError('Unexpected embedding model')
            checked = {}
            for name in ('model.onnx', 'tokenizer.json'):
                expected = manifest.get('files', {}).get(name)
                path = (self.directory / name).resolve()
                if path.parent != self.directory.resolve() or not isinstance(expected, str) or len(expected) != 64:
                    raise ValueError('Invalid model manifest')
                with path.open('rb') as stream:
                    actual = hashlib.file_digest(stream, 'sha256').hexdigest()
                if actual != expected:
                    raise ValueError('Embedding model integrity check failed')
                checked[name] = actual
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            options.enable_cpu_mem_arena = False
            session = ort.InferenceSession(str(self.directory / 'model.onnx'), sess_options=options,
                                          providers=['CPUExecutionProvider'])
            tokenizer = Tokenizer.from_file(str(self.directory / 'tokenizer.json'))
            tokenizer.enable_truncation(max_length=512)
            tokenizer.enable_padding(pad_id=1, pad_token='<pad>')
            self._identity = 'multilingual-e5-small:' + hashlib.sha256(json.dumps(checked, sort_keys=True).encode()).hexdigest()[:20] + ':mean-l2-v1'
            self._tokenizer, self._session = tokenizer, session

    @property
    def identity(self):
        self._load()
        return self._identity

    def spans(self, text: str, tokens=350, overlap=48):
        """Return exact source character spans; never decode/rewrite source text."""
        self._load()
        if not isinstance(text, str) or not text.strip():
            return
        with self._lock:
            # Long input must be chunked before model truncation.
            self._tokenizer.no_truncation()
            try:
                encoding = self._tokenizer.encode(text, add_special_tokens=False)
            finally:
                self._tokenizer.enable_truncation(max_length=512)
        offsets = [(a, b) for a, b in encoding.offsets if b > a]
        step = tokens - overlap
        for start in range(0, len(offsets), step):
            segment = offsets[start:start + tokens]
            if not segment:
                break
            a, b = segment[0][0], segment[-1][1]
            if text[a:b].strip():
                yield a, b, text[a:b]
            if start + tokens >= len(offsets):
                break

    def encode(self, texts, query=False):
        self._load()
        import numpy as np
        if not texts:
            return []
        prefix = 'query: ' if query else 'passage: '
        with self._lock:
            encoded = self._tokenizer.encode_batch([prefix + str(text) for text in texts])
            feeds = {
                'input_ids': np.asarray([item.ids for item in encoded], dtype=np.int64),
                'attention_mask': np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
            }
            names = {item.name for item in self._session.get_inputs()}
            if 'token_type_ids' in names:
                feeds['token_type_ids'] = np.zeros_like(feeds['input_ids'])
            try:
                hidden = self._session.run(None, feeds)[0]
            except Exception as error:
                raise BackendUnavailable('Local embedding inference failed: ' + type(error).__name__) from error
        if hidden.ndim != 3 or hidden.shape[-1] != self.dimension:
            raise BackendUnavailable('Unexpected embedding tensor shape')
        mask = feeds['attention_mask'][..., None]
        vectors = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
        vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        if not np.isfinite(vectors).all():
            raise BackendUnavailable('Non-finite embedding')
        return vectors.astype('float32').tolist()


class HTTPEncoder:
    """Use one authenticated local GPU worker for both passages and queries."""
    dimension = 384
    http_batch_size = 128
    span_batch_size = 32
    span_batch_chars = 200_000

    def __init__(self, url, key_file, timeout=120):
        import httpx
        key = Path(key_file).read_text('utf-8').strip()
        if len(key) < 24:
            raise ValueError('Invalid embedding worker key')
        self.http = httpx.Client(base_url=url, headers={'Authorization': 'Bearer ' + key},
                                 timeout=timeout, trust_env=False)
        self._identity = None
        self.reranker_identity = None

    def _call(self, path, body=None):
        import httpx
        try:
            response = self.http.get(path) if body is None else self.http.post(path, json=body)
        except httpx.TransportError as error:
            raise BackendUnavailable('Local embedding worker transport unavailable') from error
        if response.status_code != 200:
            raise BackendUnavailable('Local embedding worker unavailable: HTTP ' + str(response.status_code))
        try:
            return response.json()
        except ValueError as error:
            raise BackendUnavailable('Local embedding worker returned an invalid response') from error

    @property
    def identity(self):
        if self._identity is None:
            value = self._call('/health')
            if value.get('ready') is not True or value.get('dimension') != self.dimension or not isinstance(value.get('model'), str):
                raise BackendUnavailable('Local embedding worker is not ready')
            self._identity = value['model']
        return self._identity

    def spans(self, text, tokens=350, overlap=48):
        if not isinstance(text, str) or not text.strip():
            return
        # Bound worker request memory even for a newly uploaded plain-text file.
        width, carry = 60000, 800
        for base in range(0, len(text), width - carry):
            segment = text[base:base + width]
            value = self._call('/spans', {'text': segment, 'tokens': tokens, 'overlap': overlap})
            if value.get('model') != self.identity:
                raise BackendUnavailable('Embedding worker model changed during ingestion')
            for span in value.get('spans', []):
                if (not isinstance(span, list) or len(span) != 3 or type(span[0]) is not int or type(span[1]) is not int
                        or not 0 <= span[0] < span[1] <= len(segment) or span[2] != segment[span[0]:span[1]]):
                    raise BackendUnavailable('Invalid tokenizer source span')
                yield base + span[0], base + span[1], span[2]
            if base + width >= len(text):
                break

    def spans_many(self, texts, tokens=350, overlap=48):
        """Tokenize bounded groups of source pieces in one local request."""
        if not isinstance(texts, (list, tuple)) or any(not isinstance(text, str) for text in texts):
            raise ValueError('Expected source text list')
        output = [None] * len(texts)
        pending, characters = [], 0

        def flush():
            if not pending:
                return
            value = self._call('/spans/batch', {'texts': [text for _, text in pending],
                                               'tokens': tokens, 'overlap': overlap})
            spans = value.get('spans')
            if value.get('model') != self.identity or not isinstance(spans, list) or len(spans) != len(pending):
                raise BackendUnavailable('Invalid batch tokenizer response')
            for (index, text), source_spans in zip(pending, spans):
                if not isinstance(source_spans, list):
                    raise BackendUnavailable('Invalid batch tokenizer source spans')
                checked = []
                for span in source_spans:
                    if (not isinstance(span, list) or len(span) != 3 or type(span[0]) is not int or type(span[1]) is not int
                            or not 0 <= span[0] < span[1] <= len(text) or span[2] != text[span[0]:span[1]]):
                        raise BackendUnavailable('Invalid batch tokenizer source span')
                    checked.append(tuple(span))
                output[index] = checked
            pending.clear()

        for index, text in enumerate(texts):
            if not text.strip():
                output[index] = []
                continue
            if len(text) > 60_000:
                flush()
                characters = 0
                output[index] = list(self.spans(text, tokens, overlap))
                continue
            if pending and (len(pending) >= self.span_batch_size or characters + len(text) > self.span_batch_chars):
                flush()
                characters = 0
            pending.append((index, text))
            characters += len(text)
        flush()
        return output

    def encode(self, texts, query=False):
        import math
        if not texts:
            return []
        combined = []
        offset = 0
        while offset < len(texts):
            # Bound even worst-case JSON escaping below the worker request cap.
            batch, characters = [], 0
            while offset < len(texts) and len(batch) < self.http_batch_size:
                text = texts[offset]
                if not isinstance(text, str):
                    raise ValueError('Expected embedding text')
                if batch and characters + len(text) > 200_000:
                    break
                batch.append(text)
                characters += len(text)
                offset += 1
            result = self._call('/encode', {'texts': batch, 'query': bool(query)})
            vectors = result.get('vectors')
            if result.get('model') != self.identity or result.get('dimension') != self.dimension:
                raise BackendUnavailable('Embedding worker model changed')
            if (not isinstance(vectors, list) or len(vectors) != len(batch)
                    or any(not isinstance(vector, list) or len(vector) != self.dimension
                           or any(type(number) not in (int, float) or not math.isfinite(number) for number in vector)
                           for vector in vectors)):
                raise BackendUnavailable('Invalid local embedding response')
            combined.extend(vectors)
        return combined

    def close(self):
        self.http.close()

    def rerank(self, query, texts):
        import math
        result = self._call('/rerank', {'query': query, 'texts': texts})
        scores, model = result.get('scores'), result.get('model')
        if (not isinstance(model, str) or not model or not isinstance(scores, list) or len(scores) != len(texts)
                or any(type(score) not in (int, float) or not math.isfinite(score) for score in scores)):
            raise BackendUnavailable('Invalid local reranking response')
        if self.reranker_identity is not None and model != self.reranker_identity:
            raise BackendUnavailable('Local reranker model changed')
        self.reranker_identity = model
        return scores
