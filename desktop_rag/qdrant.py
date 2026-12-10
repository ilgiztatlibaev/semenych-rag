"""Qdrant server REST client. Vector storage never falls back to SQLite."""
import json
from pathlib import Path
from .errors import BackendUnavailable


class QdrantStore:
    def __init__(self, config):
        import httpx
        self.config = config
        headers = {}
        if config.qdrant_key_file:
            headers['api-key'] = Path(config.qdrant_key_file).read_text('utf-8').strip()
            if len(headers['api-key']) < 24:
                raise ValueError('Invalid Qdrant authentication key')
        self.http = httpx.Client(base_url=config.qdrant_url, headers=headers,
                                 timeout=config.timeout, trust_env=False)
        self.path = '/collections/' + config.collection

    def _call(self, method, path, body=None):
        import httpx
        try:
            response = self.http.request(method, path, json=body)
        except httpx.TransportError as error:
            raise BackendUnavailable('Qdrant transport unavailable') from error
        if response.status_code >= 400:
            # Do not log request headers, payload texts or local private paths.
            raise BackendUnavailable('Qdrant request failed: HTTP ' + str(response.status_code))
        data = response.json()
        if data.get('status') not in ('ok', None):
            raise BackendUnavailable('Qdrant operation failed')
        return data.get('result', data)

    def ensure(self, dimension=384):
        response = self.http.get(self.path)
        created = response.status_code == 404
        indexes = {}
        if response.status_code == 404:
            self._call('PUT', self.path, {
                'vectors': {'size': dimension, 'distance': 'Cosine', 'on_disk': True},
                'hnsw_config': {'m': 16, 'ef_construct': 100, 'on_disk': True},
                'on_disk_payload': True,
            })
        elif response.status_code == 200:
            data = response.json()['result']
            vectors = data['config']['params']['vectors']
            indexes = data.get('payload_schema', {})
            if vectors.get('size') != dimension or vectors.get('distance') != 'Cosine':
                raise BackendUnavailable('Existing Qdrant collection has an incompatible vector schema')
        else:
            raise BackendUnavailable('Qdrant is unavailable: HTTP ' + str(response.status_code))
        for field in ('source_id', 'revision', 'model', 'visibility', 'owner_id', 'mail_source', 'min_role'):
            if field not in indexes:
                self._call('PUT', self.path + '/index?wait=true', {'field_name': field, 'field_schema': 'keyword'})
            elif indexes[field].get('data_type') != 'keyword':
                raise BackendUnavailable('Existing Qdrant payload index has an incompatible type')
        if 'position' not in indexes:
            self._call('PUT', self.path + '/index?wait=true', {'field_name': 'position', 'field_schema': 'integer'})
        elif indexes['position'].get('data_type') != 'integer':
            raise BackendUnavailable('Existing Qdrant position index has an incompatible type')
        if 'text' not in indexes:
            self._call('PUT', self.path + '/index?wait=true', {
                'field_name': 'text', 'field_schema': {'type': 'text', 'tokenizer': 'word', 'lowercase': True,
                                                     'min_token_len': 2, 'max_token_len': 40, 'on_disk': True}})
        if 'published' not in indexes:
            self._call('PUT', self.path + '/index?wait=true', {'field_name': 'published', 'field_schema': 'bool'})
        if 'evidence_kind' not in indexes:
            self._call('PUT', self.path + '/index?wait=true', {'field_name': 'evidence_kind', 'field_schema': 'keyword'})
        return {'created': created}

    def upsert(self, points):
        if points:
            self._wait('PUT', self.path + '/points?wait=true', {'points': points})

    def _wait(self, method, path, body):
        """A returned WAL acknowledgement is not a durable checkpoint barrier."""
        result = self._call(method, path, body)
        if not isinstance(result, dict) or result.get('status') != 'completed':
            raise BackendUnavailable('Qdrant update completion was not confirmed')
        return result

    def delete_source(self, source_id, except_revision=None):
        conditions = {'must': [{'key': 'source_id', 'match': {'value': source_id}}]}
        if except_revision:
            conditions['must_not'] = [{'key': 'revision', 'match': {'value': except_revision}}]
        self._call('POST', self.path + '/points/delete?wait=true', {'filter': conditions})

    def set_payload(self, payload, filters):
        self._wait('POST', self.path + '/points/payload?wait=true', {'payload': payload, 'filter': filters})

    def set_payload_ids(self, payload, identifiers):
        """Update a bounded page, returning only after Qdrant applied it."""
        if not identifiers:
            return
        if len(identifiers) > 4096:
            raise ValueError('Qdrant payload page is too large')
        self._wait('POST', self.path + '/points/payload?wait=true',
                   {'payload': payload, 'points': list(identifiers)})

    def set_payload_batched(self, payload, filters, batch_size=1024):
        """Apply payload by ID pages instead of one unbounded filter update.

        The caller must finish all upserts first and keep the selected revision
        immutable during this call. Source/revision filters are stable selectors;
        publication metadata must not become ready until this method returns.
        A failed call may have applied some pages. Retrying the whole operation
        is idempotent and keeps the previous durable ingestion checkpoint valid.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 4096:
            raise ValueError('Invalid Qdrant payload page size')
        if not isinstance(filters, dict) or not filters:
            raise ValueError('A scoped Qdrant payload filter is required')
        offset, applied = None, 0
        seen_offsets = set()
        while True:
            body = {'limit': batch_size, 'filter': filters, 'with_payload': False, 'with_vector': False}
            if offset is not None:
                body['offset'] = offset
            page = self._call('POST', self.path + '/points/scroll', body)
            identifiers = [point['id'] for point in page.get('points', [])]
            next_offset = page.get('next_page_offset')
            if len(identifiers) > batch_size or (next_offset is not None and not identifiers):
                raise BackendUnavailable('Qdrant returned an invalid payload page')
            self.set_payload_ids(payload, identifiers)
            applied += len(identifiers)
            if next_offset is None:
                return applied
            if next_offset in seen_offsets:
                raise BackendUnavailable('Qdrant payload pagination did not advance')
            seen_offsets.add(next_offset)
            offset = next_offset

    def publish_revision(self, filters, expected_count, batch_size=8192):
        """Publish one immutable revision in bounded position-index ranges.

        Ingestion assigns dense positions starting at zero. Using that integer
        index avoids retrieving random UUID pages and revisiting most segments
        for each small ID update. Completed ranges are skipped on retry. Only a
        confirmed full count allows the caller to commit ready metadata.
        """
        if (isinstance(expected_count, bool) or not isinstance(expected_count, int)
                or expected_count < 1):
            raise ValueError('Invalid Qdrant revision point count')
        if (isinstance(batch_size, bool) or not isinstance(batch_size, int)
                or not 1 <= batch_size <= 16384):
            raise ValueError('Invalid Qdrant publication range size')
        required = {'source_id', 'revision'}
        conditions = filters.get('must', []) if isinstance(filters, dict) else []
        scoped = {condition.get('key') for condition in conditions
                  if isinstance(condition, dict) and condition.get('key') in required
                  and isinstance(condition.get('match', {}).get('value'), str)
                  and condition['match']['value']}
        if scoped != required:
            raise ValueError('Publication requires one source and revision')
        if self.count_filter(filters) != expected_count:
            raise BackendUnavailable('Qdrant revision point count mismatch before publication')
        for start in range(0, expected_count, batch_size):
            page = {'must': [filters, {'key': 'position', 'range': {
                'gte': start, 'lt': min(start + batch_size, expected_count)}}],
                'must_not': [{'key': 'published', 'match': {'value': True}}]}
            if self.count_filter(page):
                self._wait('POST', self.path + '/points/payload?wait=true',
                           {'payload': {'published': True}, 'filter': page})
        complete = {'must': [filters, {'key': 'published', 'match': {'value': True}},
                             {'key': 'position', 'range': {'gte': 0, 'lt': expected_count}}]}
        if self.count_filter(complete) != expected_count:
            raise BackendUnavailable('Qdrant revision publication point count mismatch')
        return expected_count

    def delete_revision(self, source_id, revision):
        self._call('POST', self.path + '/points/delete?wait=true', {'filter': {'must': [
            {'key': 'source_id', 'match': {'value': source_id}},
            {'key': 'revision', 'match': {'value': revision}},
        ]}})

    def delete_filter(self, filters):
        self._call('POST', self.path + '/points/delete?wait=true', {'filter': filters})

    def count_filter(self, filters):
        return int(self._call('POST', self.path + '/points/count', {'exact': True, 'filter': filters})['count'])

    def query(self, vector, limit, filters):
        result = self._call('POST', self.path + '/points/query', {
            'query': vector, 'limit': limit, 'filter': filters,
            'with_payload': True, 'with_vector': False,
        })
        return result.get('points', [])

    def get(self, identifier):
        result = self._call('POST', self.path + '/points', {
            'ids': [identifier], 'with_payload': True, 'with_vector': False,
        })
        return result[0] if result else None

    def scroll(self, source_id, limit=24, offset=None):
        body = {'limit': limit, 'with_payload': True, 'with_vector': False,
                'filter': {'must': [{'key': 'source_id', 'match': {'value': source_id}}]},
                'order_by': {'key': 'position', 'direction': 'asc', 'start_from': int(offset or 0)}}
        result = self._call('POST', self.path + '/points/scroll', body)
        points = result.get('points', [])
        # Ordered scroll uses numeric start_from rather than the UUID cursor.
        result['next_page_offset'] = (points[-1]['payload']['position'] + 1) if len(points) >= limit else None
        return result

    def info(self):
        response = self.http.get(self.path)
        if response.status_code == 404:
            return {'collection_exists': False, 'points_count': 0}
        if response.status_code != 200:
            raise RuntimeError('Qdrant status unavailable: HTTP ' + str(response.status_code))
        value = response.json()['result']
        return {'collection_exists': True, 'points_count': value.get('points_count', 0),
                'indexed_vectors_count': value.get('indexed_vectors_count', 0),
                'collection_status': value.get('status'), 'vector_dimension': 384}

    def count_source(self, source_id, revision):
        result = self._call('POST', self.path + '/points/count', {
            'exact': True, 'filter': {'must': [
                {'key': 'source_id', 'match': {'value': source_id}},
                {'key': 'revision', 'match': {'value': revision}},
            ]}})
        return int(result['count'])

    def close(self):
        self.http.close()
