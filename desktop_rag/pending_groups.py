"""Pure scheduling plan for compatible, unfinished binary copies.

No filesystem access or storage mutation occurs here. The caller must pass the
model identity stored for this collection on checkpoints whose source_json does
not include it, and queue_ids must exclude failed/skipped/unavailable sources.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
import json


def _source(record):
    row = dict(record)
    source = row.get('source')
    if source is None and isinstance(row.get('source_json'), str):
        try:
            source = json.loads(row['source_json'])
        except (ValueError, TypeError):
            return None
    if source is None:
        source = row
    if not isinstance(source, Mapping):
        return None
    value = dict(source)
    if not value.get('model'):
        value['model'] = row.get('model')
    value['source_id'] = row.get('source_id') or value.get('source_id')
    return value


def compatibility_key(record):
    """Return a conservative core-compatible deduplication key, or None.

    Paths, names and revision hints intentionally are not part of binary identity.
    The extraction key, model and access scope are mandatory and cannot be merged.
    Mail messages and sources without a separate original are never deduplicated.
    """
    source = _source(record)
    if not source or not source.get('original_available', True) or source.get('kind') == 'email':
        return None
    required = ('sha256', 'model', 'extraction_key', 'kind', 'visibility', 'min_role')
    if any(not isinstance(source.get(k), str) or not source[k] for k in required):
        return None
    size = source.get('size')
    if type(size) is not int or size < 0:
        return None
    if source['visibility'] not in ('shared', 'private'):
        return None
    if source['visibility'] == 'private' and not source.get('owner_id'):
        return None
    if source['min_role'] not in ('guest', 'member', 'owner'):
        return None
    evidence = source.get('evidence_kind', 'source')
    if evidence not in ('source', 'generated_draft', 'generated_summary'):
        return None
    return tuple(source[k] for k in ('sha256', 'model', 'size', 'extraction_key',
                                     'kind', 'visibility')) + (source.get('owner_id'), source['min_role'], evidence)


def _progress(record):
    def number(name):
        value = record.get(name, 0)
        return value if type(value) is int and value >= 0 else 0
    return number('points'), number('next_offset'), str(record.get('source_id', ''))


def select_plan(checkpoints: Iterable[Mapping], ready_rows: Iterable[Mapping],
                queue_ids: Iterable[str]) -> tuple[set[str], list[dict]]:
    """Temporarily block extra copies until their most advanced peer is ready.

    Returns (blocked_source_ids, preferred_groups). Each group's source_ids lists
    only currently eligible checkpoints. canonical_id is the preferred unfinished
    peer; ready_source_id instead means every copy is allowed through so that the
    normal core path can create aliases and clean its obsolete staged points.

    Recompute after publications and queue failures: an excluded/failed canonical
    cannot strand its peers. Unknown metadata is fail-open for scheduling (it is
    never grouped), while normal indexing and ACL checks remain authoritative.
    """
    available = set(queue_ids)
    ready = {}
    for raw in ready_rows:
        row = dict(raw)
        if row.get('status') != 'ready' or row.get('point_count', 1) <= 0:
            continue
        key = compatibility_key(row)
        if key is not None:
            ready.setdefault(key, row.get('source_id'))
    groups = defaultdict(list)
    for raw in checkpoints:
        row = dict(raw)
        identifier = row.get('source_id')
        if identifier not in available:
            continue
        key = compatibility_key(row)
        if key is not None:
            groups[key].append(row)
    blocked, preferred = set(), []
    for key, members in groups.items():
        ids = tuple(sorted({r['source_id'] for r in members}))
        published = ready.get(key)
        canonical = None if published else max(members, key=_progress)['source_id']
        if canonical is not None:
            blocked.update(identifier for identifier in ids if identifier != canonical)
        preferred.append({'canonical_id': canonical, 'ready_source_id': published,
                          'source_ids': ids, 'copies': len(ids),
                          'points': max(_progress(row)[0] for row in members)})
    preferred.sort(key=lambda group: group['source_ids'])
    return blocked, preferred
