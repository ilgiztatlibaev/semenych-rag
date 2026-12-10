import json
import pytest

from desktop_rag.pending_groups import select_plan


def source(identifier, **updates):
    value = {'source_id': identifier, 'sha256': 'same-binary', 'model': 'e5-current',
             'size': 100, 'extraction_key': 'xlsx-v2', 'kind': 'document',
             'visibility': 'shared', 'owner_id': None, 'min_role': 'guest',
             'evidence_kind': 'source', 'original_available': True,
             'path': '/different/'+identifier+'.xlsx', 'title': identifier+'.xlsx'}
    value.update(updates)
    return value


def checkpoint(identifier, points=10, **updates):
    return {'source_id': identifier, 'points': points, 'next_offset': points*100,
            'source': source(identifier, **updates)}


def test_choose_advanced_copy_then_release_peers_after_publication():
    copies = [checkpoint('a', 100), checkpoint('b', 50), checkpoint('c', 60)]
    blocked, plan = select_plan(copies, [], {'a', 'b', 'c'})
    assert blocked == {'b', 'c'} and plan[0]['canonical_id'] == 'a'
    ready = [source('a', status='ready', point_count=150)]
    blocked, plan = select_plan(copies[1:], ready, {'b', 'c'})
    assert blocked == set()
    assert plan[0]['canonical_id'] is None and plan[0]['ready_source_id'] == 'a'


def test_failed_or_skipped_preferred_peer_does_not_strand_remaining_copy():
    copies = [checkpoint('failed', 100), checkpoint('available', 20)]
    blocked, plan = select_plan(copies, [], {'available'})
    assert blocked == set() and plan[0]['canonical_id'] == 'available'
    assert plan[0]['source_ids'] == ('available',)


@pytest.mark.parametrize('change', [
    {'model': 'other-e5'}, {'extraction_key': 'xlsx-v3'},
    {'visibility': 'private', 'owner_id': 'alice'}, {'min_role': 'owner'},
    {'evidence_kind': 'generated_draft'}, {'kind': 'attachment'}, {'size': 101},
])
def test_same_sha_never_merges_different_model_extraction_or_access_scope(change):
    copies = [checkpoint('a', 100), checkpoint('b', 20, **change)]
    assert select_plan(copies, [], {'a', 'b'})[0] == set()


def test_unknown_model_and_individual_emails_are_not_grouped():
    copies = [checkpoint('a', 100, model=None), checkpoint('b', 20, model=None),
              checkpoint('mail-a', 100, kind='email'), checkpoint('mail-b', 20, kind='email')]
    blocked, plan = select_plan(copies, [], {r['source_id'] for r in copies})
    assert blocked == set() and plan == []


def test_raw_checkpoint_json_uses_explicit_collection_model_and_is_deterministic():
    a = checkpoint('a', 100)
    b = checkpoint('b', 100)
    for row in (a, b):
        row['model'] = row['source'].pop('model')
        row['source_json'] = json.dumps(row.pop('source'))
    first = select_plan([a, b], [], {'a', 'b'})
    second = select_plan([b, a], [], {'a', 'b'})
    assert first == second
    assert len(first[0]) == 1
    # An error record with the same SHA cannot release unfinished copies.
    assert select_plan([a, b], [source('old', status='error')], {'a', 'b'})[0] == first[0]
