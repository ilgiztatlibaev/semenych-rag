"""Classic dense retrieval controls, document grouping and access boundaries."""
from dataclasses import replace
import json
import math
import re

import pytest

from desktop_rag import RagConfig, RagService
from desktop_rag.errors import BackendUnavailable
from test_desktop_rag import Vectors


class Encoder:
    identity = 'fixture-e5-shape'
    dimension = 384
    reranker_identity = 'fixture-cross-encoder'

    def __init__(self):
        self.queries = []
        self.rerank_calls = []

    def spans(self, text, *args):
        if text.strip():
            yield 0, len(text), text

    def encode(self, texts, query=False):
        if query:
            self.queries.extend(texts)
            return [[1.0] + [0.0] * 383 for _ in texts]
        results = []
        for text in texts:
            match = re.search(r'score=(0\.\d+)', text)
            score = float(match[1]) if match else .5
            results.append([score, math.sqrt(1-score*score)] + [0.0] * 382)
        return results

    def rerank(self, query, texts):
        self.rerank_calls.append((query, texts))
        return [10.0 if 'promote' in text else -5.0 for text in texts]


class Store(Vectors):
    def __init__(self):
        super().__init__()
        self.queries = []

    def query(self, vector, limit, filters):
        self.queries.append((vector, limit, filters))
        return super().query(vector, limit, filters)


@pytest.fixture
def service(tmp_path):
    config = RagConfig(data=tmp_path/'state', model=tmp_path/'model',
                       work_index=tmp_path/'work.sqlite3', work_root=tmp_path)
    return RagService(config, encoder=Encoder(), vector_store=Store())


def index(service, root, source_id, suffix='.pdf', text='score=0.8 original', **kwargs):
    path = root/(source_id+suffix)
    path.write_text(text, encoding='utf-8')
    return service.index_text(path, text, source_id=source_id, **kwargs)


def test_default_search_is_one_dense_query_without_keyword_or_lexical_ranking(service, tmp_path, monkeypatch):
    index(service, tmp_path, 'letter')
    def forbidden(*args, **kwargs):
        raise AssertionError('Keyword/lexical retrieval is not part of this flow')
    monkeypatch.setattr('desktop_rag.service.technical_anchors', forbidden)
    monkeypatch.setattr('desktop_rag.service.rerank', forbidden)
    result = service.search_documents('SMTP №682', top_k=10)
    assert len(service.vectors.queries) == 1 and service.encoder.queries == ['SMTP №682']
    assert '"key": "text"' not in json.dumps(service.vectors.last_query)
    assert result['stats']['retrieval'] == 'dense_vector'
    assert result['documents'][0]['source_id'] == 'letter'
    doc = result['documents'][0]
    assert doc['url'].startswith('rag://passage/')
    assert doc['download_url'].startswith('rag://original/')
    assert doc['excerpts'][0]['text'] == 'score=0.8 original'
    assert doc['score'] == pytest.approx(.8)


def test_type_constraint_is_applied_before_top_candidates_are_selected(service, tmp_path):
    index(service, tmp_path, 'letter', '.pdf', 'score=0.7 target')
    path = tmp_path/'spreadsheet.xlsx'
    path.write_text('table original', encoding='utf-8')
    service.index_text(path, [{'text': 'score=0.99 table '+str(i)} for i in range(600)], source_id='table')
    result = service.search_documents('request', file_type='pdf', top_k=1)
    assert [doc['source_id'] for doc in result['documents']] == ['letter']
    assert result['stats']['retrieved_chunks'] == 1
    selector = service.vectors.last_query
    assert {'key': 'source_id', 'match': {'any': ['letter']}} in selector['must']


def test_cosine_threshold_is_applied_before_grouping(service, tmp_path):
    index(service, tmp_path, 'lower', text='score=0.79 lower')
    index(service, tmp_path, 'higher', text='score=0.91 higher')
    result = service.search_documents('request', min_score=.8)
    assert [doc['source_id'] for doc in result['documents']] == ['higher']
    assert result['stats']['matched_chunks'] == 1


def test_user_scope_and_type_constraints_never_expose_private_or_owner_only_documents(service, tmp_path):
    index(service, tmp_path, 'shared', text='score=0.5 shared')
    index(service, tmp_path, 'private', text='score=0.99 private', user_id='alice', visibility='private')
    index(service, tmp_path, 'owner-only', suffix='.eml', text='score=0.98 mail', kind='email')
    guest = service.search_documents('request', user_role='guest', source_ids=['shared', 'private', 'owner-only'])
    assert [doc['source_id'] for doc in guest['documents']] == ['shared']
    owner = service.search_documents('request', user_role='owner', user_id='bob')
    assert 'private' not in {doc['source_id'] for doc in owner['documents']}
    alice = service.search_documents('request', user_role='member', user_id='alice', source_ids=['private'])
    assert alice['documents'][0]['source_id'] == 'private'
    assert service.search_documents('request', user_role='guest', source_ids=['private'])['documents'] == []


def test_source_alias_scope_resolves_canonical_without_expanding_to_other_documents(service, tmp_path):
    path=tmp_path/'letter.pdf'; path.write_text('original', encoding='utf-8')
    service.index_text(path, 'score=0.8 letter', source_id='canonical')
    assert service.index_text(path, 'score=0.8 letter', source_id='alias')['duplicate']
    index(service, tmp_path, 'unselected', text='score=0.99 other')
    result = service.search_documents('request', source_ids=['alias'])
    assert [doc['source_id'] for doc in result['documents']] == ['canonical']
    assert service.search_documents('request', source_ids=[])['documents'] == []


def test_partial_publication_is_excluded_before_ann_limit(service, tmp_path):
    import copy
    index(service, tmp_path, 'ready', text='score=0.5 ready')
    point = next(iter(service.vectors.points.values()))
    for i in range(150):
        staged=copy.deepcopy(point)
        staged['id']='unready-'+str(i)
        staged['vector'][0]=1.0
        staged['payload'].update(source_id='staged',revision='pending',published=True)
        service.vectors.points[staged['id']]=staged
    with service.db() as db:
        db.execute('INSERT INTO publication_inflight VALUES(?,?)', ('staged','pending'))
    result = service.search_documents('request',top_k=1)
    assert result['documents'][0]['source_id'] == 'ready'
    assert result['stats']['retrieved_chunks'] == 1


def test_results_are_distinct_documents_with_bounded_excerpts_and_copy_deduplication(service, tmp_path):
    path=tmp_path/'first.pdf'; path.write_text('same bytes',encoding='utf-8')
    pieces=[{'locator':'part '+str(i),'text':'score=0.9 passage '+str(i)} for i in range(5)]
    service.index_text(path,pieces,source_id='first',kind='document')
    service.index_text(path,pieces,source_id='copy',kind='upload')
    index(service,tmp_path,'second',text='score=0.8 second')
    result=service.search_documents('request',top_k=2)
    assert len(result['documents'])==2
    assert result['documents'][0]['source_id']=='first'
    assert len(result['documents'][0]['excerpts'])==3
    assert len({doc['sha256'] for doc in result['documents']})==2
    assert result['stats']['returned_documents']==2


def test_optional_rerank_is_cross_encoder_only_and_keeps_raw_cosine_score(service,tmp_path,monkeypatch):
    service.config=replace(service.config, encoder_backend='http',embedding_key_file=tmp_path/'key',reranker_backend='http')
    index(service,tmp_path,'dense-first',text='score=0.95 lexical boilerplate')
    index(service,tmp_path,'reranked-first',text='score=0.6 promote')
    monkeypatch.setattr('desktop_rag.service.rerank',lambda *a,**k: (_ for _ in ()).throw(AssertionError('lexical fallback')))
    result=service.search_documents('request',rerank=True)
    assert result['documents'][0]['source_id']=='reranked-first'
    assert result['documents'][0]['score']==pytest.approx(.6)
    assert result['documents'][0]['rerank_score']==10
    assert result['stats']['rerank_candidates']==2
    filtered=service.search_documents('request',rerank=True,min_score=.8)
    assert [doc['source_id'] for doc in filtered['documents']]==['dense-first']


def test_rerank_does_not_fall_back_to_lexical_backend(service,tmp_path):
    index(service,tmp_path,'letter')
    with pytest.raises(BackendUnavailable,match='cross-encoder'):
        service.search_documents('request',rerank=True)


@pytest.mark.parametrize('arguments',[
    {'query':''},{'query':'x'*4001},{'query':'valid','top_k':0},{'query':'valid','top_k':31},
    {'query':'valid','top_k':True},{'query':'valid','min_score':float('nan')},
    {'query':'valid','min_score':1.01},{'query':'valid','file_type':'exe'},
    {'query':'valid','rerank':1},{'query':'valid','source_ids':['x']*51},
    {'query':'valid','source_ids':'all'},
])
def test_invalid_search_controls_fail_before_inference(service,arguments):
    with pytest.raises(ValueError):
        service.search_documents(**arguments)
    assert service.encoder.queries==[] and service.vectors.queries==[]
