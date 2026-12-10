"""Selected-document context is not limited by document-card presentation."""
import copy

import pytest

from test_desktop_document_search import service, index


def test_context_retrieval_returns_all_seven_table_rows_in_one_dense_request(service,tmp_path,monkeypatch):
    path=tmp_path/'amounts.xlsx'; path.write_text('table original',encoding='utf-8')
    amounts=[125,250,375,500,625,750,875]
    rows=[{'locator':'Лист1, строка '+str(i+1), 'text':f'score=0.9 Строка {i+1}; сумма: {amount} руб.'}
          for i,amount in enumerate(amounts)]
    service.index_text(path,rows,source_id='amounts')
    cards=service.search_documents('Суммы',top_k=1)
    assert len(cards['documents'][0]['excerpts'])==3  # Presentation remains unchanged.
    service.vectors.queries.clear()
    service.encoder.queries.clear()
    def forbidden(*args,**kwargs):
        raise AssertionError('No lexical or card retrieval in the context path')
    monkeypatch.setattr('desktop_rag.service.technical_anchors',forbidden)
    monkeypatch.setattr(service,'search_documents',forbidden)
    passages=service.retrieve_passages('Какие суммы указаны в таблице?',['amounts'],k=32)
    assert len(passages)==7
    assert {hit['position'] for hit in passages}==set(range(7))
    assert all(any(str(amount) in hit['text'] for hit in passages) for amount in amounts)
    assert [hit['retrieval_rank'] for hit in passages]==list(range(1,8))
    assert len(service.vectors.queries)==1 and service.vectors.queries[0][1]==32
    assert len(service.encoder.queries)==1


def test_same_text_at_different_positions_is_retained(service,tmp_path):
    path=tmp_path/'repeated.pdf'; path.write_text('original',encoding='utf-8')
    service.index_text(path,[{'locator':f'строка {i}','text':'score=0.9 сумма: 125 руб.'}
                             for i in range(7)],source_id='same')
    hits=service.retrieve_passages('Сумма',['same'])
    assert len(hits)==7 and len({hit['id'] for hit in hits})==7
    assert len({hit['text'] for hit in hits})==1
    assert {hit['position'] for hit in hits}==set(range(7))


def test_context_scope_resolves_alias_and_cannot_expand_to_other_or_private_sources(service,tmp_path):
    path=tmp_path/'letter.pdf'; path.write_text('original',encoding='utf-8')
    service.index_text(path,'score=0.5 selected',source_id='canonical')
    assert service.index_text(path,'score=0.5 selected',source_id='alias')['duplicate']
    index(service,tmp_path,'other',text='score=0.99 unselected')
    index(service,tmp_path,'private',text='score=0.98 private',user_id='alice',visibility='private')
    hits=service.retrieve_passages('Вопрос',['alias','private'],k=1,user_role='guest')
    assert [hit['source_id'] for hit in hits]==['canonical']
    assert service.retrieve_passages('Вопрос',['private'],user_role='owner',user_id='bob')==[]
    assert service.retrieve_passages('Вопрос',[])==[]
    selected=service.retrieve_passages('Вопрос',['private'],user_role='member',user_id='alice')
    assert selected[0]['source_id']=='private'


def test_context_filters_the_exact_ready_revision_before_ann_limit(service,tmp_path):
    index(service,tmp_path,'selected',text='score=0.5 current revision')
    point=next(iter(service.vectors.points.values()))
    for i in range(150):
        stale=copy.deepcopy(point)
        stale['id']='stale-'+str(i)
        stale['vector'][0]=1.0
        stale['payload']['revision']='previous-or-unpublished-revision'
        service.vectors.points[stale['id']]=stale
    with service.db() as db:
        db.execute('INSERT INTO publication_inflight VALUES(?,?)',('selected','previous-or-unpublished-revision'))
    hits=service.retrieve_passages('Вопрос',['selected'],k=1)
    assert len(hits)==1 and hits[0]['id']==point['id']
    assert service.vectors.queries[0][1]==1


def test_context_excludes_generated_evidence_by_default(service,tmp_path):
    index(service,tmp_path,'draft',text='score=0.9 saved draft',evidence_kind='generated_draft')
    assert service.retrieve_passages('Вопрос',['draft'])==[]
    assert service.retrieve_passages('Вопрос',['draft'],include_generated=True)[0]['source_id']=='draft'


def ordered_scroll(store,calls):
    def scroll(source_id,limit=24,offset=None):
        calls.append((source_id,limit,offset))
        points=sorted([point for point in store.points.values()
                       if point['payload']['source_id']==source_id
                       and point['payload']['position']>=offset],key=lambda p:p['payload']['position'])
        return {'points':points[:limit],'next_page_offset':None}
    return scroll


def test_deep_window_seeks_directly_and_resolves_alias_without_scanning_from_zero(service,tmp_path,monkeypatch):
    path=tmp_path/'letter.pdf'; path.write_text('original',encoding='utf-8')
    rows=[{'text':f'score=0.9 indexed row {i}'} for i in range(7)]
    service.index_text(path,rows,source_id='canonical')
    assert service.index_text(path,rows,source_id='alias')['duplicate']
    for point in service.vectors.points.values():
        point['payload']['position']+=99998
    calls=[]
    monkeypatch.setattr(service.vectors,'scroll',ordered_scroll(service.vectors,calls))
    monkeypatch.setattr(service,'source_passages',lambda *a,**k: (_ for _ in ()).throw(AssertionError('No prefix scan')))
    hits=service.read_indexed_window('alias',start=100000,limit=3)
    assert [hit['position'] for hit in hits]==[100000,100001,100002]
    assert calls==[('canonical',3,100000)]


def test_window_filters_unpublished_stale_and_outside_window_points(service,tmp_path,monkeypatch):
    index(service,tmp_path,'selected',text='score=0.8 selected')
    good=next(iter(service.vectors.points.values()))
    good['payload']['position']=1000
    bad=[]
    for change in ({'published':False},{'revision':'old'},{'position':1003}):
        point=copy.deepcopy(good)
        point['id']='bad-'+str(len(bad))
        point['payload'].update(change)
        bad.append(point)
    calls=[]
    def scroll(source_id,limit,offset):
        calls.append((source_id,limit,offset))
        return {'points':[bad[0],good,bad[1],bad[2]]}
    monkeypatch.setattr(service.vectors,'scroll',scroll)
    hits=service.read_indexed_window('selected',start=1000,limit=3)
    assert [hit['id'] for hit in hits]==[good['id']]
    assert calls==[('selected',3,1000)]


def test_window_enforces_private_acl_before_scroll_and_inflight_before_read(service,tmp_path,monkeypatch):
    index(service,tmp_path,'private',text='score=0.9 private',visibility='private',user_id='alice')
    calls=[]
    monkeypatch.setattr(service.vectors,'scroll',ordered_scroll(service.vectors,calls))
    with pytest.raises(PermissionError):
        service.read_indexed_window('private',user_role='owner',user_id='bob')
    assert calls==[]
    revision=service._row('private')['revision']
    with service.db() as db:
        db.execute('INSERT INTO publication_inflight VALUES(?,?)',('private',revision))
    assert service.read_indexed_window('private',user_role='member',user_id='alice')==[]
    assert calls==[]


@pytest.mark.parametrize('arguments',[
    {'query':'','source_ids':['x']},{'query':'q','source_ids':None},
    {'query':'q','source_ids':'x'},{'query':'q','source_ids':['x']*51},
    {'query':'q','source_ids':['']},{'query':'q','source_ids':['x'],'k':0},
    {'query':'q','source_ids':['x'],'k':129},{'query':'q','source_ids':['x'],'k':True},
])
def test_invalid_context_requests_fail_before_inference(service,arguments):
    with pytest.raises(ValueError):
        service.retrieve_passages(**arguments)
    assert service.encoder.queries==[] and service.vectors.queries==[]


@pytest.mark.parametrize('arguments',[
    {'source_id':''},{'source_id':'x','start':-1},{'source_id':'x','start':True},
    {'source_id':'x','limit':0},{'source_id':'x','limit':201},{'source_id':'x','limit':True},
])
def test_invalid_window_bounds_are_rejected(service,arguments):
    with pytest.raises(ValueError):
        service.read_indexed_window(**arguments)
