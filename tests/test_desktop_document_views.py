"""Equivalent binary documents can expose richer authorized extraction layouts."""
import pytest

from test_desktop_document_search import service


def add_view(service,tmp_path,identifier,count=1,binary='same original binary',**kwargs):
    path=tmp_path/(identifier+'.docx')
    path.write_text(binary,encoding='utf-8')
    service.index_text(path,[{'locator':f'block {i}','text':f'score=0.8 {identifier} text {i}'}
                             for i in range(count)],source_id=identifier,**kwargs)
    return path


def test_views_prefer_structured_office_then_point_count_and_reject_wrong_binary_model_or_evidence(service,tmp_path):
    add_view(service,tmp_path,'prepared',count=10)
    add_view(service,tmp_path,'raw-office',count=5)
    add_view(service,tmp_path,'other-binary',count=20,binary='different binary')
    add_view(service,tmp_path,'other-model',count=30)
    add_view(service,tmp_path,'generated',count=40,evidence_kind='generated_draft')
    with service.db() as db:
        db.execute("UPDATE sources SET extraction_key='prepared-text-v1:old' WHERE source_id='prepared'")
        db.execute("UPDATE sources SET extraction_key='file-extractor-v1:sha:.docx' WHERE source_id='raw-office'")
        db.execute("UPDATE sources SET model='different-e5' WHERE source_id='other-model'")
    views=service.document_views('prepared',user_role='guest')
    assert [view['source_id'] for view in views]==['raw-office','prepared']
    assert [view['point_count'] for view in views]==[5,10]
    assert len({view['sha256'] for view in views})==1
    assert all(view['original_available'] for view in views)


def test_views_check_each_copy_acl_and_current_file_and_validate_initial_source(service,tmp_path):
    add_view(service,tmp_path,'shared',count=2)
    add_view(service,tmp_path,'alice-only',count=9,visibility='private',user_id='alice')
    stale=add_view(service,tmp_path,'changed',count=10)
    stale.write_text('edited file bytes',encoding='utf-8')
    assert [view['source_id'] for view in service.document_views('shared',user_role='guest')]==['shared']
    assert [view['source_id'] for view in service.document_views('shared',user_role='owner',user_id='bob')]==['shared']
    assert [view['source_id'] for view in service.document_views('shared',user_role='member',user_id='alice')]==['alice-only','shared']
    with pytest.raises(PermissionError):
        service.document_views('alice-only',user_role='owner',user_id='bob')


def test_mail_or_sources_without_individual_original_never_expand_views(service,tmp_path):
    add_view(service,tmp_path,'normal',count=8)
    add_view(service,tmp_path,'mail',count=2,kind='email')
    add_view(service,tmp_path,'no-original',count=1)
    with service.db() as db:
        db.execute("UPDATE sources SET original_available=0 WHERE source_id='no-original'")
    assert [view['source_id'] for view in service.document_views('mail')]==['mail']
    without=service.document_views('no-original')
    assert [view['source_id'] for view in without]==['no-original']
    assert without[0]['path'] is None
