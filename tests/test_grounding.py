"""Pure quote validation: literal grounding without another generation call."""
import json

import pytest

from desktop_rag.grounding import grounded_answer
from desktop_rag.local_qwen import LocalQwenError


RECORDS=[{'id':'D1','text':'Первый склад принят 10 января. Поступили 37 шкафов.'},
         {'id':'D2','text':'Второй склад принят 12 января. Поступили 21 шкаф.'}]


def raw(answer='Поступили 37 шкафов. [D1]',evidence=None):
    if evidence is None:
        evidence=[{'source':'D1','quote':'Поступили 37 шкафов.'}]
    return json.dumps({'evidence':evidence,'answer':answer},ensure_ascii=False)


def test_known_source_literal_quote_returns_only_answer_and_proof_metadata():
    text,proof=grounded_answer(raw(),RECORDS)
    assert text=='Поступили 37 шкафов. [D1]'
    assert proof=={'verified_quotes':1,'sources':['D1']}
    assert 'evidence' not in text and '"answer"' not in text


def test_quote_normalizes_whitespace_dashes_case_and_yo_without_changing_numbers():
    records=[{'id':'D1','text':'Сохранённая стоимость — 10\u00a0000 рублей.\nСрок\t30 дней.'}]
    text,proof=grounded_answer(raw('Стоимость 10 000 рублей. [D1]',
        [{'source':'D1','quote':'сохраненная стоимость – 10 000 рублей.'}]),records)
    assert '[D1]' in text and proof['verified_quotes']==1
    with pytest.raises(LocalQwenError):
        grounded_answer(raw(evidence=[{'source':'D1','quote':'Стоимость 11 000 рублей.'}]),records)


@pytest.mark.parametrize('evidence',[
    [{'source':'D999','quote':'Поступили 37 шкафов.'}],
    [{'source':'D2','quote':'Поступили 37 шкафов.'}],
    [{'source':'D1','quote':'Все шкафы утрачены.'}],
    [{'source':'D1','quote':None}],
    [{'source':'D1','quote':'   '}],
    [{'source':'D1','quote':'\n\t '}],
])
def test_unknown_source_wrong_source_fiction_and_empty_quotes_fail_closed(evidence):
    with pytest.raises(LocalQwenError) as error:
        grounded_answer(raw(evidence=evidence),RECORDS)
    assert error.value.http_status==502 and error.value.code=='invalid_evidence'


@pytest.mark.parametrize('value',['','not json','[]','{}','true','{"answer":42,"evidence":[]}'])
def test_malformed_or_wrong_shape_json_is_not_shown_as_an_answer(value):
    with pytest.raises(LocalQwenError) as error:
        grounded_answer(value,RECORDS)
    assert error.value.http_status==502


def test_cyrillic_citation_marker_is_normalized_to_checked_source():
    text,proof=grounded_answer(raw('Поступили 37 шкафов. [Д1]'),RECORDS)
    assert text=='Поступили 37 шкафов. [D1]' and proof['sources']==['D1']


def test_cyrillic_evidence_source_and_citation_resolve_to_the_same_selected_id():
    text,proof=grounded_answer(raw('Поступили 37 шкафов. [Д1]',
        [{'source':'Д1','quote':'Поступили 37 шкафов.'}]),RECORDS)
    assert text=='Поступили 37 шкафов. [D1]'
    assert proof=={'verified_quotes':1,'sources':['D1']}


def test_missing_citations_are_appended_only_for_verified_sources():
    text,proof=grounded_answer(raw('Первый склад: 37; второй: 21.',[
        {'source':'D1','quote':'Поступили 37 шкафов.'},
        {'source':'D2','quote':'Поступили 21 шкаф.'},
    ]),RECORDS)
    assert '[D1]' in text and '[D2]' in text
    assert set(proof['sources'])=={'D1','D2'}
    with pytest.raises(LocalQwenError):
        grounded_answer(raw('Поступили 37 шкафов. [D999]'),RECORDS)


def test_empty_evidence_replaces_unsubstantiated_model_answer_with_safe_result():
    text,proof=grounded_answer(raw('UNSUPPORTED_CLAIM: все документы утрачены.',[]),RECORDS)
    assert 'UNSUPPORTED_CLAIM' not in text and 'нет подтверждения' in text
    assert proof=={'verified_quotes':0,'sources':[]}


def test_json_fence_is_tolerated_but_never_leaks_into_answer():
    text,proof=grounded_answer('```json\n'+raw()+'\n```',RECORDS)
    assert text=='Поступили 37 шкафов. [D1]' and '```' not in text
    assert proof['verified_quotes']==1


@pytest.mark.parametrize('quote',['37','x'*601])
def test_quote_length_limits_apply_even_when_text_contains_it(quote):
    records=[{'id':'D1','text':quote}]
    with pytest.raises(LocalQwenError) as error:
        grounded_answer(raw(evidence=[{'source':'D1','quote':quote}]),records)
    assert error.value.http_status==502


def test_missing_lettered_list_item_uses_all_three_literal_items_without_extra_inference():
    bodies=['Стоимость лицензий сохраняется.','Стоимость внедрения сохраняется.','Стоимость поддержки обнулена.']
    records=[{'id':'D1','text':'Изменения условий:\n'+'\n'.join(letter+'. '+body for letter,body in zip('abc',bodies))}]
    answer='Лицензии и внедрение стоят по-прежнему; ничего не изменилось. [D1]'
    text,proof=grounded_answer(raw(answer,[{'source':'D1','quote':bodies[0]}]),records)
    assert all(body in text for body in bodies)
    assert 'ничего не изменилось' not in text
    assert text.count('[D1]')==1 and proof.get('extractive_fallback') is True
    assert proof['verified_quotes']==1 and proof['sources']==['D1']


def test_complete_paraphrase_of_all_lettered_items_is_left_unchanged():
    bodies=['Стоимость лицензий сохраняется.','Стоимость внедрения сохраняется.','Стоимость поддержки обнулена.']
    records=[{'id':'D1','text':'Изменения условий:\n'+'\n'.join(letter+'. '+body for letter,body in zip('abc',bodies))}]
    answer='Лицензии и внедрение сохраняют стоимость, а поддержка обнулена. [D1]'
    text,proof=grounded_answer(raw(answer,[{'source':'D1','quote':bodies[0]}]),records)
    assert text==answer and not proof.get('extractive_fallback',False)
    assert proof['verified_quotes']==1




"""General context regressions: preserve distant anchors and worksheet headers.

No models, archive writes or live services are needed for these cases.
"""
from desktop_rag.grounding import IndexedReader, _context_units, joined_passages, retrieval_queries, build_context, prompt_messages


def passage(position, text, locator):
    return {'id': f'point-{position}', 'source_id': 'selected', 'position': position,
            'ordinal': position, 'offset': 0, 'end_offset': len(text),
            'text': text, 'locator': locator, 'retrieval_rank': position+1}


def padded(marker, length=500):
    return marker+' '+('обычный текст строки ' * length)[:max(0,length-len(marker)-1)]


class IndexedFixture:
    def __init__(self, passages):
        self.passages=passages
        self.calls=[]

    def read_indexed_window(self, source_id, start=0, limit=24, **scope):
        assert source_id=='selected'
        self.calls.append((start,limit))
        return [part for part in self.passages if start<=part['position']<start+limit]


def reader(passages):
    fixture=IndexedFixture(passages)
    return IndexedReader(fixture,'selected',{'point_count':len(passages)},
                         {'user_role':'owner','user_id':'test-user'})


def test_distant_anchors_of_one_oversized_table_both_survive_partial_context():
    parts=[passage(i,padded(f'ROW-{i}'),f'таблица 4, строка {i+1}') for i in range(80)]
    parts[0]['text']=padded('TABLE4_HEADER_СТОИМОСТЬ_В_РУБЛЯХ')
    parts[20]['text']=padded('REQUIRED_LEFT_AMOUNT_111000')
    parts[70]['text']=padded('REQUIRED_RIGHT_AMOUNT_222000')
    hits=[dict(parts[20],retrieval_rank=1),dict(parts[70],retrieval_rank=2)]
    text,parents=_context_units(reader(parts),hits,14000)
    assert 'TABLE4_HEADER_СТОИМОСТЬ_В_РУБЛЯХ' in text
    assert 'REQUIRED_LEFT_AMOUNT_111000' in text
    assert 'REQUIRED_RIGHT_AMOUNT_222000' in text, 'Same-parent deduplication dropped another relevant table region'
    assert len(text)<=14000
    assert parents and any(parent['complete'] is False for parent in parents)


def test_overlapping_unstructured_windows_do_not_mark_trimmed_text_as_already_sent():
    parts=[passage(i,padded(f'ROW-{i}'),f'документ, фрагмент {i+1}') for i in range(60)]
    parts[12]['text']=padded('REQUIRED_FIRST_ANCHOR')
    parts[5]['text']=padded('REQUIRED_SECOND_ANCHOR')
    hits=[dict(parts[12],retrieval_rank=1),dict(parts[5],retrieval_rank=2)]
    text,_=_context_units(reader(parts),hits,12000)
    assert 'REQUIRED_FIRST_ANCHOR' in text
    assert 'REQUIRED_SECOND_ANCHOR' in text, 'A point omitted by truncation was incorrectly treated as delivered'
    assert len(text)<=12000


def test_xlsx_expansion_keeps_worksheet_header_for_a_distant_row_block():
    parts=[]
    for i in range(80):
        sheet='Расходы' if i<60 else 'План'
        first=(i%60//12)*96+1
        last=first+95
        parts.append(passage(i,padded(f'A{first}=Строка-{i}; B{first}=100; C{first}=RUB'),
                             f'лист {sheet}, строки {first}–{last}'))
    parts[0]['text']=padded('XLSX_CORRECT_HEADER A1=Этап; B1=Стоимость; C1=Валюта')
    parts[27]['text']=padded('XLSX_REQUIRED_ROW A220=Этап7; B220=777000; C220=RUB')
    parts[60]['text']=padded('XLSX_WRONG_SHEET_HEADER A1=План; B1=Часы')
    text,_=_context_units(reader(parts),[dict(parts[27],retrieval_rank=1)],12000)
    assert 'XLSX_REQUIRED_ROW' in text
    assert 'XLSX_CORRECT_HEADER' in text, 'The matching worksheet header was outside the fixed local window'
    assert 'XLSX_WRONG_SHEET_HEADER' not in text
    assert len(text)<=12000


def test_overlap_join_does_not_insert_a_newline_inside_a_number_or_word():
    original='Цена этапа: 1234567 рублей. Требуется предоставить оборудование.'
    parts=[dict(passage(0,original[:16],'абзац 1'),ordinal=1,offset=0,end_offset=16),
           dict(passage(1,original[12:],'абзац 1'),ordinal=1,offset=12,end_offset=len(original))]
    assert joined_passages(parts)==original, 'Known source offsets permit exact reconstruction of the split original'


def test_one_large_parent_does_not_consume_the_budget_reserved_for_other_retrieved_parents():
    parts=[passage(i,padded(f'ROW-{i}'),f'таблица {1 if i<50 else 2}, строка {i%50+1}')
           for i in range(100)]
    parts[0]['text']=padded('FIRST_TABLE_HEADER_НАЗНАЧЕНИЕ')
    parts[20]['text']=padded('FIRST_TABLE_RELEVANT_ROW')
    parts[50]['text']=padded('SECOND_TABLE_HEADER_СТОИМОСТЬ_В_РУБЛЯХ')
    parts[70]['text']=padded('SECOND_TABLE_RELEVANT_ROW')
    hits=[dict(parts[20],retrieval_rank=1),dict(parts[70],retrieval_rank=2)]
    text,_=_context_units(reader(parts),hits,12000)
    assert 'FIRST_TABLE_RELEVANT_ROW' in text
    assert 'SECOND_TABLE_RELEVANT_ROW' in text
    assert 'FIRST_TABLE_HEADER_НАЗНАЧЕНИЕ' in text
    assert 'SECOND_TABLE_HEADER_СТОИМОСТЬ_В_РУБЛЯХ' in text, 'Neighbor fill of the first parent starved the next parent header'
    assert len(text)<=12000


def test_compound_question_keeps_each_independent_clause_for_dense_retrieval():
    question='По техническому заданию назови сроки реагирования для обычного приоритета, а по отчету назови статус и срок завершения всех этапов.'
    queries=retrieval_queries(question)
    assert len(queries)==2
    assert 'сроки реагирования' in queries[0] and 'срок завершения' in queries[1]


def test_short_followup_keeps_history_and_numeric_commas_do_not_split_queries():
    history=[{'role':'user','content':'Какие сроки реагирования и решения установлены для обычного приоритета?'}]
    assert len(retrieval_queries('А для низкого?',history))==1
    assert 'обычного приоритета' in retrieval_queries('А для низкого?',history)[0]
    question='По выбранному договору назови полную стоимость работ 3,14 рубля и точную дату их завершения в установленном порядке.'
    assert retrieval_queries(question)==[question]


class ContextFixture(IndexedFixture):
    def __init__(self, passages, *, change_after_read=False):
        super().__init__(passages)
        self.source = {'source_id': 'selected', 'sha256': 'synthetic-hash',
                       'revision': 'revision-1', 'title': 'synthetic.txt',
                       'point_count': len(passages), 'kind': 'file',
                       'original_available': False, 'model': 'test-encoder'}
        self.change_after_read = change_after_read
        self.retrieval_calls = []

    def get_source(self, source_id, verify_hash=True, **scope):
        assert source_id == 'selected' and verify_hash is True
        source = dict(self.source)
        if self.change_after_read and self.calls:
            source['revision'] = 'revision-2'
        return source

    def retrieve_passages(self, query, source_ids, k, **scope):
        assert source_ids == ['selected'] and scope['user_role'] == 'owner'
        self.retrieval_calls.append(query)
        return [dict(self.passages[20], retrieval_rank=1),
                dict(self.passages[70], retrieval_rank=2)]


def test_context_reads_small_documents_fully_and_keeps_paths_out_of_prompt():
    parts = [passage(0, 'Поставка 37 шкафов завершена.', 'абзац 1')]
    fixture = ContextFixture(parts)
    records, sources, info = build_context(fixture, parts, 'Сколько шкафов?', budget=1000)
    assert records[0]['text'] == parts[0]['text']
    assert records[0]['partial'] is False and info['mode'] == 'full_documents'
    assert info['chars'] <= 1000 and not fixture.retrieval_calls
    assert sources[0]['source_id'] == 'selected'
    messages = prompt_messages('Сколько шкафов?', records)
    assert messages[-1]['role'] == 'user' and 'только JSON' in messages[-1]['content']
    assert 'synthetic-hash' not in messages[0]['content']


def test_context_rejects_source_changed_since_search_or_during_reading():
    parts = [passage(0, 'Поставка 37 шкафов завершена.', 'абзац 1')]
    with pytest.raises(ValueError, match='changed after search'):
        build_context(ContextFixture(parts), [dict(parts[0], sha256='old-hash')], 'Сколько шкафов?')
    with pytest.raises(ValueError, match='changed while reading'):
        build_context(ContextFixture(parts, change_after_read=True), parts, 'Сколько шкафов?')


def test_context_budget_keeps_distant_table_anchors_and_marks_partial():
    parts = [passage(i, padded(f'ROW-{i}'), f'таблица 1, строка {i+1}') for i in range(90)]
    parts[0]['text'] = padded('COLUMN_HEADER_СУММА')
    parts[20]['text'] = padded('REQUIRED_LEFT_AMOUNT_111000')
    parts[70]['text'] = padded('REQUIRED_RIGHT_AMOUNT_222000')
    fixture = ContextFixture(parts)
    records, _, info = build_context(fixture, [parts[20], parts[70]], 'Какова сумма этапов?', budget=12000)
    text = records[0]['text']
    assert 'COLUMN_HEADER_СУММА' in text
    assert 'REQUIRED_LEFT_AMOUNT_111000' in text and 'REQUIRED_RIGHT_AMOUNT_222000' in text
    assert info['chars'] <= 12000 and info['truncated'] is True
    assert records[0]['partial'] is True and info['expanded_tables'] == 1
