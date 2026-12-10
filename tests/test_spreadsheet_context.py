"""Saved XLSX formula values are read by selected sheet/address, never calculated."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

import pytest

from desktop_rag import spreadsheet_context as sc


MAIN='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
OFFICE='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PACKAGE='http://schemas.openxmlformats.org/package/2006/relationships'
MISSING=object()


def workbook(tmp_path, sheets=None, *, external=None):
    sheets=sheets or [('Расчёт',{
        'E3':{'value':'7'},'F3':{'value':'3'},
        'G3':{'formula':'E3*F3','value':'21'},
        'H3':{'formula':'G3*125','value':'2625'},
    })]
    book=ET.Element('{'+MAIN+'}workbook')
    sheet_list=ET.SubElement(book,'{'+MAIN+'}sheets')
    rels=ET.Element('{'+PACKAGE+'}Relationships')
    parts={}
    for number,(name,cells) in enumerate(sheets,1):
        rid='rId'+str(number)
        ET.SubElement(sheet_list,'{'+MAIN+'}sheet',{'name':name,'sheetId':str(number),'{'+OFFICE+'}id':rid})
        relationship={'Id':rid,'Target':f'worksheets/sheet{number}.xml','Type':OFFICE+'/worksheet'}
        if name==external:
            relationship['TargetMode']='External'
        ET.SubElement(rels,'{'+PACKAGE+'}Relationship',relationship)
        document=ET.Element('{'+MAIN+'}worksheet')
        data=ET.SubElement(document,'{'+MAIN+'}sheetData')
        row=ET.SubElement(data,'{'+MAIN+'}row',{'r':'3'})
        for address,values in cells.items():
            attrs={'r':address}
            if values.get('kind'):
                attrs['t']=values['kind']
            cell=ET.SubElement(row,'{'+MAIN+'}c',attrs)
            if 'formula' in values:
                ET.SubElement(cell,'{'+MAIN+'}f').text=values['formula']
            value=values.get('value',MISSING)
            if value is not MISSING:
                ET.SubElement(cell,'{'+MAIN+'}v').text=value
        parts[f'xl/worksheets/sheet{number}.xml']=ET.tostring(document,encoding='utf-8')
    path=tmp_path/'selected.xlsx'
    with ZipFile(path,'w',compression=ZIP_DEFLATED) as archive:
        archive.writestr('xl/workbook.xml',ET.tostring(book,encoding='utf-8'))
        archive.writestr('xl/_rels/workbook.xml.rels',ET.tostring(rels,encoding='utf-8'))
        for name,value in parts.items():
            archive.writestr(name,value)
    return path


def source(path):
    return {'path':str(path),'original_available':True}


def test_saved_formula_results_replace_formula_cells_without_recalculating_original(tmp_path):
    path=workbook(tmp_path)
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    mtime=path.stat().st_mtime_ns
    text='лист Расчёт, строка 3\nE3=7 | F3=3 | G3==E3*F3 | H3==G3*125'
    result=sc.with_cached_formula_values(source(path),text)
    assert 'E3=7 | F3=3' in result
    assert 'G3=21 ' in result and 'E3*F3' in result
    assert 'H3=2625 ' in result and 'G3*125' in result
    assert 'сохранён' in result and 'пересчёт не выполнялся' in result
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    assert path.stat().st_mtime_ns==mtime


def test_same_cell_address_is_resolved_only_in_its_exact_sheet(tmp_path):
    path=workbook(tmp_path,[
        ('Расчёт',{'G3':{'formula':'E3*F3','value':'21'}}),
        ('Расчёт другой',{'G3':{'formula':'E3*F3','value':'999'}}),
    ])
    text='лист Расчёт, строка 3 | G3==E3*F3\nлист Расчёт другой, строка 3 | G3==E3*F3\nлист Нет такого, строка 3 | G3==E3*F3'
    lines=[line for line in sc.with_cached_formula_values(source(path),text).splitlines() if line.startswith('лист')]
    assert 'G3=21 ' in lines[0] and '999' not in lines[0]
    assert 'G3=999 ' in lines[1] and 'G3=21 ' not in lines[1]
    assert lines[2]=='лист Нет такого, строка 3 | G3==E3*F3'


def test_missing_empty_invalid_and_error_cache_are_not_converted_to_zero(tmp_path):
    cells={
        'G3':{'formula':'E3*F3'},
        'H3':{'formula':'E3*F3','value':''},
        'I3':{'formula':'E3*F3','value':'0'},
        'J3':{'formula':'E3*F3','value':'NaN'},
        'K3':{'formula':'E3*F3','value':'Infinity'},
        'L3':{'formula':'E3*F3','value':'#DIV/0!','kind':'e'},
    }
    path=workbook(tmp_path,[('Расчёт',cells)])
    text='лист Расчёт, строка 3\n'+' | '.join(address+'==E3*F3' for address in cells)
    result=sc.with_cached_formula_values(source(path),text)
    assert 'I3=0 ' in result
    for address in ('G3','H3','J3','K3','L3'):
        assert address+'==E3*F3 [сохранённого результата нет]' in result
        assert address+'=0 ' not in result


def test_external_relationship_is_not_followed_even_when_matching_local_part_exists(tmp_path,monkeypatch):
    path=workbook(tmp_path,[('Расчёт',{'G3':{'formula':'E3*F3','value':'21'}}),
                            ('Внешний',{'G3':{'formula':'E3*F3','value':'666'}})],external='Внешний')
    opened=[]
    class TrackedZip(ZipFile):
        def open(self,name,*args,**kwargs):
            opened.append(name.filename if hasattr(name,'filename') else name)
            return super().open(name,*args,**kwargs)
    monkeypatch.setattr(sc,'ZipFile',TrackedZip)
    text='лист Внешний, строка 3 | G3==E3*F3'
    assert sc.with_cached_formula_values(source(path),text)==text
    assert 'xl/worksheets/sheet2.xml' not in opened


def test_nonformula_cell_does_not_supply_a_fake_formula_result(tmp_path):
    path=workbook(tmp_path,[('Расчёт',{'G3':{'value':'21'}})])
    text='лист Расчёт, строка 3 | G3==E3*F3'
    assert sc.with_cached_formula_values(source(path),text)==text


@pytest.mark.parametrize('text',[
    'лист Расчёт, строка 3 | E3=7 | F3=3',
    'G3==E3*F3',
    '\n'.join(f'лист Sheet{i}, строка 3 | G3==E3*F3' for i in range(9)),
    'лист Расчёт, строка 3\n'+' | '.join(f'A{i}==1+1' for i in range(1,514)),
])
def test_no_formulas_or_address_limits_do_not_read_any_file(monkeypatch,text):
    def forbidden(*args,**kwargs):
        raise AssertionError('The selected context does not require file access')
    with monkeypatch.context() as patch:
        patch.setattr(Path,'stat',forbidden)
        patch.setattr(sc,'ZipFile',forbidden)
        assert sc.with_cached_formula_values(source(Path('absent.xlsx')),text)==text


def test_original_unavailable_and_nonxlsx_inputs_do_not_read_files(monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('Only selected XLSX originals may be read')
    text='лист Расчёт, строка 3 | G3==E3*F3'
    with monkeypatch.context() as patch:
        patch.setattr(Path,'stat',forbidden)
        patch.setattr(sc,'ZipFile',forbidden)
        assert sc.with_cached_formula_values({'path':'absent.xlsx','original_available':False},text)==text
        assert sc.with_cached_formula_values(source(Path('absent.docx')),text)==text


def test_file_size_limit_is_checked_before_zip_is_opened(tmp_path,monkeypatch):
    path=workbook(tmp_path)
    text='лист Расчёт, строка 3 | G3==E3*F3'
    monkeypatch.setattr(sc,'MAX_FILE',path.stat().st_size-1)
    monkeypatch.setattr(sc,'ZipFile',lambda *_:pytest.fail('Oversized file must not be opened'))
    assert sc.with_cached_formula_values(source(path),text)==text


def test_xml_size_limit_is_checked_before_worksheet_is_read(tmp_path,monkeypatch):
    path=workbook(tmp_path)
    text='лист Расчёт, строка 3 | G3==E3*F3'
    opened=[]
    class TrackedZip(ZipFile):
        def open(self,name,*args,**kwargs):
            opened.append(name.filename if hasattr(name,'filename') else name)
            return super().open(name,*args,**kwargs)
    monkeypatch.setattr(sc,'ZipFile',TrackedZip)
    monkeypatch.setattr(sc,'MAX_XML',1)
    assert sc.with_cached_formula_values(source(path),text)==text
    assert 'xl/worksheets/sheet1.xml' not in opened


def test_expired_time_budget_skips_worksheet_parsing(tmp_path,monkeypatch):
    path=workbook(tmp_path)
    text='лист Расчёт, строка 3 | G3==E3*F3'
    clock=iter((0.0,3.0))
    with monkeypatch.context() as patch:
        patch.setattr(sc.time,'monotonic',lambda:next(clock))
        patch.setattr(sc,'_cached',lambda *_:pytest.fail('Time budget already expired'))
        assert sc.with_cached_formula_values(source(path),text)==text


def test_invalid_zip_fails_closed_without_changing_text(tmp_path):
    path=tmp_path/'broken.xlsx'
    path.write_bytes(b'not a workbook')
    text='лист Расчёт, строка 3 | G3==E3*F3'
    assert sc.with_cached_formula_values(source(path),text)==text
