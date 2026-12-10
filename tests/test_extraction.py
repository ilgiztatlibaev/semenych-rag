from openpyxl import Workbook
from desktop_rag.sources import extract_file, extractor_version, _tabular_blocks

def test_xlsx_empty_first_cell_preserves_values_zero_false_and_exact_coordinates(tmp_path):
    path = tmp_path/'sparse.xlsx'
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = 'Проверка'
    sheet['B2'] = 'Строка без колонки A'
    sheet['C4'] = 0
    sheet['D4'] = False
    sheet['E6'] = '  '
    workbook.save(path)
    workbook.close()
    pieces = list(extract_file(path))
    assert len(pieces) == 1
    assert pieces[0]['locator'] == 'лист Проверка, строки 2–4'
    assert pieces[0]['text'] == 'B2=Строка без колонки A\nC4=0 | D4=False'


def test_xlsx_blocks_never_cross_sheets_and_preserve_every_row(tmp_path):
    path = tmp_path/'rows.xlsx'
    workbook = Workbook()
    first = workbook.active
    first.title = 'Первый'
    for number in range(1, 601):
        first.append([number, f'ROW-ID-{number:06d}', 'Проверить документ'])
    workbook.create_sheet('Второй')['C3'] = 'Другой лист'
    workbook.save(path)
    workbook.close()
    pieces = list(extract_file(path))
    assert 2 < len(pieces) < 20
    assert pieces[-1] == {'locator': 'лист Второй, строки 3–3', 'text': 'C3=Другой лист'}
    text = '\n'.join(piece['text'] for piece in pieces)
    for number in range(1, 601):
        assert text.count(f'ROW-ID-{number:06d}') == 1
        assert f'B{number}=ROW-ID-{number:06d}' in text


def test_tabular_block_limits_do_not_truncate_a_long_row():
    long = 'B2=' + 'Я' * 30_000
    pieces = list(_tabular_blocks('Лист', [(1, 'A1=Заголовок'), (2, long), (4, 'C4=Конец')]))
    assert [piece['text'] for piece in pieces] == ['A1=Заголовок', long, 'C4=Конец']
    assert pieces[1]['locator'] == 'лист Лист, строки 2–2'
    assert extractor_version('.XLSX') == 'file-extractor-v2-tabular-blocks'
    assert extractor_version('.xls') == 'file-extractor-v2-tabular-blocks'
    assert extractor_version('.docx') == 'file-extractor-v1'
