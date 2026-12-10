"""Read saved formula results for cells in an already selected XLSX context.

This is bounded read-by-address of the authorized original, not another search
or a spreadsheet calculation engine. Workbooks are never opened in Office.
"""
from decimal import Decimal, InvalidOperation
from pathlib import Path
import posixpath
import re
import time
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile

NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
RID = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
SHEET = re.compile(r'^лист\s+(.+?),\s*строк', re.I)
FORMULA = re.compile(r'\b([A-Z]{1,3}[1-9]\d{0,6})==(.*?)(?=\s*[|;]|$)')
MAX_FILE = 32*1024*1024
MAX_XML = 64*1024*1024


def _read(book, name, limit):
    info = book.getinfo(name)
    if info.file_size > limit:
        raise ValueError('XML limit')
    return book.read(info)


def _sheet_targets(book):
    relationships = ET.fromstring(_read(book, 'xl/_rels/workbook.xml.rels', 512*1024))
    targets = {}
    for relation in relationships:
        if relation.get('TargetMode', '').lower() == 'external':
            continue
        target = relation.get('Target', '')
        target = posixpath.normpath(target.lstrip('/') if target.startswith('/') else 'xl/'+target)
        if target.startswith('xl/worksheets/') and target.endswith('.xml'):
            targets[relation.get('Id')] = target
    workbook = ET.fromstring(_read(book, 'xl/workbook.xml', 512*1024))
    return {sheet.get('name'):targets[sheet.get(RID)] for sheet in workbook.iter(NS+'sheet')
            if sheet.get(RID) in targets}


def _cached(book, target, wanted, deadline):
    if book.getinfo(target).file_size > MAX_XML:
        return {}
    values, count = {}, 0
    with book.open(target) as stream:
        for event, element in ET.iterparse(stream, events=('end',)):
            if element.tag != NS+'c':
                continue
            count += 1
            if count % 128 == 0 and time.monotonic() > deadline:
                break
            address = element.get('r')
            if address in wanted and element.find(NS+'f') is not None:
                formula, value = element.findtext(NS+'f'), element.findtext(NS+'v')
                kind = element.get('t', 'n')
                if value is not None and kind in ('n', 'str', 'b'):
                    if kind == 'n':
                        try:
                            valid = Decimal(value).is_finite()
                        except InvalidOperation:
                            valid = False
                        if not valid:
                            value = None
                    elif kind == 'b':
                        value = {'0':'FALSE','1':'TRUE'}.get(value)
                else:
                    value = None
                values[address] = (formula, value)
            element.clear()
            if wanted.issubset(values):
                break
    return values


def with_cached_formula_values(source, text):
    path = Path(source.get('path') or '')
    if not source.get('original_available') or path.suffix.casefold() != '.xlsx' or not FORMULA.search(text):
        return text
    wanted, sheet = {}, None
    for line in text.splitlines():
        match = SHEET.match(line.strip())
        if match:
            sheet = match[1].strip()
        if sheet:
            cells = wanted.setdefault(sheet, set())
            cells.update(match[1] for match in FORMULA.finditer(line))
    wanted = {name:cells for name,cells in wanted.items() if cells}
    if not wanted or len(wanted) > 8 or sum(map(len, wanted.values())) > 512:
        return text
    try:
        before = path.stat()
        if before.st_size > MAX_FILE:
            return text
        deadline = time.monotonic()+2
        saved = {}
        with ZipFile(path) as book:
            targets = _sheet_targets(book)
            if sum(book.getinfo(targets[name]).file_size for name in wanted if name in targets) > 128*1024*1024:
                return text
            for name, cells in wanted.items():
                if name in targets and time.monotonic() < deadline:
                    saved[name] = _cached(book, targets[name], cells, deadline)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            return text
    except (OSError, ValueError, KeyError, BadZipFile, ET.ParseError):
        return text
    output, sheet = [], None
    for line in text.splitlines():
        match = SHEET.match(line.strip())
        if match:
            sheet = match[1].strip()
        def annotate(match):
            entry = saved.get(sheet, {}).get(match[1])
            if entry is None:
                return match[0]
            formula, value = entry
            if value is None:
                return match[0]+' [сохранённого результата нет]'
            return match[1]+'='+value+(' [='+str(formula)+']' if formula else '')
        output.append(FORMULA.sub(annotate, line))
    result = '\n'.join(output)
    if result != text:
        result = 'Формулы дополнены сохранёнными результатами из исходной книги; пересчёт не выполнялся.\n'+result
    return result
