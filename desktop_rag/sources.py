"""Read-only adapters for optional prepared texts and ordinary documents."""
import hashlib
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

PRIMARY_PST = 'primary.pst'
SUPPORTED = {'.txt', '.md', '.csv', '.log', '.docx', '.xlsx', '.xls', '.pdf', '.pptx', '.msg'}
SKIP_DIRS = {'.agents', 'outputs', '.git', '__pycache__', 'node_modules', '.venv', 'desktop_runtime',
             'models', 'weights', 'logs', 'secrets', '.secrets'}
FILE_EXTRACTOR_VERSION = 'file-extractor-v2-tabular-blocks'
TABULAR_BLOCK_CHARS = 12_000
TABULAR_BLOCK_ROWS = 96


def extractor_version(suffix):
    """Only changed table extraction invalidates existing raw-file revisions."""
    return FILE_EXTRACTOR_VERSION if str(suffix).casefold() in {'.xls', '.xlsx'} else 'file-extractor-v1'


def _tabular_blocks(sheet_name, rows, max_chars=TABULAR_BLOCK_CHARS, max_rows=TABULAR_BLOCK_ROWS):
    """Keep neighboring rows together without dropping a cell or crossing sheets.

    Each line retains the original cell coordinates. The token chunker can split
    a large block further; its character offsets and the coordinates still give
    an exact locator. A single unusually long row is never truncated.
    """
    lines, first, last, size = [], None, None, 0
    for number, text in rows:
        if not text.strip():
            continue
        if lines and (len(lines) >= max_rows or size + len(text) + 1 > max_chars):
            yield {'locator': f'лист {sheet_name}, строки {first}–{last}', 'text': '\n'.join(lines)}
            lines, first, size = [], None, 0
        if first is None:
            first = number
        last = number
        lines.append(text)
        size += len(text) + 1
    if lines:
        yield {'locator': f'лист {sheet_name}, строки {first}–{last}', 'text': '\n'.join(lines)}


def _cell_has_value(value):
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def sha_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_path(path, root):
    value = Path(path).resolve()
    base = Path(root).resolve()
    if not value.is_relative_to(base) or value == base or not value.is_file():
        raise ValueError('Source is outside the working corpus or unavailable')
    return value


def sensitive_path(path):
    name = str(path).replace('\\', '/').casefold()
    return any(part in {'private', 'secrets', '.secrets'} for part in name.split('/'))


def generated_path(path):
    parts = str(path).replace('\\', '/').casefold().split('/')
    return any(part in ('outputs', 'desktop_runtime', '.git', '__pycache__', 'node_modules', '.venv',
                        'models', 'weights', 'logs', 'secrets', '.secrets') for part in parts)


class WorkIndex:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        # Never instantiate the original indexer; it changes journal mode/schema.
        connection = sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def documents(self, after=0, limit=None, path_contains=None):
        prefix = 'pst:' + PRIMARY_PST + ':'
        seen = 0
        with self.connect() as connection:
            while True:
                sql = """SELECT d.* FROM documents d WHERE d.id>?
                         AND d.status IN ('indexed','cataloged')
                         AND (d.source_key NOT LIKE 'pst:%' OR substr(d.source_key,1,?)=?)
                         AND lower(replace(d.relative_path,'\\','/')) NOT LIKE 'outputs/%'"""
                sql += " AND lower(replace(d.relative_path,'\\','/')) NOT LIKE '%/outputs/%'"
                arguments = [after, len(prefix), prefix]
                if path_contains:
                    sql += ' AND d.relative_path LIKE ?'
                    arguments.append('%' + path_contains + '%')
                rows = connection.execute(sql + ' ORDER BY d.id LIMIT 64', arguments).fetchall()
                if not rows:
                    return
                for row in rows:
                    after = row['id']
                    if generated_path(row['relative_path']):
                        continue
                    if 'physical_path' in row.keys() and generated_path(row['physical_path']):
                        continue
                    yield dict(row)
                    seen += 1
                    if limit is not None and seen >= limit:
                        return

    def pieces(self, document_id):
        with self.connect() as connection:
            for row in connection.execute('SELECT ordinal,locator,content FROM chunks WHERE document_id=? ORDER BY ordinal,id', (document_id,)):
                if row['content'] and row['content'].strip():
                    yield {'ordinal': row['ordinal'], 'locator': row['locator'] or '', 'text': row['content']}

    def known_paths(self):
        with self.connect() as connection:
            return {str(Path(row[0]).resolve()).casefold(): (row[1], row[2])
                    for row in connection.execute("SELECT physical_path,size,mtime_ns FROM documents WHERE source_key NOT LIKE 'pst:%' AND status IN ('indexed','cataloged')")
                    if row[0]}


def extract_file(path, title=None):
    path = Path(path)
    extension = Path(title or path.name).suffix.casefold()
    if path.stat().st_size > 256 * 1024 * 1024:
        raise ValueError('File exceeds the bounded extraction limit')
    if extension in ('.txt', '.md', '.csv', '.log'):
        raw = path.read_bytes()
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeDecodeError:
            text = raw.decode('cp1251', errors='replace')
        for offset in range(0, len(text), 30000):
            yield {'locator': 'текст, символы ' + str(offset + 1) + '–' + str(min(offset + 30000, len(text))),
                   'text': text[offset:offset + 30000]}
    elif extension == '.pdf':
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ''
            if text.strip():
                yield {'locator': 'страница ' + str(number), 'text': text}
    elif extension == '.docx':
        from docx import Document
        document = Document(str(path))
        for number, paragraph in enumerate(document.paragraphs, 1):
            if paragraph.text.strip():
                yield {'locator': 'абзац ' + str(number), 'text': paragraph.text}
        for number, table in enumerate(document.tables, 1):
            for row_number, row in enumerate(table.rows, 1):
                yield {'locator': f'таблица {number}, строка {row_number}',
                       'text': ' | '.join(cell.text for cell in row.cells)}
    elif extension == '.xlsx':
        from openpyxl import load_workbook
        from openpyxl.utils.cell import get_column_letter
        workbook = load_workbook(str(path), read_only=True, data_only=True)
        try:
            for sheet in workbook:
                def rows():
                    # EmptyCell has neither row nor coordinate. Iteration positions
                    # remain correct even when column A and entire rows are empty.
                    for number, row in enumerate(sheet.iter_rows(values_only=True), 1):
                        cells = [f'{get_column_letter(column)}{number}={value}'
                                 for column, value in enumerate(row, 1) if _cell_has_value(value)]
                        if cells:
                            yield number, ' | '.join(cells)
                yield from _tabular_blocks(sheet.title, rows())
        finally:
            workbook.close()
    elif extension == '.xls':
        import xlrd
        from openpyxl.utils.cell import get_column_letter
        workbook = xlrd.open_workbook(str(path), on_demand=True)
        try:
            for sheet in workbook.sheets():
                def rows():
                    for number in range(sheet.nrows):
                        cells = [f'{get_column_letter(column)}{number + 1}={value}'
                                 for column, value in enumerate(sheet.row_values(number), 1)
                                 if _cell_has_value(value)]
                        if cells:
                            yield number + 1, ' | '.join(cells)
                yield from _tabular_blocks(sheet.name, rows())
        finally:
            workbook.release_resources()
    elif extension == '.pptx':
        from pptx import Presentation
        for number, slide in enumerate(Presentation(str(path)).slides, 1):
            text = '\n'.join(shape.text for shape in slide.shapes if getattr(shape, 'has_text_frame', False))
            if text.strip():
                yield {'locator': 'слайд ' + str(number), 'text': text}
    elif extension == '.msg':
        import extract_msg
        message = extract_msg.Message(str(path))
        try:
            text = f'Тема: {message.subject}\nОт: {message.sender}\nДата: {message.date}\n\n{message.body or ""}'
            yield {'locator': 'письмо', 'text': text}
        finally:
            message.close()
    else:
        raise ValueError('Unsupported file format; no archive extraction is performed')


def discover_files(root):
    import os
    root = Path(root).resolve()
    for directory, folders, names in os.walk(root, followlinks=False):
        folders[:] = [name for name in folders if name.casefold() not in SKIP_DIRS
                      and not Path(directory, name).is_symlink()]
        for name in names:
            candidate = Path(directory, name)
            if not name.startswith('~$') and candidate.suffix.casefold() in SUPPORTED and not candidate.is_symlink():
                yield checked_path(candidate, root)
