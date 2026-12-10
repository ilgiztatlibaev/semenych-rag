"""Build the public one-page architecture diagram (PDF and SVG).

Run with the project's document runtime; no models or corpus are required.
The diagram is fully vector-based. Pass --font and --bold-font for other fonts.
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


WIDTH, HEIGHT = 1190.55, 841.89  # A3 landscape, points
INK = "#24334D"
MUTED = "#53647A"
BLUE = "#176BA0"
GREEN = "#207B63"
SLATE = "#91A1B3"


class Diagram:
    def __init__(self, output: Path, regular_font: Path, bold_font: Path):
        pdfmetrics.registerFont(TTFont("DiagramArial", str(regular_font)))
        pdfmetrics.registerFont(TTFont("DiagramArialBold", str(bold_font)))
        self.pdf = canvas.Canvas(str(output / "architecture.pdf"), pagesize=(WIDTH, HEIGHT))
        self.pdf.setTitle("Семёныч: локальная архитектура RAG")
        self.pdf.setAuthor("")
        self.pdf.setSubject("")
        self.pdf.setCreator("")
        self.pdf.setKeywords("")
        self.pdf._doc.info.producer = ""
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}pt" height="{HEIGHT}pt" viewBox="0 0 {WIDTH} {HEIGHT}">',
            '<title>Семёныч: локальная архитектура RAG</title>',
            '<desc>Индексирование документов и ответы по выбранным источникам. Вычисления и хранение локальны.</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
        ]
        self.output = output

    def rect(self, x, y, w, h, fill="white", stroke=SLATE, radius=8, dash=False, sw=1.2):
        self.pdf.saveState()
        self.pdf.setFillColor(fill)
        self.pdf.setStrokeColor(stroke)
        self.pdf.setLineWidth(sw)
        self.pdf.setDash(5, 4) if dash else self.pdf.setDash()
        self.pdf.roundRect(x, HEIGHT - y - h, w, h, radius, stroke=1, fill=1)
        self.pdf.restoreState()
        dash_attr = ' stroke-dasharray="5 4"' if dash else ""
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash_attr}/>')

    def text(self, x, y, content, size=14, bold=False, color=INK, anchor="start"):
        font = "DiagramArialBold" if bold else "DiagramArial"
        self.pdf.setFont(font, size)
        self.pdf.setFillColor(color)
        if anchor == "middle":
            self.pdf.drawCentredString(x, HEIGHT - y, content)
        else:
            self.pdf.drawString(x, HEIGHT - y, content)
        weight = ' font-weight="700"' if bold else ""
        self.svg.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" text-anchor="{anchor}"{weight}>{html.escape(content)}</text>')

    def path(self, points, color=SLATE, dash=False, arrow=True, sw=1.7):
        self.pdf.saveState()
        self.pdf.setStrokeColor(color)
        self.pdf.setFillColor(color)
        self.pdf.setLineWidth(sw)
        self.pdf.setDash(5, 4) if dash else self.pdf.setDash()
        p = self.pdf.beginPath()
        p.moveTo(points[0][0], HEIGHT - points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, HEIGHT - y)
        self.pdf.drawPath(p)
        dash_attr = ' stroke-dasharray="5 4"' if dash else ""
        coords = " ".join(f"{x},{y}" for x, y in points)
        self.svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round"{dash_attr}/>')
        if arrow:
            x, y = points[-1]
            px, py = points[-2]
            if x > px:
                tri = [(x, y), (x - 6, y - 3.5), (x - 6, y + 3.5)]
            elif x < px:
                tri = [(x, y), (x + 6, y - 3.5), (x + 6, y + 3.5)]
            elif y > py:
                tri = [(x, y), (x - 3.5, y - 6), (x + 3.5, y - 6)]
            else:
                tri = [(x, y), (x - 3.5, y + 6), (x + 3.5, y + 6)]
            self.pdf.setDash()
            t = self.pdf.beginPath()
            t.moveTo(tri[0][0], HEIGHT - tri[0][1])
            for tx, ty in tri[1:]:
                t.lineTo(tx, HEIGHT - ty)
            t.close()
            self.pdf.drawPath(t, stroke=0, fill=1)
            coords = " ".join(f"{tx},{ty}" for tx, ty in tri)
            self.svg.append(f'<polygon points="{coords}" fill="{color}"/>')
        self.pdf.restoreState()

    def node(self, x, y, w, h, title, lines, color, fill, size=13.7, step=18):
        self.rect(x, y, w, h, fill=fill, stroke=color)
        self.text(x + 13, y + 25, title, size=16, bold=True, color=color)
        for i, line in enumerate(lines):
            if pdfmetrics.stringWidth(line, "DiagramArial", size) > w - 24:
                raise ValueError(f"Line does not fit its node: {line}")
            self.text(x + 13, y + 48 + i * step, line, size=size)

    def finish(self):
        self.pdf.showPage()
        self.pdf.save()
        self.svg.append("</svg>")
        (self.output / "architecture.svg").write_text("\n".join(self.svg) + "\n", encoding="utf-8")


def build(output, font, bold_font):
    d = Diagram(output, font, bold_font)
    d.text(35, 44, "Семёныч: локальная архитектура RAG", size=27, bold=True)
    d.text(36, 74, "Два потока: подготовка индекса и ответ по выбранным источникам", size=14.5, color=MUTED)

    # This boundary is the main architectural claim: no remote computation.
    d.rect(32, 107, 1126, 647, stroke="#ABB8C8", radius=12, sw=1.3)
    d.text(51, 137, "ЛОКАЛЬНЫЙ ПК", size=14.5, bold=True)
    d.rect(211, 117, 921, 31, fill="#F0F3F7", stroke="#D6DEE8", radius=6, sw=0.8)
    d.text(225, 138, "Backend Python управляет парсингом, индексированием, поиском, контекстом и ответом", size=14)

    # External gateway is strictly optional and only provides access.
    d.rect(907, 16, 251, 72, fill="#FAFBFC", stroke=SLATE, dash=True)
    d.text(920, 35, "Внешний HTTPS gateway", size=14, bold=True, color=MUTED)
    d.text(920, 54, "только доступ; production", size=12.8, color=MUTED)
    d.text(920, 73, "не входит в учебное ядро", size=12.8, color=MUTED)
    d.path([(1032, 88), (1032, 117)], dash=True, color=SLATE)

    d.text(52, 175, "1  OFFLINE / ИНДЕКСИРОВАНИЕ", size=15, bold=True, color=BLUE)
    ox = [52, 274, 496, 718, 940]
    ow, oy, oh = 192, 191, 92
    offline = [
        ("Оригиналы", ["только чтение", "Office · PDF · текст"]),
        ("Парсеры Python", ["по форматам файлов", "PDF: без OCR"]),
        ("Структура и чанки", ["350 токенов", "перекрытие: 48"]),
        ("E5: документы", ["multilingual-e5-small", "384 измерения · L2"]),
        ("Qdrant", ["Cosine", "vector + text + locator"]),
    ]
    for x, (title, lines) in zip(ox, offline):
        d.node(x, oy, ow, oh, title, lines, BLUE, "#F1F8FD")
    for left, right in zip(ox, ox[1:]):
        d.path([(left + ow, oy + oh / 2), (right, oy + oh / 2)], color=BLUE)

    d.rect(52, 312, 440, 66, fill="#FFF9EA", stroke="#B58A31")
    d.text(65, 334, "SQLite: служебное состояние", size=15.5, bold=True, color="#875F12")
    d.text(65, 354, "реестр · SHA-256 · версии · очередь", size=13.5)
    d.text(65, 371, "Отдельно от векторного хранилища", size=12.3, color=MUTED)
    d.rect(530, 312, 602, 66, fill="#FAFBFC", stroke=SLATE, dash=True)
    d.text(543, 334, "Готовый текстовый индекс SQLite (необязательно)", size=15.5, bold=True, color=MUTED)
    d.text(543, 354, "Промежуточный текст и локаторы; чтение без изменения источника", size=13.5)
    d.text(543, 371, "Альтернативный вход на этап структурных частей и чанков", size=12.3, color=MUTED)
    d.path([(831, 312), (831, 297), (592, 297), (592, 283)], color=SLATE, dash=True)

    # Connect the indexed store to the online query without crossing nodes.
    d.path([(1036, 283), (1145, 283), (1145, 394), (736.5, 394), (736.5, 431)], color=BLUE)
    d.text(889, 390, "готовый индекс", size=11.8, color=BLUE)
    d.text(52, 417, "2  ONLINE / ПОИСК И ОТВЕТ", size=15, bold=True, color=GREEN)

    xs = [52, 341, 630, 919]
    w, y1, h1 = 213, 431, 98
    online_first = [
        ("Вопрос", ["история уточнений", "части составного запроса"]),
        ("E5: запрос", ["та же модель, 384", "префикс query:"]),
        ("ANN в Qdrant", ["готовые версии + ACL", "reranker: по выбору"]),
        ("Выбор источников", ["пользователь выбирает", "найденные документы"]),
    ]
    for x, (title, lines) in zip(xs, online_first):
        d.node(x, y1, w, h1, title, lines, GREEN, "#F0F9F5")
    for left, right in zip(xs, xs[1:]):
        d.path([(left + w, y1 + h1 / 2), (right, y1 + h1 / 2)], color=GREEN)

    y2, h2 = 591, 123
    d.node(919, y2, w, h2, "Сборка контекста", [
        "полный текст, если входит",
        "иначе до 32 hits / документ",
        "расширение до родителя",
        "абзац · таблица · лист",
        "лимит: 24 000 символов",
    ], GREEN, "#F0F9F5", size=12.6, step=17)
    d.node(630, y2, w, h2, "Qwen3.5-4B", ["GGUF · llama.cpp", "локальная генерация"], GREEN, "#F0F9F5")
    d.node(341, y2, w, h2, "Проверка цитат", ["сверка с выбранными", "источниками и локаторами"], GREEN, "#F0F9F5", size=13.2)
    d.node(52, y2, w, h2, "Ответ", ["проверенные цитаты", "ссылки на источники"], GREEN, "#F0F9F5")
    d.path([(1025.5, y1 + h1), (1025.5, y2)], color=GREEN)
    d.text(1039, 565, "только выбранные", size=12, color=GREEN)
    for left, right in zip(xs, xs[1:]):
        d.path([(right, y2 + h2 / 2), (left + w, y2 + h2 / 2)], color=GREEN)

    d.text(52, 739, "Вычисления, модели и хранение данных находятся на ПК.", size=14.2, bold=True, color=INK)
    d.text(36, 785, "Ограничения: OCR не подключён. PDF без текстового слоя требует отдельной подготовки.", size=12.8, color=MUTED)
    d.text(36, 807, "Веса моделей не поставляются в репозитории. Пунктир обозначает необязательные компоненты.", size=12.8, color=MUTED)
    d.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/arial.ttf"))
    parser.add_argument("--bold-font", type=Path, default=Path("C:/Windows/Fonts/arialbd.ttf"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    build(args.output, args.font, args.bold_font)
