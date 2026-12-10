# Архитектурная схема

- `architecture.pdf` — векторная одностраничная схема A3.
- `architecture.png` — изображение для README и обычного просмотра.
- `architecture.svg` — векторная версия для масштабирования.
- `architecture.mmd` — исходная структура Mermaid.
- `build_architecture.py` — построение PDF и SVG через ReportLab.

Публичная схема не содержит адресов сервера, учётных записей, рабочих путей или документов.
Она показывает архитектуру сервиса; экспорт исходников содержит Python-ядро и CLI без веб-интерфейса.

Для пересборки PDF/SVG установите ReportLab отдельно: `python -m pip install reportlab`.
Запустите `python docs/build_architecture.py`. На Windows используются системные Arial/Arial Bold.
На другой системе передайте пути к шрифтам с кириллицей через `--font` и `--bold-font`.
PNG можно получить из PDF командой Poppler: `pdftoppm -png -singlefile -scale-to 2400 docs/architecture.pdf docs/architecture`.
