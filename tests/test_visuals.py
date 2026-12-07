from io import BytesIO

import pymupdf
import pytest
from docx import Document

from services.document_parser import parse_document
from services.exporter import export_summary
from services.summarizer import demo_summary


@pytest.mark.parametrize(("suffix", "subject", "lines", "kind"), [
    ("pdf", "Relations", ["Directed graph edges: A→B, C→A, A→D.", "The arrows indicate the direction of each connection."], "drawing"),
    ("docx", "Statistics", ["Шаг 1: Собрать наблюдения.", "Шаг 2: Вычислить среднее значение.", "Шаг 3: Сравнить результаты."], "process"),
    ("txt", "Economics", ["Показатель | Значение", "Выручка | 200", "Расходы | 150"], "table"),
    ("txt", "Water", ["Snow melts when supplied with sufficient heat.", "Liquid water collects in the basin."], None),
])
def test_visuals_and_exports(suffix, subject, lines, kind):
    if suffix == "pdf":
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            from services.exporter import pdf_font
            writer = pymupdf.TextWriter(page.rect)
            for i, line in enumerate(lines):
                writer.append((40, 40+i*20), line, font=pdf_font(), fontsize=10)
            writer.write_text(page)
            data = pdf.tobytes()
    elif suffix == "docx":
        doc = Document()
        for line in lines:
            doc.add_paragraph(line)
        buf = BytesIO()
        doc.save(buf)
        data = buf.getvalue()
    else:
        data = "\n".join(lines).encode()
    file = parse_document(f"{subject}.{suffix}", data)
    summary = demo_summary([file], "Стандартный")
    visual = summary.sections[0].visual
    assert (visual.kind if visual else None) == kind
    summary.verify_sources({f"[1] {file.name}, {s.location}" for s in file.sources})
    if visual:
        with pymupdf.open(stream=export_summary(summary, "pdf", True, [file.name]), filetype="pdf") as out:
            assert any(page.get_images() for page in out)
        word = Document(BytesIO(export_summary(summary, "docx", True, [file.name])))
        assert word.tables if kind == "table" else word.inline_shapes
        for fmt in ("md", "txt"):
            assert visual.rows[0][0] in export_summary(summary,fmt,True,[file.name]).decode("utf-8-sig")
