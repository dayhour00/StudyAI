from io import BytesIO
from pathlib import Path

import pymupdf
import pytest
from docx import Document

from services.document_parser import parse_document
from services.exporter import export_summary
from services.summarizer import demo_summary


@pytest.mark.parametrize("extension", ["pdf", "docx", "md", "txt"])
def test_export_contains_russian_text_and_demo_label(extension):
    example = Path(__file__).parents[1] / "examples" / "algorithms.txt"
    parsed = parse_document(example.name, example.read_bytes())
    summary = demo_summary([parsed], "Стандартный")
    payload = export_summary(summary, extension, True, [parsed.name])
    if extension == "pdf":
        with pymupdf.open(stream=payload, filetype="pdf") as document:
            text = " ".join(" ".join(page.get_text() for page in document).split())
    elif extension == "docx":
        text = "\n".join(paragraph.text for paragraph in Document(BytesIO(payload)).paragraphs)
    else:
        text = payload.decode("utf-8-sig")
    assert "Демонстрационный режим" in text
    assert "Ключевые термины" in text
    assert "Алгоритм" in text


def test_pdf_export_continues_across_pages():
    parsed = parse_document("long.txt", ("Очень длинная строка " * 85 + "\n").encode())
    result = demo_summary([parsed], "Подробный")
    long_title = "Длинное название " * 83
    extended = result.model_copy(update={"title": long_title, "description": long_title})
    with pymupdf.open(stream=export_summary(extended, "pdf", True, [parsed.name]), filetype="pdf") as pdf:
        assert len(pdf) > 1
        assert "long.txt" in pdf[-1].get_text()
