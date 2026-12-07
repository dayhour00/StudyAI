from io import BytesIO

import pymupdf
import pytest
from docx import Document

from services.document_parser import DocumentError, parse_document


def test_pdf_extracts_text_and_preserves_page():
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page().insert_text((50, 50), "Algorithm")
        result = parse_document("lecture.pdf", pdf.tobytes())
    assert result.sources[0].location == "стр. 2"
    assert result.sources[0].text == "Algorithm"
    assert result.warnings


def test_pdf_without_text_layer():
    with pymupdf.open() as pdf:
        pdf.new_page().draw_rect((25, 25, 100, 100))
        with pytest.raises(DocumentError, match="текстовый слой"):
            parse_document("scan.pdf", pdf.tobytes())


def test_docx_preserves_heading_and_table():
    document = Document()
    document.add_heading("Алгоритмы", level=1)
    document.add_paragraph("Изучим алгоритмы поиска.")
    document.add_table(rows=1, cols=1).cell(0, 0).text = "Массив"
    data = BytesIO()
    document.save(data)
    result = parse_document("lecture.docx", data.getvalue())
    assert result.sources[1].location == "Алгоритмы"
    assert result.sources[-1].text == "Массив"


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "cp1251"])
def test_txt_encodings(encoding):
    text = "Лекция об алгоритмах"
    result = parse_document("lecture.TXT", text.encode(encoding))
    assert result.sources[0].text == text
    assert result.chars == len(text)


@pytest.mark.parametrize(("name", "data", "message"), [
    ("empty.txt", b"", "пуст"),
    ("empty.txt", b" \n\t", "не содержит"),
    ("not.pdf", b"non-PDF", "прочитать"),
    ("not.docx", b"non-DOCX", "прочитать"),
    ("malformed.txt", b"\x00\x01", "прочитать"),
    ("bad.xlsx", b"abc", "Поддерживаются"),
])
def test_unusable_files(name, data, message):
    with pytest.raises(DocumentError, match=message):
        parse_document(name, data)
