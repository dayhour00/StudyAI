from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import re

from docx import Document

from .models import Summary


def content_blocks(summary: Summary, demo: bool, names: list[str]):
    yield 1, summary.title
    if demo:
        yield 0, "Демонстрационный режим. Выдержки сформированы без ИИ."
    yield 0, summary.description
    for section in summary.sections:
        yield 2, section.title
        for item in section.points:
            yield -1, f"{item.text} [{item.source}]"
    for label, entries in (
        ("Ключевые мысли", summary.key_ideas), ("Формулы", summary.formulas),
        ("Примеры", summary.examples), ("Выводы", summary.conclusions),
    ):
        yield 2, label
        if not entries:
            yield 0, "В материале не выделены."
        for item in entries:
            yield -1, f"{item.text} [{item.source}]"
    yield 2, "Ключевые термины"
    if not summary.terms:
        yield 0, "В материале не выделены."
    for term in summary.terms:
        yield -1, f"{term.name}: {term.definition} [{term.source}]"
    yield 2, "Загруженные документы"
    for index, name in enumerate(names, 1):
        yield -1, f"[{index}] {name}"


def pdf_font() -> pymupdf.Font:
    import pymupdf

    if configured := os.getenv("PDF_FONT_PATH"):
        path = Path(configured)
        if not path.is_file():
            raise ValueError("Шрифт PDF_FONT_PATH не найден.")
        return pymupdf.Font(fontfile=str(path))
    windows = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"
    for path in (windows / "arial.ttf", windows / "segoeui.ttf",
                 Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")):
        if path.is_file():
            return pymupdf.Font(fontfile=str(path))
    return pymupdf.Font("cjk")


def wrap_lines(text: str, font, size: int, width: float):
    for line in text.split("\n"):
        current = ""
        for word in line.split():
            candidate = f"{current} {word}" if current else word
            if font.text_length(candidate, fontsize=size) <= width:
                current = candidate
                continue
            if current:
                yield current
            current = ""
            for char in word:
                if current and font.text_length(current + char, fontsize=size) > width:
                    yield current
                    current = ""
                current += char
        yield current


def make_pdf(blocks) -> bytes:
    import pymupdf

    font = pdf_font()
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        writer = pymupdf.TextWriter(page.rect)
        y = 55
        for level, text in blocks:
            size = {1: 20, 2: 15}.get(level, 11)
            x = 56 if level == -1 else 45
            for line in wrap_lines(("- " if level == -1 else "") + text, font, size, page.rect.width - x - 45):
                if y + size > page.rect.height - 44:
                    writer.write_text(page)
                    page = pdf.new_page()
                    writer = pymupdf.TextWriter(page.rect)
                    y = 55
                writer.append((x, y), line, font=font, fontsize=size)
                y += size * 1.42
            y += 6 if level else 9
        writer.write_text(page)
        pdf.subset_fonts()
        return pdf.tobytes(garbage=4, deflate=True)


def export_summary(summary: Summary, format_name: str, demo: bool, names: list[str]) -> bytes:
    blocks = list(content_blocks(summary, demo, names))
    if format_name == "pdf":
        return make_pdf(blocks)
    if format_name == "docx":
        document = Document()
        for level, text in blocks:
            safe_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
            if level > 0:
                document.add_heading(safe_text, level=level)
            else:
                document.add_paragraph(safe_text, style="List Bullet" if level == -1 else None)
        output = BytesIO()
        document.save(output)
        return output.getvalue()
    if format_name not in {"md", "txt"}:
        raise ValueError("Неизвестный формат экспорта.")
    if format_name == "md":
        def escape_markdown(text):
            return re.sub(r"([\\`*_{}\[\]<>#!|])", r"\\\1", text).replace("\n", "\n  ")
        lines = [({1: "# ", 2: "## ", -1: "- "}.get(level, "") + escape_markdown(text)) for level, text in blocks]
        return ("\n\n".join(lines) + "\n").encode("utf-8")
    return ("\n\n".join(("- " if level == -1 else "") + text for level, text in blocks) + "\n").encode("utf-8-sig")
