from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

from docx import Document
from docx.table import Table

MAX_BYTES = 25 * 1024 * 1024
MAX_CHARS = 240_000


class DocumentError(ValueError):
    pass


@dataclass(frozen=True)
class Source:
    location: str
    text: str


@dataclass(frozen=True)
class ParsedDocument:
    name: str
    size: int
    sources: tuple[Source, ...]
    warnings: tuple[str, ...] = ()

    @property
    def chars(self) -> int:
        return sum(len(source.text) for source in self.sources)


def read_txt(data: bytes) -> list[Source]:
    encodings = ("utf-16",) if data.startswith((b"\xff\xfe", b"\xfe\xff")) else (
        "utf-8-sig", "cp1251",
    )
    for encoding in encodings:
        try:
            value = data.decode(encoding).strip()
        except UnicodeError:
            continue
        if not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", value):
            return [Source("текст документа", value)]
    raise DocumentError("Не удалось прочитать TXT. Используйте UTF-8, UTF-16 с BOM или Windows-1251.")


def read_pdf(data: bytes) -> tuple[list[Source], list[str]]:
    import pymupdf

    sources, warnings = [], []
    blank_pages = 0
    chars = 0
    with pymupdf.open(stream=data, filetype="pdf") as document:
        if not document.is_pdf or document.is_repaired:
            raise DocumentError("PDF повреждён или имеет неверный формат.")
        if document.needs_pass:
            raise DocumentError("PDF защищён паролем. Загрузите копию без пароля.")
        for page in document:
            value = page.get_text(sort=True).strip()
            if value:
                chars += len(value)
                if chars > MAX_CHARS:
                    raise DocumentError(f"В документе больше {MAX_CHARS:,} символов. Разделите файл.")
                sources.append(Source(f"стр. {page.number + 1}", value))
            else:
                blank_pages += 1
    if not sources:
        raise DocumentError("В PDF не найден текстовый слой. Для скана сначала выполните OCR.")
    if blank_pages:
        warnings.append(f"Страниц без извлекаемого текста: {blank_pages}. Они пропущены.")
    return sources, warnings


def read_docx(data: bytes) -> list[Source]:
    with ZipFile(BytesIO(data)) as archive:
        if sum(item.file_size for item in archive.infolist()) > 60 * 1024 * 1024:
            raise DocumentError("Содержимое DOCX превышает допустимый объём после распаковки.")
    sources = []
    section = "начало документа"
    for item in Document(BytesIO(data)).iter_inner_content():
        if isinstance(item, Table):
            value = "\n".join(" | ".join(cell.text for cell in row.cells) for row in item.rows)
        else:
            value = item.text.strip()
            style = item.style.name if item.style else ""
            if value and style.startswith(("Heading", "Заголовок")):
                section = value[:120]
        if value.strip():
            sources.append(Source(section, value))
    return sources


def parse_document(name: str, data: bytes) -> ParsedDocument:
    extension = Path(name).suffix.lower()
    if extension not in {".pdf", ".docx", ".txt"}:
        raise DocumentError("Поддерживаются только PDF, DOCX и TXT.")
    if not data:
        raise DocumentError("Файл пуст.")
    if len(data) > MAX_BYTES:
        raise DocumentError("Размер файла превышает 25 МБ.")
    warnings = []
    try:
        if extension == ".pdf":
            sources, warnings = read_pdf(data)
        elif extension == ".docx":
            sources = read_docx(data)
        else:
            sources = read_txt(data)
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"Не удалось прочитать {extension.upper()[1:]}. Проверьте целостность файла.") from exc
    result = ParsedDocument(name, len(data), tuple(source for source in sources if source.text), tuple(warnings))
    if not result.chars:
        raise DocumentError("Документ не содержит извлекаемого текста.")
    if result.chars > MAX_CHARS:
        raise DocumentError(f"В документе больше {MAX_CHARS:,} символов. Разделите файл.")
    return result
