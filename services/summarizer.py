import json
import re
from collections.abc import Callable

from .ai_service import AIError, AIService
from .document_parser import MAX_CHARS, ParsedDocument
from .models import Evidence, Section, Summary, Term

MODES = {
    "Краткий": "Дай 2-4 ключевые мысли и только самые важные разделы.",
    "Стандартный": "Дай 4-8 ключевых мыслей, сохрани основные разделы и важные детали.",
    "Подробный": "Дай до 15 ключевых мыслей, сохрани нюансы, формулы и примеры из источника.",
}
SCHEMA_GUIDE = (
    "Заполни title, description, sections, key_ideas, terms, formulas, examples, conclusions. "
    "В каждом пункте и термине дословно скопируй поле source из входных данных. "
    "Для отсутствующих определений, формул и примеров верни пустые массивы. "
    "Не добавляй предположения и не дублируй пункты. "
    "Ограничь отдельное пояснение примерно 220 символами; для дословной формулы допустимо больше."
)


def split_text(text: str, limit: int = 1700) -> list[str]:
    if limit < 1:
        raise ValueError("Лимит должен быть положительным.")
    parts = []
    rest = text.strip()
    while len(rest) > limit:
        cut = max(rest.rfind("\n", 0, limit + 1), rest.rfind(" ", 0, limit + 1))
        if cut < max(1, limit // 2):
            cut = limit
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        parts.append(rest)
    return parts


def source_chunks(documents: list[ParsedDocument]) -> list[list[dict[str, str]]]:
    if sum(doc.chars for doc in documents) > MAX_CHARS:
        raise AIError(f"Общий объём превышает {MAX_CHARS:,} символов. Обработайте материалы отдельными наборами.")
    chunks, current = [], []
    chars = 0
    for index, document in enumerate(documents, start=1):
        for source in document.sources:
            label = f"[{index}] {document.name[:140]}, {source.location}"
            for part in split_text(source.text):
                entry = {"source": label, "text": part}
                size = len(json.dumps(entry, ensure_ascii=False).encode("utf-8")) + 2
                if current and chars + size > 8200:
                    chunks.append(current)
                    current, chars = [], 0
                current.append(entry)
                chars += size
    if current:
        chunks.append(current)
    return chunks


def checked_summary(ai, material, instruction, allowed, tokens=4800) -> Summary:
    result = ai.request(Summary, SCHEMA_GUIDE + " " + instruction, material, output_tokens=tokens)
    try:
        result.verify_sources(allowed)
    except ValueError as exc:
        raise AIError(str(exc)) from exc
    return result


def merge_material(pair, mode):
    """Keep provenance intact while bounding intermediate requests."""
    limit = {"Краткий": 3, "Стандартный": 5, "Подробный": 8}[mode]
    material = []
    for summary, _ in pair:
        sections = [{"title": section.title[:140], "points": section.points[:2]}
                    for section in summary.sections[:limit]]
        compact = {
            "title": summary.title[:140], "description": summary.description[:190],
            "sections": sections, "key_ideas": summary.key_ideas[:limit],
            "terms": summary.terms[:limit + 2], "formulas": summary.formulas[:limit],
            "examples": summary.examples[:limit], "conclusions": summary.conclusions[:3],
        }
        material.append(compact)
    for text_limit in (260, 145, 85):
        def compact_item(item):
            return {key: value if key == "source" else value[:text_limit]
                    for key, value in item.model_dump().items()}

        payload = [{
            "title": value["title"], "description": value["description"],
            "sections": [{"title": section["title"], "points": [compact_item(item) for item in section["points"]]}
                         for section in value["sections"]],
            **{key: [compact_item(item) for item in value[key]]
               for key in ("key_ideas", "terms", "formulas", "examples", "conclusions")},
        } for value in material]
        if len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) <= 22_000:
            return payload
        limit = max(1, limit // 2)
        for value in material:
            for key in ("sections", "key_ideas", "terms", "formulas", "examples", "conclusions"):
                value[key] = value[key][:limit]
    raise AIError("Промежуточный конспект слишком велик. Обработайте материалы отдельными наборами.")


def summarize(documents: list[ParsedDocument], mode: str, ai: AIService,
              progress: Callable[[float, str], None]) -> Summary:
    chunks = source_chunks(documents)
    if not chunks:
        raise AIError("Загрузите документ с текстом.")
    if len(chunks) == 1:
        progress(0.35, "Анализ материала")
        return checked_summary(ai, chunks[0], MODES[mode], {item["source"] for item in chunks[0]})

    partial = []
    for index, chunk in enumerate(chunks, 1):
        progress((index - 1) / len(chunks) * 0.75, f"Часть {index} из {len(chunks)}")
        refs = {item["source"] for item in chunk}
        result = checked_summary(ai, chunk, "Составь рабочий конспект части. Сохраняй уникальные термины и формулы. Используй до 5 разделов.", refs)
        partial.append((result, refs))
    while len(partial) > 1:
        progress(0.85, f"Объединение конспектов: {len(partial)}")
        merged = []
        for offset in range(0, len(partial), 2):
            pair = partial[offset:offset + 2]
            if len(pair) == 1:
                merged.append(pair[0])
                continue
            material = merge_material(pair, mode)
            allowed = pair[0][1] | pair[1][1]
            instruction = "Объедини конспекты частей. Сохрани ключевые термины, формулы и ссылки. " + MODES[mode]
            merged.append((checked_summary(ai, material, instruction, allowed), allowed))
        partial = merged
    return partial[0][0]


def demo_summary(documents: list[ParsedDocument], mode: str) -> Summary:
    chunks = source_chunks(documents)
    if not chunks:
        raise AIError("Загрузите документ с текстом.")
    limits = {"Краткий": 2, "Стандартный": 4, "Подробный": 7}
    selected = []
    terms, formulas, examples = [], [], []
    seen_terms = set()
    for chunk in chunks:
        for entry in chunk:
            for line in entry["text"].splitlines():
                line = line.strip()
                if not line:
                    continue
                point = Evidence(text=line[:350], source=entry["source"])
                if len(selected) < limits[mode]:
                    selected.append(point)
                term = re.fullmatch(r"([^:=]{2,65})\s*[:—–]\s*(.{12,})", line)
                if (term and len(terms) < 30
                        and term[1].strip().casefold() not in seen_terms | {"формула", "пример"}):
                    seen_terms.add(term[1].strip().casefold())
                    terms.append(Term(name=term[1].strip(), definition=term[2][:360], source=point.source))
                if re.match(r"формула\s*:", line, re.I) and len(formulas) < 20:
                    formulas.append(point)
                if re.match(r"пример\s*:", line, re.I) and len(examples) < 20:
                    examples.append(point)
    return Summary(title=f"Выдержки из материала: {documents[0].name[:140]}",
                   description="Демонстрационный режим. Строки отобраны из документов по простым правилам.",
                   sections=[Section(title="Фрагменты текста", points=selected)], key_ideas=selected,
                   terms=terms, formulas=formulas, examples=examples, conclusions=selected[-1:])
