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


def passages_summary(documents, mode):
    """Extract whole statements from each part of a PDF reader."""
    groups = {}
    for index, document in enumerate(documents, 1):
        marked = any(re.search(r"(?im)^\s*Документ\s+\d+\s*$", s.text) for s in document.sources)
        section = None
        skip = marked
        for source in document.sources:
            label = f"[{index}] {document.name[:140]}, {source.location}"
            if not marked:
                section = label
                skip = False
            blocks = re.split(r"(?im)^\s*(Документ\s+\d+|Задания для самостоятельной работы|Раздел\s+\d+\.[^\n]*)\s*$", source.text)
            for position, block in enumerate(blocks):
                if position % 2:
                    skip = not block.lower().startswith("документ")
                    if not skip:
                        section = f"{document.name[:80]} · {block.strip()}"
                    continue
                if skip or not section:
                    continue
                if position > 0:
                    lines = block.strip("\r\n").splitlines()
                    heading = []
                    while lines and len(heading) < 4 and len(lines[0]) - len(lines[0].lstrip()) >= 2:
                        heading.append(lines.pop(0).strip())
                        if heading[-1].endswith("..."):
                            break
                    if heading:
                        section += " · " + " ".join(heading)[:200]
                        block = "\n".join(lines)
                body = re.split(r"(?im)^\s*Источник\s*:", block)[0]
                body = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", body)
                for paragraph in re.split(r"\n[ \t]*\n|\n(?=[ \t]{3,}[А-ЯЁ])", body):
                    paragraph = re.sub(r"\s+", " ", paragraph).strip()
                    for sentence in re.split(r'(?<!\b[А-ЯЁA-Z]\.)(?<=[.!?])\s+(?=[А-ЯЁA-Z«])', paragraph):
                        if (35 <= len(sentence) <= 520 and sentence.endswith((".", "!", "»"))
                                and "?" not in sentence and not sentence[0].islower()):
                            point = Evidence(text=sentence, source=label)
                            groups.setdefault(section, []).append(point)
    if not groups:
        return None
    limit = {"Краткий": 2, "Стандартный": 4, "Подробный": 7}[mode]
    keys = list(groups)
    if len(keys) > 20:
        keys = [keys[round(i * (len(keys) - 1) / 19)] for i in range(20)]
    sections, ideas, conclusions = [], [], []
    for key in keys:
        points = list({p.text: p for p in groups[key]}.values())
        def rank(point):
            fact = re.search(r"\b\d{2,4}\b|в результате|послужил|обязуется|запрещ|причин|вступил", point.text, re.I)
            return (bool(fact), 65 <= len(point.text) <= 340)
        ordered = sorted(points, key=rank, reverse=True)
        ideas.append(ordered[0])
        selected = ordered[1:limit + 1] or ordered[:1]
        sections.append(Section(title=key, points=sorted(selected, key=points.index)))
        remaining = [p for p in points if p not in [ordered[0], *selected]]
        if remaining:
            conclusions.append(max(reversed(remaining), key=rank))
    return Summary(title=documents[0].name.rsplit(".", 1)[0][:140],
                   description="Подборка утверждений из источников. Предложения сгруппированы по документам или страницам.",
                   sections=sections, key_ideas=ideas, terms=[], examples=[], formulas=[],
                   conclusions=conclusions[:15] or ideas[-1:])


def demo_summary(documents: list[ParsedDocument], mode: str) -> Summary:
    chunks = source_chunks(documents)
    if not chunks:
        raise AIError("Загрузите документ с текстом.")
    if all(doc.name.lower().endswith(".pdf") and any(
        re.search(r"(?im)^\s*Документ\s+\d+\s*$", source.text) for source in doc.sources
    ) for doc in documents):
        result = passages_summary(documents, mode)
        if result is not None:
            return result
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
