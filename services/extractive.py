"""Topic-aware extractive notes shared by all three input formats."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import re

from .ai_service import AIError
from .models import Evidence, Section, Summary, Term
from .visuals import Visual

HEADING = re.compile(r"^(?:(?:глава|раздел|документ|лекция|chapter|section)\s+\d+\b|\d+(?:\.\d+)*[.)]\s+)", re.I)
TASK = re.compile(r"^(?:задания для самостоятельной работы|контрольные вопросы|вопросы для самопроверки|источник\s*:|список литературы)", re.I)
DEF = re.compile(r"^([\w][\w ()₀-₉-]{0,52}?)\s*(?:\s[-–—]\s|:\s+|\s+(?:называется|означает)\s+)(.+)$",re.I)
EDGE = re.compile(r"(?<!\w)([A-Za-zА-Яа-я]\d*)\s*(→|↔)\s*([A-Za-zА-Яа-я]\d*)(?!\w)")
STEP = re.compile(r"^(?:шаг|этап|step|stage)\s+(\d+)\s*[.:)\-–]?\s*(.+)",re.I)
STOP = set("который которые этого также можно данный данных этого после между такие через может поэтому является материал другие только этих которые этого their which that with from into these".split())


def tokens(text):
    return {w.lower()[:7] for w in re.findall(r"[^\W\d_]{4,}",text) if w.lower() not in STOP}


def statements(text):
    """Repair physical line wraps before splitting into complete units."""
    buffer = []
    for line in text.splitlines()+[""]:
        line = line.strip()
        if re.fullmatch(r"\d{1,4}",line):
            continue
        structured = DEF.match(line) or STEP.match(line) or "|" in line
        if buffer and (not line or structured or buffer[-1].endswith((".", "!", "?", "…"))):
            joined = " ".join(buffer)
            yield from re.split(r"(?<!\b[А-ЯЁA-Z]\.)(?<=[.!?])\s+(?=[А-ЯЁA-Z«])",joined)
            buffer = []
        if line:
            buffer.append(line)
    if buffer:
        yield " ".join(buffer)


def collect(documents):
    groups = defaultdict(list)
    for index,doc in enumerate(documents,1):
        title = Path(doc.name).stem
        heading = title
        reader = any(re.search(r"(?im)^\s*Документ\s+\d+\s*$",s.text) for s in doc.sources)
        skip = reader
        stacked_heading = False
        for source in doc.sources:
            if doc.name.lower().endswith(".docx") and source.location != "начало документа":
                heading = source.location
            label = f"[{index}] {doc.name[:140]}, {source.location}"
            lines = []
            def flush():
                for unit in statements("\n".join(lines)):
                    unit = re.sub(r"\s+"," ",unit).strip()
                    if (len(unit)>=8 and "?" not in unit and unit != heading
                            and not re.match(r"^(?:теоретический материал для|содержание$|оглавление$)",unit,re.I)):
                        for part in re.findall(r".{1,1450}(?:\s+|$)|.{1,1450}",unit):
                            groups[index,heading].append(Evidence(text=part.strip(),source=label))
                lines.clear()
            for raw in source.text.splitlines():
                line = raw.strip()
                numbered = HEADING.match(line)
                named = (len(line.split()) in range(1,10) and 4<=len(line)<=88 and
                         line[0].isupper() and not re.search(r"[.!?;=|→]",line) and
                         (line.endswith(":") or line.isupper() or line==source.location))
                if reader and re.fullmatch(r"Документ\s+\d+",line,re.I):
                    flush()
                    heading, skip, stacked_heading = line, False, True
                elif reader and stacked_heading and line and len(raw)-len(raw.lstrip())>=2 and len(heading)<210:
                    heading += " " + line
                    stacked_heading = not line.endswith(("...", "…"))
                elif TASK.match(line) or (reader and re.match(r"^Раздел\s+\d+",line,re.I)):
                    flush()
                    skip = True
                    stacked_heading = False
                elif not reader and ((numbered and len(line.split())<=10 and not re.search(r"[,?!;=]",line)
                       and not line.endswith(".")) or named):
                    flush()
                    heading = line.rstrip(":")
                    skip = False
                elif not skip:
                    if line:
                        stacked_heading = False
                    lines.append(line)
            flush()
    return groups


def diverse(points,limit):
    unique = list({p.text.casefold():p for p in points}.values())
    bags = [tokens(p.text) for p in unique]
    counts = Counter(w for bag in bags for w in bag)
    scores = [sum(math.log1p(counts[w]) for w in bag)/math.sqrt(max(1,len(bag)))
              + 2*bool(re.search(r"=|\d{4}|приводит|обуслов|в результате|называется|because|therefore",p.text,re.I))
              - 4*(len(p.text)<32) for p,bag in zip(unique,bags)]
    chosen = []
    remaining = set(range(len(unique)))
    while remaining and len(chosen)<limit:
        def score(i):
            overlap=max((len(bags[i]&bags[j])/max(1,len(bags[i]|bags[j])) for j in chosen),default=0)
            proximity=max((1/(1+abs(i-j)) for j in chosen),default=0)
            return scores[i]-8*overlap-3*proximity,-i
        best=max(remaining,key=score)
        chosen.append(best)
        remaining.remove(best)
    return [unique[i] for i in sorted(chosen)]


def details(points):
    terms, formulas, examples = {}, [], []
    for p in points:
        match=DEF.match(p.text)
        if (match and len(match[1].split())<=5 and not match[2].startswith(("«",'"'))
                and not re.search(r"сказал|выкрик|ответил|добавил|говорил|совета министров",match[1],re.I)
                and not re.match(r"^(?:в целях|в случае|далее|это я)",match[2],re.I)
                and match[1].casefold() not in {"пример","формула","например","источник","вывод","для этого необходимо"}
                and (":" in p.text or p.text[0].isupper() or "называется" in p.text or "означает" in p.text)):
            terms.setdefault(match[1].casefold(),Term(name=match[1],definition=match[2],source=p.source))
        if re.search(r"(?:\bформула\s*:|[\w)₀-₉]\s*[=∪∩⊆]\s*\S)",p.text,re.I):
            formulas.append(p)
        if re.search(r"^(пример|например|example)\b",p.text,re.I):
            examples.append(p)
    return list(terms.values()), formulas, examples


def choose_visual(points,terms):
    for p in points:
        edges=EDGE.findall(p.text)
        if 2<=len(edges)<=8 and len({n for a,_,b in edges for n in (a,b)})<=8 and all(a!=b for a,_,b in edges):
            return Visual(kind="drawing",title="Связи из материала",source=p.source,
                          columns=["Откуда","Связь","Куда"],rows=[list(e) for e in edges])
    for source in dict.fromkeys(p.source for p in points):
        local=[p for p in points if p.source==source]
        steps=[m for p in local if (m:=STEP.match(p.text))]
        if 2<=len(steps)<=8 and [int(m[1]) for m in steps]==list(range(1,len(steps)+1)) and all(len(m[2])<=160 for m in steps):
            return Visual(kind="process",title="Последовательность действий",source=source,
                          columns=["Этап","Действие"],rows=[[m[1],m[2]] for m in steps])
        table=[p.text.strip("| ").split("|") for p in local if "|" in p.text]
        if len(table)>=3 and 2<=len(table[0])<=4 and all(len(row)==len(table[0]) and all(0<len(c.strip())<=160 for c in row) for row in table):
            return Visual(kind="table",title="Данные источника",source=source,columns=table[0],rows=table[1:9])
        words=[t for t in terms if t.source==source and len(t.definition)<=160]
        if len(words)>=3:
            return Visual(kind="table",title="Сопоставление понятий",source=source,columns=["Понятие","Определение"],
                          rows=[[t.name,t.definition] for t in words[:6]])
    return None


def build_notes(documents,mode):
    groups=collect(documents)
    if not groups:
        raise AIError("Не удалось выделить содержательные утверждения. Проверьте текстовый слой или выберите другой материал.")
    depth={"Краткий":2,"Стандартный":4,"Подробный":7}[mode]
    sections, terms, formulas, examples, leftovers = [], [], [], [], []
    items=list(groups.items())
    # Combine adjacent sections in long books, retaining the entire source range.
    stride=math.ceil(len(items)/20)
    for pos in range(0,len(items),stride):
        block=items[pos:pos+stride]
        title=block[0][0][1]
        if len(block)>1:
            title += " / "+block[-1][0][1]
        points=[p for _,ps in block for p in ps]
        words, maths, illustrations=details(points)
        terms.extend(words)
        formulas.extend(maths)
        examples.extend(illustrations)
        # Sample successive parts so that a dense beginning cannot dominate an unheaded chapter.
        bands = min(depth, max(1,len(points)//5))
        chosen = []
        for i in range(bands):
            batch = points[i*len(points)//bands:(i+1)*len(points)//bands]
            chosen.extend(diverse(batch,depth//bands + int(i < depth%bands)))
        leftovers.extend(p for p in points if p not in chosen)
        sections.append(Section(title=title[:300],points=chosen,visual=choose_visual(points,words)))
    all_points=[p for section in sections for p in section.points]
    ideas=diverse(leftovers or all_points,depth)
    distinct=[p for p in leftovers if p not in ideas]
    endings=[p for p in distinct if re.search(r"итог|таким образом|следовательно|в результате|conclusion|therefore",p.text,re.I)]
    conclusions=diverse(endings or distinct[-max(1,depth):] or ideas[-1:],min(depth,3))
    title=Path(documents[0].name).stem if len(documents)==1 else "Конспект учебных материалов"
    description = diverse([p for p in leftovers if p not in ideas and p not in conclusions],1)
    overview = description[0].text if description else "Основные положения по теме «"+title+"»."
    return Summary(title=title[:200],description=overview[:1500],
                   sections=sections,key_ideas=ideas,terms=list({t.name.casefold():t for t in terms}.values())[:30],
                   formulas=formulas[:20],examples=examples[:20],conclusions=conclusions)

