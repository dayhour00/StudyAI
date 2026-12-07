from dataclasses import dataclass
from uuid import uuid4
from datetime import datetime
import hashlib
from pathlib import Path
import logging
import os
import re
import time

from dotenv import load_dotenv
import streamlit as st

from services.ai_service import AIError, AIService
from services.document_parser import DocumentError, ParsedDocument, parse_document
from services.exporter import export_summary
from services.models import Quiz, Summary
from services.visuals import render_visual
from services.quiz_generator import generate_quiz, score_quiz
from services.summarizer import MODES, demo_summary, summarize

ROOT = Path(__file__).parent
PAGES = ("Главная", "Создание конспекта", "Ключевые термины", "Самопроверка",
         "История конспектов", "Настройки", "О проекте")
DEMO = "Демонстрация"
EXPORTS = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
           "md": "text/markdown", "txt": "text/plain"}
log = logging.getLogger(__name__)
load_dotenv(ROOT / ".env")
st.set_page_config(page_title="StudyAI", layout="wide", initial_sidebar_state="expanded")


@dataclass(frozen=True)
class StudyResult:
    identifier: int | str
    created: str
    seconds: float
    mode: str
    provider: str
    model: str
    names: list[str]
    summary: Summary


def navigate(page):
    st.session_state.nav = page


def literal(value):
    return re.sub(r"([\\`*_{}\[\]<>#!|])", r"\\\1", value)


def initialize():
    defaults = {"nav": PAGES[0], "provider": DEMO, "models": {
        "OpenAI": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        "Ollama": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
    }, "history": [], "active": None, "file_cache": {}, "attempt": 0}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def current_result():
    return next((row for row in st.session_state.history if row.identifier == st.session_state.active), None)


history_storage = st.components.v2.component("studyai_history", js="""
export default function ({data, setStateValue}) {
    const prefix = "studyai.notes.v1.";
    try {
        for (const note of data.notes) {
            const key = prefix + note.identifier;
            if (localStorage.getItem(key) === null)
                localStorage.setItem(key, JSON.stringify(note));
        }
        if (data.load) {
            const notes = [];
            for (const key of Object.keys(localStorage)) {
                if (!key.startsWith(prefix)) continue;
                try { notes.push(JSON.parse(localStorage.getItem(key))); } catch {}
            }
            setStateValue("snapshot", {notes});
        }
    } catch {
        setStateValue("error", "Хранилище браузера недоступно или заполнено. Скачайте конспект перед закрытием страницы.");
    }
}
""")


def sync_browser_history():
    state = st.session_state
    known = {row.identifier for row in state.history}
    notes = [dict(vars(row), summary=row.summary.model_dump()) for row in state.history]
    result = history_storage(key="notes_storage", data={"notes": notes, "load": not state.get("history_loaded")},
                             default={"snapshot": None, "error": None},
                             on_snapshot_change=lambda: None, on_error_change=lambda: None)
    if result.error:
        st.warning(result.error)
        return
    if not state.get("history_loaded") and result.snapshot:
        state.history_loaded = True
        for item in result.snapshot.get("notes", []):
            try:
                row = StudyResult(**dict(item, summary=Summary.model_validate(item["summary"])))
                datetime.strptime(row.created,"%d.%m.%Y %H:%M")
                if not isinstance(row.identifier, (int,str)) or not isinstance(row.seconds,(float,int)):
                    continue
                if row.identifier not in known:
                    state.history.append(row)
                    known.add(row.identifier)
            except (ValueError, KeyError, TypeError):
                continue
        if state.history:
            state.history.sort(key=lambda row: datetime.strptime(row.created,"%d.%m.%Y %H:%M"))
            if state.active is None:
                state.active = state.history[-1].identifier
            st.rerun()


def ai_for(provider, model):
    if not model.strip():
        raise AIError("Укажите модель в настройках.")
    return AIService(provider, model, os.getenv("OPENAI_API_KEY", ""),
                     os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"))


def home():
    st.markdown("""
<section class="study-hero">
<h1>Из лекций в конспект</h1>
<p>Загрузите учебные материалы, выделите главное и проверьте себя перед занятием.</p>
</section>
""", unsafe_allow_html=True)
    st.button("Создать конспект", type="primary", on_click=navigate, args=(PAGES[1],))
    for column, (title, body) in zip(st.columns(3), (
        ("Материалы", "Загрузите несколько PDF, DOCX или TXT."),
        ("Конспект", "Выберите глубину разбора и скачайте результат."),
        ("Самопроверка", "Ответьте на вопросы и разберите ошибки."),
    ), strict=True):
        with column, st.container(border=True):
            st.subheader(title)
            st.write(body)


def files_panel() -> list[ParsedDocument]:
    uploads = st.file_uploader("Учебные материалы", type=["pdf", "docx", "txt"],
                               accept_multiple_files=True, max_upload_size=25)
    sample = st.checkbox("Добавить пример «Основы алгоритмов»")
    if len(uploads) + int(sample) > 10:
        st.session_state.file_cache = {}
        st.error("Загрузите до 10 файлов за один раз.")
        return []
    raw = [(file.name, file.getvalue()) for file in uploads]
    if sample:
        raw.append(("algorithms.txt", (ROOT / "examples/algorithms.txt").read_bytes()))
    found, retained = [], {}
    for name, data in raw:
        key = (name, hashlib.sha256(data).digest())
        parsed = retained.get(key) or st.session_state.file_cache.get(key)
        if parsed is None:
            try:
                parsed = parse_document(name, data)
            except DocumentError as exc:
                parsed = str(exc)
        retained[key] = parsed
        with st.container(border=True):
            st.text(name)
            if isinstance(parsed, str):
                st.error(parsed)
            else:
                found.append(parsed)
                st.caption(f"{parsed.size / 1024:,.1f} КБ · {parsed.chars:,} символов")
                for warning in parsed.warnings:
                    st.warning(warning)
    st.session_state.file_cache = retained
    return found


def export_panel(result: StudyResult):
    with st.expander("Скачать конспект"):
        format_name = st.selectbox("Формат", list(EXPORTS), format_func=lambda value: value.upper(),
                                   key=f"format_{result.identifier}")
        try:
            payload = export_summary(result.summary, format_name, result.provider == DEMO, result.names)
        except Exception:
            log.exception("Ошибка экспорта в %s", format_name)
            st.error("Не удалось подготовить файл. Проверьте настройки шрифта для PDF или выберите другой формат.")
        else:
            st.download_button("Скачать файл", payload, f"studyai-{result.identifier}.{format_name}",
                               mime=EXPORTS[format_name], on_click="ignore")


def result_header(result: StudyResult):
    if result.provider == DEMO:
        st.info("Демонстрационный режим. Результат сформирован по правилам без языковой модели.")
    st.caption(f"{result.mode} · {result.provider} {result.model} · {result.seconds:.1f} с")


def show_summary(result: StudyResult):
    result_header(result)
    summary = result.summary
    st.subheader(literal(summary.title))
    st.text(summary.description)
    for section in summary.sections:
        with st.container(border=True):
            st.subheader(literal(section.title))
            for point in section.points:
                st.text(point.text)
                st.caption(literal(point.source))
            if visual := section.visual:
                st.markdown("**" + literal(visual.title) + "**")
                if visual.kind == "table":
                    import pandas as pd
                    st.table(pd.DataFrame(visual.rows, columns=visual.columns))
                else:
                    st.image(render_visual(visual))
                st.caption(literal(visual.source))
    for label, entries in (("Ключевые мысли", summary.key_ideas), ("Формулы", summary.formulas),
                           ("Примеры", summary.examples), ("Итоговые выводы", summary.conclusions)):
        if not entries:
            continue
        with st.expander(label, expanded=label == "Итоговые выводы"):
            for point in entries:
                st.text(point.text)
                st.caption(literal(point.source))
    export_panel(result)


def create_page():
    st.title("Создание конспекта")
    st.caption("До 10 документов, до 25 МБ на файл. Общий объём текста до 240 000 символов.")
    documents = files_panel()
    mode = st.radio("Глубина конспекта", list(MODES), index=1, horizontal=True)
    provider = st.session_state.provider
    model = st.session_state.models.get(provider, "")
    if provider == DEMO:
        st.info("Без подключения ИИ StudyAI собирает выдержки по темам. Для связного пересказа своими словами выберите языковую модель в настройках.")
    consent = False
    if provider == "OpenAI":
        consent = st.checkbox("Разрешаю отправить извлечённый текст и названия файлов в OpenAI. Запросы могут расходовать квоту.",
                              key="summary_consent")
        if not os.getenv("OPENAI_API_KEY"):
            st.warning("Для OpenAI задайте OPENAI_API_KEY в файле .env.")
    disabled = not documents or (provider == "OpenAI" and (not consent or not os.getenv("OPENAI_API_KEY")))
    if st.button("Сформировать конспект", type="primary", disabled=disabled):
        progress = st.progress(0.0, text="Подготовка материалов")
        started = time.perf_counter()
        try:
            if provider == DEMO:
                summary = demo_summary(documents, mode)
            else:
                service = ai_for(provider, model)
                summary = summarize(documents, mode, service, lambda fraction, message: progress.progress(fraction, text=message))
        except AIError as exc:
            st.error(str(exc))
        else:
            elapsed = time.perf_counter() - started
            identifier = uuid4().hex
            result = StudyResult(identifier, datetime.now().astimezone().strftime("%d.%m.%Y %H:%M"),
                                 elapsed, mode, provider, model, [doc.name for doc in documents], summary)
            st.session_state.history.append(result)
            st.session_state.active = identifier
            st.success("Конспект готов.")
        finally:
            progress.empty()
    if result := current_result():
        st.divider()
        if not documents or result.names != [doc.name for doc in documents]:
            st.caption("Результат из истории конспектов.")
        show_summary(result)


def require_result():
    result = current_result()
    if result is None:
        st.info("Сначала сформируйте конспект.")
        st.button("К созданию конспекта", on_click=navigate, args=(PAGES[1],))
    return result


def terms_page():
    st.title("Ключевые термины")
    if result := require_result():
        result_header(result)
        query = st.text_input("Поиск по термину и определению").strip().casefold()
        terms = [term for term in result.summary.terms if query in f"{term.name} {term.definition}".casefold()]
        if not terms:
            st.info("По запросу ничего не найдено." if query else "В материале не выделены определения.")
        for term in terms:
            with st.container(border=True):
                st.subheader(literal(term.name))
                st.text(term.definition)
                st.caption(literal(term.source))


def quiz_page():
    st.title("Самопроверка")
    result = require_result()
    if result is None:
        return
    result_header(result)
    count = st.slider("Количество вопросов", 5, 20, 5)
    consent = result.provider != "OpenAI" or st.checkbox(
        "Разрешаю отправить выдержки из конспекта в OpenAI для создания теста.",
        key="quiz_consent",
    )
    if st.button("Создать тест", type="primary", disabled=not consent):
        try:
            with st.spinner("Подготовка вопросов"):
                ai = None if result.provider == DEMO else ai_for(result.provider, result.model)
                quiz = generate_quiz(result.summary, count, ai)
        except AIError as exc:
            st.error(str(exc))
        else:
            st.session_state.attempt += 1
            st.session_state.quiz = quiz
            st.session_state.quiz_result = result.identifier
            st.session_state.answers = None
    if st.session_state.get("quiz_result") == result.identifier:
        render_quiz(st.session_state.quiz)


def render_quiz(quiz: Quiz):
    attempt = st.session_state.attempt
    answers = st.session_state.answers
    if answers is None:
        with st.form(f"quiz_{attempt}"):
            selected = []
            for index, question in enumerate(quiz.questions, 1):
                selected.append(st.radio(f"{index}. {literal(question.prompt)}", range(4), index=None,
                                         format_func=lambda option, q=question: literal(q.options[option]),
                                         key=f"q_{attempt}_{index}"))
            submitted = st.form_submit_button("Завершить тест", type="primary")
        if submitted:
            if any(answer is None for answer in selected):
                st.warning("Ответьте на каждый вопрос.")
            else:
                st.session_state.answers = selected
                st.rerun()
        return
    marks = score_quiz(quiz, answers)
    st.metric("Результат", f"{sum(marks)} / {len(marks)}", f"{sum(marks) / len(marks):.0%}")
    for index, (question, answer, correct) in enumerate(zip(quiz.questions, answers, marks, strict=True), 1):
        with st.expander(f"{index}. {'Верно' if correct else 'Ошибка'} · {literal(question.prompt)}", expanded=not correct):
            st.text(f"Ваш ответ: {question.options[answer]}")
            st.text(f"Правильный ответ: {question.options[question.correct]}")
            st.text(question.explanation)
            st.caption(literal(question.source))
    if st.button("Пройти ещё раз"):
        st.session_state.attempt += 1
        st.session_state.answers = None
        st.rerun()


def choose_result(identifier):
    st.session_state.active = identifier
    navigate(PAGES[1])


def history_page():
    st.title("История конспектов")
    st.caption("Конспекты сохраняются в этом браузере на этом устройстве.")
    if not st.session_state.history:
        st.info("Готовых конспектов пока нет.")
    for row in reversed(st.session_state.history):
        with st.container(border=True):
            st.subheader(literal(row.summary.title))
            st.caption(f"{row.created} · {row.provider} · {row.mode} · {row.seconds:.1f} с")
            for name in row.names:
                st.text(name)
            st.button("Открыть конспект", key=f"open_{row.identifier}",
                      on_click=choose_result, args=(row.identifier,))


def settings_page():
    st.title("Настройки")
    providers = (DEMO, "OpenAI", "Ollama")
    provider = st.selectbox("Способ обработки", providers, index=providers.index(st.session_state.provider),
                            key="provider_setting")
    st.session_state.provider = provider
    if provider != DEMO:
        saved = st.session_state.models[provider]
        model = st.text_input("Модель", value=saved, key=f"model_{provider}").strip()
        st.session_state.models[provider] = model
    if provider == "OpenAI":
        st.caption("Ключ задан в окружении." if os.getenv("OPENAI_API_KEY") else "Добавьте OPENAI_API_KEY в .env.")
    if provider == "Ollama":
        st.caption("Запустите локальный сервер Ollama и установите модель через ollama pull.")
    st.subheader("Оформление")
    st.write("Тема меняется в меню ⋮ → Settings → Choose app theme. Доступны светлая и тёмная темы.")


def about_page():
    st.title("О проекте")
    st.caption("Университет ИТМО · 2026")
    st.write("StudyAI помогает студентам превращать учебные документы в конспекты и проверять понимание материала.")
    with st.container(border=True):
        st.subheader("Авторы")
        st.write("Остапчук Александр Антонович")
        st.caption("Интерфейс, обработка документов и экспорт")
        st.write("Пулатов Азизмурод Зокиржон Угли")
        st.caption("Интеграция моделей, конспекты и самопроверка")
        st.write("Совместно: тестирование, оценка качества, документация и защита.")
    st.subheader("Технологии")
    st.write("Python, Streamlit, PyMuPDF, python-docx, OpenAI, Ollama и pytest.")


initialize()
st.markdown(f"<style>{(ROOT / 'assets/style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
with st.sidebar:
    st.header("StudyAI")
    st.caption("Учебные материалы и конспекты")
    selected = st.radio("Раздел", PAGES, key="nav", label_visibility="collapsed")
    st.divider()
    st.caption(f"Обработка · {st.session_state.provider}")
views = (home, create_page, terms_page, quiz_page, history_page, settings_page, about_page)
views[PAGES.index(selected)]()
sync_browser_history()
