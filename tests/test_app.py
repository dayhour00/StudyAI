from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_demo_user_flow():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py")).run()
    assert not app.exception
    app.radio(key="nav").set_value("Создание конспекта").run()
    app.file_uploader[0].set_value([("lecture.txt", "Учебный текст".encode(), "text/plain")]).run()
    assert any(item.value == "lecture.txt" for item in app.text)
    app.checkbox[0].check().run()
    app.button[0].click().run()
    assert not app.exception
    assert any("Конспект готов" in item.value for item in app.success)
    assert len(app.get("download_button")) == 1
    app.radio(key="nav").set_value("Ключевые термины").run()
    assert any("Алгоритм" in item.value for item in app.subheader)
    app.radio(key="nav").set_value("Самопроверка").run()
    app.button[0].click().run()
    assert not app.exception
    assert not app.metric
    assert not app.expander
    for question in list(app.radio)[1:]:
        question.set_value(0)
    app.button[1].click().run()
    assert not app.exception
    assert app.metric[0].label == "Результат"
    app.radio(key="nav").set_value("История текущей сессии").run()
    assert any("Открыть конспект" == button.label for button in app.button)
    app.radio(key="nav").set_value("Настройки").run()
    assert not app.exception
    app.radio(key="nav").set_value("О проекте").run()
    assert not app.exception
