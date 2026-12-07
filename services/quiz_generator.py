import json
import random

from .ai_service import AIError, AIService
from .models import Question, Quiz, Summary


def generate_quiz(summary: Summary, count: int, ai: AIService | None) -> Quiz:
    if not 5 <= count <= 20:
        raise ValueError("Допустимо от 5 до 20 вопросов.")
    if ai is None:
        return demo_quiz(summary, count)
    evidence = []
    for item in summary.terms:
        evidence.append({"text": f"{item.name}: {item.definition}"[:420], "source": item.source})
    for item in [*summary.key_ideas, *summary.formulas, *summary.examples,
                 *(point for section in summary.sections for point in section.points)]:
        evidence.append({"text": item.text[:420], "source": item.source})
    unique = list({(item["text"], item["source"]): item for item in evidence}.values())
    material = []
    budget = 19_000
    for item in unique[:40]:
        size = len(json.dumps(item, ensure_ascii=False).encode("utf-8")) + 2
        if size <= budget:
            material.append(item)
            budget -= size
    result = ai.request(Quiz, f"Создай ровно {count} разных вопросов по материалу. Дай четыре разных варианта, "
                        "один верный индекс correct от 0 до 3 и краткое explanation. Копируй поле source дословно. "
                        "Отвлекающие варианты не выдавай за факты в объяснениях. "
                        "Если материала мало, вопросы всё равно должны проверять разные детали.",
                        material)
    refs = {item["source"] for item in material}
    if len(result.questions) != count or any(question.source not in refs for question in result.questions):
        raise AIError("Модель вернула неверное число вопросов или указала неизвестный источник.")
    return result


def demo_quiz(summary: Summary, count: int) -> Quiz:
    distinct = {term.definition.casefold(): term for term in summary.terms}
    terms = list(distinct.values())
    if len(terms) < count:
        raise AIError(f"Для демонстрационного теста нужны {count} разных определений вида «Термин: определение». "
                      "Загрузите учебный пример или уменьшите число вопросов.")
    rng = random.Random(18)
    questions = []
    for term in terms[:count]:
        choices = rng.sample([item.definition for item in terms if item != term], 3)
        choices.append(term.definition)
        rng.shuffle(choices)
        questions.append(Question(prompt=f"Как в материале объясняется понятие «{term.name}»?",
                                  options=choices, correct=choices.index(term.definition),
                                  explanation=f"В документе приведено определение: {term.definition}",
                                  source=term.source))
    return Quiz(questions=questions)


def score_quiz(quiz: Quiz, answers: list[int]) -> list[bool]:
    if len(answers) != len(quiz.questions) or any(type(index) is not int or index not in range(4) for index in answers):
        raise ValueError("Ответьте на все вопросы.")
    return [answer == question.correct for question, answer in zip(quiz.questions, answers, strict=True)]
