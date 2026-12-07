from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator
from .visuals import Visual

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Evidence(StrictModel):
    text: Text
    source: Text


class Section(StrictModel):
    title: Text
    points: list[Evidence] = Field(min_length=1, max_length=12)
    visual: Visual | None = None


class Term(StrictModel):
    name: Text
    definition: Text
    source: Text


class Summary(StrictModel):
    title: Text
    description: Text
    sections: list[Section] = Field(min_length=1, max_length=20)
    key_ideas: list[Evidence] = Field(min_length=1, max_length=25)
    terms: list[Term] = Field(max_length=30)
    formulas: list[Evidence] = Field(max_length=20)
    examples: list[Evidence] = Field(max_length=20)
    conclusions: list[Evidence] = Field(min_length=1, max_length=15)

    def verify_sources(self, allowed: set[str]) -> None:
        evidence = [point for section in self.sections for point in section.points]
        evidence.extend(self.key_ideas + self.formulas + self.examples + self.conclusions)
        evidence.extend(section.visual for section in self.sections if section.visual)
        if any(item.source not in allowed for item in [*evidence, *self.terms]):
            raise ValueError("Модель указала неизвестный источник.")


class Question(StrictModel):
    prompt: Text
    options: list[Text] = Field(min_length=4, max_length=4)
    correct: Literal[0, 1, 2, 3]
    explanation: Text
    source: Text

    @field_validator("correct", mode="before")
    @classmethod
    def validate_index(cls, value):
        if type(value) is not int:
            raise ValueError("Индекс правильного ответа должен быть целым числом.")
        return value

    @model_validator(mode="after")
    def validate_options(self):
        if len({option.casefold() for option in self.options}) != 4:
            raise ValueError("Нужны четыре разных ответа и один индекс правильного ответа.")
        return self


class Quiz(StrictModel):
    questions: list[Question] = Field(min_length=5, max_length=20)

    @model_validator(mode="after")
    def validate_questions(self):
        if len({question.prompt.casefold() for question in self.questions}) != len(self.questions):
            raise ValueError("Вопросы должны отличаться.")
        return self
