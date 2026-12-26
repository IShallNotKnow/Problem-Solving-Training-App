import json

import pytest
from pydantic import ValidationError

from models import GeneratedQuestion, Question

FRQ = {
    "question_id": "q1",
    "question_type": "FRQ",
    "topic_difficulties": {"Motion": 800},
    "prompt": "Find the acceleration for 6 N acting on 2 kg. Include units.",
    "correct_answer": "3 m/s²",
    "explanation": "Divide net force by mass.",
}
R1 = {
    "id": "R1",
    "category": "conceptual",
    "misconception": "Treats force as acceleration regardless of mass",
    "deduction": 60,
}
R2 = {
    "id": "R2",
    "category": "procedural",
    "misconception": "States F=ma but solves for a as m/F",
    "deduction": 45,
}


def test_alternative_deductions_round_trip_without_rescaling():
    question = GeneratedQuestion(**FRQ, rubric_points=[R1, R2])
    stored = Question.model_validate_json(question.model_dump_json())
    assert json.loads(json.dumps(stored.rubric_points)) == [R1, R2]


@pytest.mark.parametrize(
    "change",
    [
        {"id": "R1"},
        {"id": "other"},
        {"category": "other"},
        {"misconception": " "},
        {"misconception": R1["misconception"].upper()},
        {"deduction": 0},
        {"deduction": 101},
        {"deduction": 1.5},
        {"deduction": True},
        {"deduction": "50"},
        {"extra": True},
    ],
)
def test_invalid_deductions_are_rejected(change):
    with pytest.raises(ValidationError):
        GeneratedQuestion(**FRQ, rubric_points=[R1, R2 | change])


@pytest.mark.parametrize("points", [None, [], [R1], [R1, R2] * 3, ["Divide force by mass"]])
def test_generated_frq_requires_structured_rubric(points):
    with pytest.raises(ValidationError):
        GeneratedQuestion(**FRQ, rubric_points=points)


def test_legacy_storage_and_mcq_contract():
    assert Question(**FRQ, rubric_points=["Use F=ma"]).rubric_points == ["Use F=ma"]
    mcq = {**FRQ, "question_type": "MCQ", "choices": ["3", "4", "5"], "correct_choice_index": 0}
    assert GeneratedQuestion(**mcq, rubric_points=None).rubric_points is None
    with pytest.raises(ValidationError):
        GeneratedQuestion(**mcq, rubric_points=[R1, R2])
