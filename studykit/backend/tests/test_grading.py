import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from models import Question, SessionState
from processing import AnswerValidator


@pytest.fixture
def question():
    return Question(
        question_id="q1", question_type="FRQ", prompt="Explain the motion.",
        topic_difficulties={"Motion": 800, "Forces": 900},
        correct_answer="Acceleration follows net force.", explanation="Newton's law",
        rubric_points=[
            dict(id="R1", category="conceptual", misconception="Confuses force and speed", deduction=60),
            dict(id="R2", category="omission", misconception="Omits direction", deduction=45),
        ],
    )


def judge(question, findings, classification="gradable", text="Speed equals force.", other=()):
    data = dict(classification=classification, findings=findings, other_findings=other, feedback="Check the units.")
    call = SimpleNamespace(type="function_call", name="submit_grading", arguments=json.dumps(data))
    create = AsyncMock(return_value=SimpleNamespace(output=[call]))
    validator = AnswerValidator(SimpleNamespace(responses=SimpleNamespace(create=create)))
    response = {"question_id": question.question_id, "response": text}
    state = SessionState(session_id=uuid4(), label="Private learner history")
    result = asyncio.run(validator.validate_answer(response, question, state))
    return result.results[0], create


ERROR = dict(rubric_id="R1", topics=["Motion", "Forces"], evidence="Speed equals force.")
OMISSION = dict(rubric_id="R2", topics=["Motion"], evidence="Missing direction.")
OTHER = dict(error="Uses the wrong time interval", severity="moderate",
             topics=["Motion"], evidence="Uses 5 seconds for the 2-second interval.")


@pytest.mark.parametrize("severity,score", [("minor", 0.9), ("moderate", 0.75), ("major", 0.5)])
def test_unlisted_error_by_severity(question, severity, score):
    result, _ = judge(question, [], other=[OTHER | {"severity": severity}])
    assert result.score == score
    assert [topic.score for topic in result.topic_results] == [score, 1]
    assert result.misconception == result.topic_results[0].misconception == OTHER["error"]
    assert result.topic_results[1].misconception is None
    assert result.topic_results[0].feedback == OTHER["evidence"]


@pytest.mark.parametrize("severity,expected", [("moderate", 0.15), ("major", 0)])
def test_unlisted_error_shares_budget_with_rubric(question, severity, expected):
    result, _ = judge(question, [ERROR], other=[OTHER | {"severity": severity}])
    assert result.score == expected
    assert [topic.score for topic in result.topic_results] == [expected, 0.4]


@pytest.mark.parametrize("other", [
    [OTHER, OTHER | {"evidence": "Repeats the same timing mistake."}],
    [OTHER | {"error": "  confuses FORCE and speed "}],
    [OTHER | {"evidence": ERROR["evidence"]}],
    [OTHER | {"severity": "critical"}],
    [OTHER | {"deduction": 5}],
    [OTHER | {"topics": ["Unknown"]}],
])
def test_rejects_invalid_or_overlapping_other_errors(question, other):
    with pytest.raises(RuntimeError):
        judge(question, [ERROR], other=other)


def test_one_deduction_across_topics_and_no_learner_context(question):
    result, create = judge(question, [ERROR])
    assert result.score == 0.4
    assert [topic.score for topic in result.topic_results] == [0.4, 0.4]
    assert result.misconception == "Confuses force and speed"
    request = create.await_args.kwargs
    payload = json.loads(request["input"][1]["content"])
    assert set(payload) == {"prompt", "reference_answer", "rubric", "topics", "submission"}
    assert "deduction" not in payload["rubric"][0]
    tool = request["tools"][0]
    assert tool["strict"] and tool["name"] == request["tool_choice"]["name"]
    assert "score" not in tool["parameters"]["properties"]


def test_independent_deductions_capped_and_separate_by_topic(question):
    result, _ = judge(question, [ERROR, OMISSION])
    assert result.score == 0
    assert [topic.score for topic in result.topic_results] == [0, 0.4]


def test_incomplete_irrelevant_blank_and_full_credit(question):
    assert judge(question, [OMISSION])[0].score == 0.55
    assert judge(question, [], "incorrect")[0].score == 0
    result, create = judge(question, [], text=" ")
    assert result.score == 0
    create.assert_not_awaited()
    assert judge(question, [])[0].score == 1


@pytest.mark.parametrize("findings", [
    [ERROR, ERROR], [ERROR | {"rubric_id": "R3"}], [ERROR | {"topics": ["Other"]}],
    [ERROR | {"evidence": " "}], [ERROR | {"deduction": 20}],
])
def test_malformed_judgments_are_not_grades(question, findings):
    with pytest.raises(RuntimeError):
        judge(question, findings)


def test_legacy_criteria(question):
    question.rubric_points = ["Explain acceleration", "Explain direction"]
    assert judge(question, [OMISSION])[0].score == 0.5


def test_rejects_double_counting_and_contradictory_zero(question):
    with pytest.raises(RuntimeError, match="Repeated evidence"):
        judge(question, [ERROR, OMISSION | {"evidence": "speed EQUALS force."}])
    with pytest.raises(RuntimeError, match="Automatic zero"):
        judge(question, [ERROR], "incorrect")


def test_missing_submission_is_not_a_blank_attempt(question):
    with pytest.raises(ValueError, match="must be text"):
        judge(question, [], text=None)
