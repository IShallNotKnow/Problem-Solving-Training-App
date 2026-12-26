import asyncio
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

import generator
from models import Question, QuestionValidationResult, SessionState
from processing import QuestionGenerator


def question(index, kind):
    return Question(
        question_id=f"q{index}",
        question_type=kind,
        prompt=f"Question {index}",
        correct_answer="A",
        explanation="Reason",
        topic_difficulties={"Motion": 800},
        choices=["A", "B", "C"] if kind == "MCQ" else None,
        correct_choice_index=0 if kind == "MCQ" else None,
        rubric_points=[
            {
                "id": "R1",
                "misconception": "Uses speed as acceleration",
                "category": "conceptual",
                "deduction": 50,
            },
            {
                "id": "R2",
                "misconception": "Omits required units",
                "category": "omission",
                "deduction": 5,
            },
        ]
        if kind == "FRQ"
        else None,
    )


@pytest.mark.parametrize("review_types", [[], ["MCQ", "MCQ", "FRQ"]])
def test_worker_reserves_reviews_before_generation(monkeypatch, review_types):
    reviews = [question(i, kind) for i, kind in enumerate(review_types)]
    for review in reviews:
        review.id = uuid4()
    store = AsyncMock()
    state = SessionState(session_id=uuid4(), study_set_id=uuid4(), label="Motion")
    store.get.return_value = state
    store.get_upload_context.return_value = {
        "generation_input_id": str(uuid4()),
        "content": "Motion",
    }
    store.get_relevant_profile.return_value = None
    store.get_recent_misconceptions.return_value = None
    store.select_questions_for_resurfacing.return_value = reviews
    ids = [uuid4() for _ in range(20 - len(reviews))]
    store.upsert_questions_to_study_set.return_value = ids
    monkeypatch.setattr(generator, "_build_user_client", AsyncMock())
    monkeypatch.setattr(generator, "SessionStore", lambda db: store)
    worker = QuestionGenerator.__new__(QuestionGenerator)
    worker.client = MagicMock()
    worker.question_validator = AsyncMock()
    requests = []

    async def produce(**kwargs):
        store.select_questions_for_resurfacing.assert_awaited_once()
        requests.append(kwargs["messages"][1]["content"][-1]["text"])
        kinds = ["MCQ"] * 10 + ["FRQ"] * (8 if reviews else 10)
        if len(requests) > 1:
            yield question(25, "FRQ")
            return
        for i, kind in enumerate(kinds):
            yield question(i, kind)

    async def approve(questions, content, images):
        return [
            QuestionValidationResult(question_id=q.question_id, approved=True) for q in questions
        ]

    worker.client.chat.completions.create_iterable = produce
    worker.question_validator.validate_questions.side_effect = approve
    storage = AsyncMock()
    storage.list_images.return_value = []
    ctx = {
        "http": None,
        "storage_manager": storage,
        "question_generator": worker,
        "valkey": AsyncMock(),
    }
    result = asyncio.run(
        generator.generate_questions_task(
            ctx, str(state.session_id), {"jwt": "test", "user_id": str(uuid4())}
        )
    )
    assert result["status"] == "generated"
    questions = result["questions"]
    assert len({q["question_id"] for q in questions}) == len(questions) == 20
    assert sum(q["question_type"] == "MCQ" for q in questions) == 10
    assert ctx["valkey"].publish.await_count == len(ids)
    saved = store.populate_session_questions.await_args.kwargs["question_uuids"]
    if reviews:
        assert "8 MCQ and 9 FRQ" in requests[0]
        assert "0 MCQ and 1 FRQ" in requests[1]
        for position, review in zip([5, 10, 15], reviews):
            assert saved[position] == review.id
            assert questions[position]["question_id"] == review.question_id
    else:
        assert "10 MCQ and 10 FRQ" in requests[0]
        assert saved == ids
