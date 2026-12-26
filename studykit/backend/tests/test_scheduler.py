import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fsrs import Card, Rating, Scheduler, State

from models import QuestionResult, QuestionScheduling, SessionState
from scheduler import FSRS, answer_rating, restore_card, review_question
from session_store import SessionStore

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "score,rating",
    [
        (0, Rating.Again),
        (0.399, Rating.Again),
        (0.4, Rating.Hard),
        (0.699, Rating.Hard),
        (0.7, Rating.Good),
        (0.899, Rating.Good),
        (0.9, Rating.Easy),
        (1, Rating.Easy),
    ],
)
def test_frq_score_to_rating(score, rating):
    result = QuestionResult(
        question_id="q1", question_type="FRQ", score=score, correct=score >= 0.7, feedback=""
    )
    assert answer_rating(result) is rating


@pytest.mark.parametrize("correct,rating", [(True, Rating.Good), (False, Rating.Again)])
def test_mcq_rating_preserves_binary_score(correct, rating):
    result = QuestionResult(
        question_id="q1", question_type="MCQ", score=float(correct), correct=correct, feedback=""
    )
    assert answer_rating(result) is rating
    assert result.model_dump()["score"] == float(correct)
    assert "question_type" not in result.model_dump()


def test_persisted_fields_reproduce_continuous_fsrs_reviews():
    reference = Scheduler(learning_steps=(), relearning_steps=(), enable_fuzzing=False)
    question_id, user_id = uuid4(), uuid4()
    expected = Card(card_id=question_id.int, due=NOW)
    saved = None
    for count, (days, score, rating) in enumerate(
        [
            (0, 0.8, Rating.Good),
            (3, 0.5, Rating.Hard),
            (10, 0, Rating.Again),
            (10, 1, Rating.Easy),
            (30, 0.8, Rating.Good),
        ],
        start=1,
    ):
        now = NOW + timedelta(days=days)
        expected, _ = reference.review_card(expected, rating, now)
        result = QuestionResult(
            question_id="q1", question_type="FRQ", score=score, correct=score >= 0.7, feedback=""
        )
        card = review_question(question_id, saved, result, now)
        assert card.state is State.Review and card.step is None
        assert card.stability == expected.stability > 0
        assert card.difficulty == expected.difficulty
        assert card.due == expected.due > now
        saved = QuestionScheduling(
            question_id=question_id,
            user_id=user_id,
            stability=card.stability,
            difficulty=card.difficulty,
            due_at=card.due,
            last_attempted_at=now,
            times_seen=count,
        )


def test_recall_at_stability_and_after():
    schedule = QuestionScheduling(
        user_id=uuid4(),
        question_id=uuid4(),
        stability=10,
        difficulty=5,
        last_attempted_at=NOW,
        times_seen=1,
    )
    card = restore_card(schedule.question_id, schedule)
    assert FSRS.get_card_retrievability(card, NOW) == 1
    assert FSRS.get_card_retrievability(card, NOW + timedelta(days=10)) == pytest.approx(0.9)
    assert FSRS.get_card_retrievability(card, NOW + timedelta(days=30)) < 0.9


def test_zero_stability_repaired_on_atomic_answer(caplog):
    db = MagicMock()
    db.rpc.return_value.execute = AsyncMock()
    schedule = QuestionScheduling(
        user_id=uuid4(),
        question_id=uuid4(),
        stability=0,
        difficulty=5,
        last_attempted_at=NOW,
        times_seen=1,
    )
    before = datetime.now(timezone.utc)
    asyncio.run(
        SessionStore(db).submit_answer_atomic(
            session_id=uuid4(),
            question_id=schedule.question_id,
            user_id=schedule.user_id,
            response_str="answer",
            question_result=QuestionResult(
                question_id="q1", score=0.5, correct=False, feedback="Partial"
            ),
            scheduling=schedule,
            next_position=1,
            updates=[],
            topic_stats={},
        )
    )
    name, payload = db.rpc.call_args.args
    assert name == "submit_answer"
    assert payload["p_stability"] > 0
    assert 1 <= payload["p_difficulty"] <= 10
    assert datetime.fromisoformat(payload["p_due_at"]) > before
    assert "invalid legacy schedule" in caplog.text


def test_due_candidates_use_user_specific_question_stability():
    db = MagicMock()
    user_id = uuid4()
    state = SessionState(session_id=uuid4(), study_set_id=uuid4(), label="Practice")
    now = datetime.now(timezone.utc)
    questions, schedules = [], []
    for i, stability in enumerate([10, 2, 1]):
        qid = str(uuid4())
        questions.append(
            dict(
                id=qid,
                question_id=f"q{i}",
                question_type="FRQ",
                topic_difficulties={"Motion": 800},
                prompt="Explain",
                correct_answer="Answer",
                explanation="Reason",
                rubric_points=["Point"],
            )
        )
        schedules.append(
            dict(
                user_id=str(user_id),
                question_id=qid,
                times_seen=1,
                difficulty=5,
                stability=stability,
                last_attempted_at=(now - timedelta(days=10)).isoformat(),
                due_at=(now + timedelta(days=1 if i == 2 else -1)).isoformat(),
            )
        )
    db.rpc.return_value.execute = AsyncMock(return_value=SimpleNamespace(data=questions))
    query = db.table.return_value.select.return_value
    query.eq.return_value.in_.return_value.execute = AsyncMock(
        return_value=SimpleNamespace(data=schedules[::-1])
    )
    result = asyncio.run(
        SessionStore(db).select_questions_for_resurfacing(
            user_id=user_id,
            study_set_id=state.study_set_id,
            new_topics={"Motion"},
            state=state,
            target=3,
        )
    )
    query.eq.assert_called_once_with("user_id", str(user_id))
    assert [question.question_id for question in result] == ["q1", "q0"]
