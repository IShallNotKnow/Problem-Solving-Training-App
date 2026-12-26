from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from fsrs import Card, Rating, Scheduler, State

if TYPE_CHECKING:
    from models import Question, QuestionResult, QuestionScheduling, SessionState
    from session_store import SessionStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QuestionSchedule:
    reviews: tuple[Question, ...] = ()

    @classmethod
    async def build(
        cls, store: SessionStore, state: SessionState, profile: dict | None, user_id: UUID
    ) -> QuestionSchedule:
        if state.study_set_id is None:
            raise ValueError("Cannot schedule questions without a study set")
        candidates = await store.select_questions_for_resurfacing(
            user_id=user_id,
            study_set_id=state.study_set_id,
            new_topics=set((profile or {}).get("topic_elos", {})),
            state=state,
            target=3,
        )
        # Answers use public IDs, while persisted session positions use UUIDs.
        reviews: dict[str, Question] = {}
        for candidate in candidates:
            if candidate.id is None:
                logger.warning("Skipping review without UUID: %s", candidate.question_id)
                continue
            reviews.setdefault(candidate.question_id, candidate)
        return cls(tuple(reviews.values()))

    @property
    def generation_targets(self) -> tuple[int, int]:
        mcq = sum(q.question_type == "MCQ" for q in self.reviews)
        frq = sum(q.question_type == "FRQ" for q in self.reviews)
        return 10 - mcq, 10 - frq

    def interleave(
        self, question_ids: list[UUID], questions: list[Question]
    ) -> list[tuple[UUID, Question]]:
        ordered = list(zip(question_ids, questions, strict=True))
        # Use the actual approved count, including when validation fell short.
        total = len(ordered) + len(self.reviews)
        for i, review in enumerate(self.reviews, start=1):
            if review.id is None:
                raise ValueError(f"Review {review.question_id} has no UUID")
            position = i * total // (len(self.reviews) + 1)
            ordered.insert(position, (review.id, review))
        return ordered


# Sessions do not run timed learning steps. Every persisted card is in Review.
FSRS = Scheduler(
    desired_retention=0.9, learning_steps=(), relearning_steps=(), enable_fuzzing=False
)


def answer_rating(result: QuestionResult) -> Rating:
    if result.question_type == "MCQ":
        return Rating.Good if result.correct else Rating.Again
    score = result.score
    if score < 0.4:
        return Rating.Again
    if score < 0.7:
        return Rating.Hard
    if score < 0.9:
        return Rating.Good
    return Rating.Easy


def restore_card(question_id: UUID, scheduling: QuestionScheduling | None) -> Card:
    if not scheduling or scheduling.times_seen == 0:
        return Card(card_id=question_id.int)
    if (
        not math.isfinite(scheduling.stability)
        or scheduling.stability <= 0
        or not 1 <= scheduling.difficulty <= 10
        or scheduling.last_attempted_at is None
        or scheduling.last_attempted_at.utcoffset() is None
    ):
        logger.warning("Restarting invalid legacy schedule for question %s", question_id)
        return Card(card_id=question_id.int)
    return Card(
        card_id=question_id.int,
        state=State.Review,
        stability=scheduling.stability,
        difficulty=scheduling.difficulty,
        last_review=scheduling.last_attempted_at,
        due=scheduling.due_at,
    )


def review_question(
    question_id: UUID, scheduling: QuestionScheduling | None, result: QuestionResult, now: datetime
) -> Card:
    card, _ = FSRS.review_card(
        restore_card(question_id, scheduling), answer_rating(result), review_datetime=now
    )
    return card
