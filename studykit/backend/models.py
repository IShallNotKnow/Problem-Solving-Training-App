from datetime import datetime
from enum import Enum
from functools import lru_cache
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator
from typing_extensions import TypedDict

from response_helpers import _normalize_topic_key

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class CreateSessionRequest(BaseModel):
    label: str | None = None


class GenerationStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    GENERATED = "generated"
    FAILED_VALIDATION = "failed_validation"


class RubricPoint(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")

    id: Annotated[str, Field(pattern=r"^R[1-5]$")]
    misconception: Annotated[str, Field(pattern=r"\S")]
    category: Literal["conceptual", "procedural", "execution", "omission"]
    deduction: Annotated[int, Field(strict=True, ge=1, le=100)]


Rubric = Annotated[list[RubricPoint], Field(min_length=2, max_length=5)]
RUBRIC_DESCRIPTION = (
    "MCQ: null. FRQ: 2-5 distinct, observable failure modes with unique IDs R1-R5. "
    "Each deduction is an independent integer penalty from 1 to 100, not a credit weight. "
    "The maximum loss per answer is 100. Do not normalize alternative penalties to sum to 100."
)


class Question(BaseModel):
    id: UUID | None = None  # internal db uuid, null when model-generated
    question_id: str  # model-generated, unique within study_set + generation_input
    study_set_id: UUID | None = None  # which study set owns this question
    generation_input_id: UUID | None = None  # which generation run produced this question
    question_type: Literal["MCQ", "FRQ"]
    topic_difficulties: dict[str, int]
    prompt: str
    correct_answer: str
    explanation: str
    choices: list[str] | None = None
    correct_choice_index: int | None = None
    # Previously stored questions can still contain a list of positive criteria.
    rubric_points: Rubric | list[str] | None = None
    # position and scheduling state removed — now in session_questions and question_scheduling

    @property
    def topics(self) -> list[str]:
        return list(self.topic_difficulties.keys())

    @property
    def difficulty(self) -> float:
        return sum(self.topic_difficulties.values()) / len(self.topic_difficulties)

    @model_validator(mode="after")
    def validate_question_type(self) -> "Question":
        if not self.topic_difficulties:
            raise ValueError(f"{self.question_id}: topic_difficulties must not be empty")
        for topic, difficulty in self.topic_difficulties.items():
            if not (300 <= difficulty <= 3000):
                raise ValueError(
                    f"{self.question_id}: difficulty for topic '{topic}' must be between 300 and 3000"
                )
        if self.question_type == "MCQ":
            if self.rubric_points is not None:
                raise ValueError(f"{self.question_id}: MCQ requires null rubric_points")
            if not self.choices or len(self.choices) < 3:
                raise ValueError(f"{self.question_id}: MCQ requires >=3 choices")
            if self.correct_choice_index is None or not (
                0 <= self.correct_choice_index < len(self.choices)
            ):
                raise ValueError(f"{self.question_id}: invalid correct_choice_index")
        elif self.question_type == "FRQ":
            if not self.rubric_points:
                raise ValueError(f"{self.question_id}: FRQ requires rubric_points")
            ids = set()
            errors = set()
            for point in self.rubric_points:
                if isinstance(point, str):
                    continue
                error = " ".join(point["misconception"].casefold().split())
                if point["id"] in ids or error in errors:
                    raise ValueError("Rubric IDs and failure modes must be distinct")
                ids.add(point["id"])
                errors.add(error)
            if self.choices:
                raise ValueError(f"{self.question_id}: FRQ should not have choices")
        return self

    @field_validator("topic_difficulties", mode="before")
    @classmethod
    def normalize_topic_keys(cls, v):
        if isinstance(v, dict):
            return {_normalize_topic_key(k): val for k, val in v.items()}
        return v


class GeneratedQuestion(Question):
    rubric_points: Rubric | None = Field(description=RUBRIC_DESCRIPTION)


class QuestionBatch(BaseModel):
    questions: list[GeneratedQuestion]


class SessionQuestion(BaseModel):
    """Join table row — the scheduler's selection for one session."""

    id: UUID
    session_id: UUID
    question_id: UUID  # references questions(id)
    position: int
    source: Literal["generated", "resurfaced"]
    status: Literal["unseen", "active", "mastered", "due"]
    question: Question | None = None  # populated when loaded with join


class QuestionScheduling(BaseModel):
    """FSRS state per user-question pair."""

    id: UUID | None = None
    user_id: UUID
    question_id: UUID
    due_at: datetime | None = None
    stability: float = 0.0
    difficulty: float = 0.3
    retrievability: float = 1.0
    times_seen: int = 0
    last_attempted_at: datetime | None = None


class TopicResult(BaseModel):
    topic: str
    score: float
    correct: bool
    feedback: str = ""
    confidence: float = 1.0
    adaptation_signal: float = 0.0
    misconception: str | None = None


class TopicUpdate(BaseModel):
    topic: str
    previous_elo: int
    new_elo: int
    elo_delta: float
    previous_p_known: float
    new_p_known: float
    reason: str = ""


class QuestionResult(BaseModel):
    question_id: str
    question_type: Literal["MCQ", "FRQ"] | None = Field(default=None, exclude=True)
    score: float
    correct: bool
    feedback: str
    topic_results: list[TopicResult] = Field(default_factory=list)
    misconception: str | None = None


class QuestionValidationResult(BaseModel):
    question_id: str
    approved: bool
    feedback: str = ""


class TopicStats(BaseModel):
    topic: str
    attempts: int = 0
    elo: int = 800
    p_known: float = 0.5


class TopicEvidence(BaseModel):
    topic: str
    expected_score: float
    actual_score: float
    elo_delta: float
    p_obs: float
    adaptation_signal: float
    misconception: str | None = None


class AnswerValidationResult(BaseModel):
    results: list[QuestionResult]


class GenerationResult(BaseModel):
    status: GenerationStatus
    questions: list[Question] = Field(default_factory=list)
    validation: list[QuestionValidationResult] = Field(default_factory=list)
    message: str = ""


class SessionState(BaseModel):
    session_id: UUID
    study_set_id: UUID | None = None  # which study set this session draws from
    label: str
    current_position: int = 0  # renamed from current_question_index — position in session_questions
    topic_stats: dict[str, TopicStats] = Field(default_factory=dict)
    questions: list[Question] = Field(default_factory=list)  # loaded via session_questions join
    history: list[QuestionResult] = Field(default_factory=list)
    chat_history: list[dict] = Field(default_factory=list)
    created_at: datetime | None = None

    @property
    def current_question(self) -> Question | None:
        if 0 <= self.current_position < len(self.questions):
            return self.questions[self.current_position]
        return None

    @property
    def questions_count(self) -> int:
        return len(self.questions)

    def advance(self) -> None:
        self.current_position += 1

    def get_topic_elo(self, topics: list[str]) -> dict:
        return {t: self.topic_stats[t].elo if t in self.topic_stats else 800 for t in topics}

    def topic_profile(self, min_attempts: int = 2) -> dict:
        strong, weak, unseen = [], [], []
        for topic, stats in self.topic_stats.items():
            if stats.attempts >= min_attempts:
                if stats.p_known >= 0.7:
                    strong.append(topic)
                else:
                    weak.append(topic)
            else:
                unseen.append(topic)
        return {"strong": strong, "weak": weak, "unseen": unseen}


class SessionContext(BaseModel):
    current_question: Question | None
    chat_history: list[dict]

    @classmethod
    def from_state(cls, state: SessionState) -> "SessionContext":
        return cls(
            current_question=state.current_question,
            chat_history=state.chat_history[-10:],
        )


class GenerateRequest(BaseModel):
    label: str
    raw_markdown: str = ""
    topic_profile: dict | None = None


class AnswerRequest(BaseModel):
    question_id: str
    response: str | None = None
    choice_index: int | None = None


class ChatRequest(BaseModel):
    user_message: str

    @field_validator("user_message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("user_message cannot be empty")
        return v


class AnswerResponse(BaseModel):
    feedback: str
    score: float
    topic_stats: dict[str, TopicStats]
    topic_updates: list[TopicUpdate]
    misconception: str | None = None


class ChatResponse(BaseModel):
    reply: str
    current_position: int  # renamed from current_question_index


class StudySetSummary(BaseModel):  # new — for listing study sets
    study_set_id: UUID
    label: str
    created_at: datetime | None = None
    question_count: int = 0
    generation_count: int = 0


class UploadResponse(BaseModel):
    study_set_id: UUID  # upload now returns study_set_id, not session_id
    generation_input_id: UUID
    content: str
    raw_markdown: str
    pdf_path: str


class SessionSummary(BaseModel):
    session_id: UUID
    study_set_id: UUID | None = None
    label: str
    current_position: int = 0  # renamed
    last_active_at: datetime | None = None
    created_at: datetime | None = None


class QuestionDTO(BaseModel):
    id: UUID | None = None  # internal uuid — needed for answer_attempts FK
    question_id: str
    question_type: Literal["MCQ", "FRQ"]
    prompt: str
    choices: list[str] | None = None
    topic_difficulties: dict[str, int]
    position: int = 0  # from session_questions.position
    status: str = "unseen"  # from session_questions.status


class GenerationResultDTO(BaseModel):
    status: GenerationStatus
    questions: list[QuestionDTO]
    validation: list[QuestionValidationResult]
    message: str = ""


class SessionStateDTO(BaseModel):
    session_id: UUID
    study_set_id: UUID | None = None
    label: str
    current_position: int = 0
    topic_stats: dict[str, TopicStats] = Field(default_factory=dict)
    questions: list[QuestionDTO] = Field(default_factory=list)
    history: list[QuestionResult] = Field(default_factory=list)
    chat_history: list[dict] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

QUESTION_GENERATION_TOOL = {
    "type": "function",
    "function": {
        "name": "generate_questions",
        "description": "Submit a batch of generated study questions with answers and grading rubrics.",
        "parameters": {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question_id": {
                                "type": "string",
                                "description": "Unique short id, e.g. 'q1', 'q2'.",
                            },
                            "question_type": {"type": "string", "enum": ["MCQ", "FRQ"]},
                            "topic_difficulties": {
                                "type": "object",
                                "description": (
                                    "Maps each tested topic to its target ELO difficulty "
                                    "(300=novice recall, 1650=intermediate application, "
                                    "3000=expert synthesis). Each key must exactly match "
                                    "an entry in the session's topic list. Synthesis "
                                    "questions must include one entry per combined topic."
                                ),
                                "additionalProperties": {
                                    "type": "integer",
                                    "minimum": 300,
                                    "maximum": 3000,
                                },
                                "minProperties": 1,
                            },
                            "prompt": {
                                "type": "string",
                                "description": "The question text shown to the student. "
                                "Use GitHub-flavoured markdown. Bold key terms, "
                                "use code blocks for identifiers, LaTeX for equations.",
                            },
                            "choices": {
                                "type": ["array", "null"],
                                "items": {"type": "string"},
                                "minItems": 3,
                                "maxItems": 5,
                                "description": (
                                    "MCQ only. 3-5 answer options, using GitHub-flavoured markdown. "
                                    "Bold key terms, use code blocks for identifiers, LaTeX for equations. "
                                    "No leading letters like 'A)'. Null for FRQ."
                                ),
                            },
                            "correct_choice_index": {
                                "type": ["integer", "null"],
                                "description": (
                                    "MCQ only. 0-based index into `choices` "
                                    "for the correct answer. Null for FRQ."
                                ),
                            },
                            "correct_answer": {
                                "type": "string",
                                "description": (
                                    "ALWAYS required — never omit this field. "
                                    "MCQ: copy the exact text of the correct choice from `choices` verbatim. "
                                    "FRQ: give a complete solution triggering no deductions. "
                                    "Use GitHub-flavoured markdown. Bold key terms, use code blocks for identifiers, LaTeX for equations."
                                ),
                            },
                            "rubric_points": {
                                "type": ["array", "null"],
                                "minItems": 2,
                                "maxItems": 5,
                                "items": TypeAdapter(RubricPoint).json_schema(),
                                "description": RUBRIC_DESCRIPTION,
                            },
                            "explanation": {
                                "type": "string",
                                "description": (
                                    "Required. 1-2 sentences shown to the student after "
                                    "grading explaining why the correct answer is right. "
                                    "For MCQ also explain why the distractors are wrong. "
                                    "For FRQ summarise the key insight a correct answer must show."
                                    "Detailed response using GitHub-flavoured markdown. "
                                    "Bold key terms, use code blocks for identifiers, LaTeX for equations."
                                ),
                            },
                        },
                        "required": [
                            "question_id",
                            "question_type",
                            "topic_difficulties",
                            "prompt",
                            "correct_answer",
                            "explanation",
                            "choices",
                            "correct_choice_index",
                            "rubric_points",
                        ],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["questions"],
            "additionalProperties": False,
        },
    },
}

QUESTION_VALIDATION_TOOL = {
    "type": "function",
    "function": {
        "name": "validate_questions",
        "strict": True,
        "description": "Review a batch of generated questions for correctness, difficulty accuracy, and quality.",
        "parameters": {
            "type": "object",
            "properties": {
                "reviews": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question_id": {"type": "string"},
                            "approved": {
                                "type": "boolean",
                                "description": (
                                    "True only if the question is correct, "
                                    "unambiguous, at its stated difficulty, "
                                    "and tests understanding rather than rote recall."
                                ),
                            },
                            "feedback": {
                                "type": ["string", "null"],
                                "description": (
                                    "Required if approved is false. "
                                    "Specific, actionable fix instructions. "
                                    "Null if approved."
                                ),
                            },
                        },
                        "required": ["question_id", "approved", "feedback"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["reviews"],
            "additionalProperties": False,
        },
    },
}


class FindingEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    evidence: str = Field(min_length=1)
    topics: list[str] = Field(min_length=1)


class RubricFinding(FindingEvidence):
    rubric_id: str


class OtherFinding(FindingEvidence):
    error: str = Field(min_length=1, description="Specific independent error not covered by any rubric ID.")
    severity: Literal["minor", "moderate", "major"]


class RubricJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    classification: Literal["gradable", "incorrect"]
    findings: list[RubricFinding]
    other_findings: list[OtherFinding]
    feedback: str = Field(min_length=1)


def build_answer_validation_tool(rubric_ids: list[str], topics: list[str]) -> dict:
    schema = RubricJudgment.model_json_schema()
    fields = schema["$defs"]["RubricFinding"]["properties"]
    fields["rubric_id"]["enum"] = rubric_ids
    for name in ("RubricFinding", "OtherFinding"):
        schema["$defs"][name]["properties"]["topics"]["items"]["enum"] = topics
    schema["properties"]["findings"]["maxItems"] = len(rubric_ids)
    return {
        "type": "function",
        "name": "submit_grading",
        "strict": True,
        "description": "Match rubric IDs first. Report only independent uncovered errors separately. Never assign points.",
        "parameters": schema,
    }


IMAGE_BATCH_SIZE = 4


@lru_cache(maxsize=IMAGE_BATCH_SIZE)
def build_image_filtering_tool(batch_size: int) -> dict:
    """Return a shared, read-only tool definition for this many prepared images."""
    if not 1 <= batch_size <= IMAGE_BATCH_SIZE:
        raise ValueError(f"Expected 1 to {IMAGE_BATCH_SIZE} images")
    aliases = [f"img_{i}" for i in range(batch_size)]
    decision = {
        "type": "object",
        "properties": {
            "keep": {
                "type": "boolean",
                "description": (
                    "True if the image contains academically meaningful "
                    "content. False if it is decorative or irrelevant."
                ),
            },
            "description": {
                "type": ["string", "null"],
                "description": "Describe the academic content concisely. Null if keep is false.",
            },
        },
        "required": ["keep", "description"],
        "additionalProperties": False,
    }
    return {
        "type": "function",
        "function": {
            "name": "filter_images",
            "strict": True,
            "description": "Semantically filter images based on their relation to a lecture PDF.",
            "parameters": {
                "type": "object",
                "properties": {alias: {"$ref": "#/$defs/decision"} for alias in aliases},
                "required": aliases,
                "additionalProperties": False,
                "$defs": {"decision": decision},
            },
        },
    }
