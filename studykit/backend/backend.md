# StudyKit Python backend

A learner uploads notes, waits for questions, then answers them one at a
time. A **study set** holds material and a reusable question pool. A
**session** tracks which questions to show, in what order, and where the
learner stopped. An upload creates a **generation input**; it does not start
question generation.

```text
New learner                              Returning learner
POST /sessions                           GET /sessions
  -> POST /study-set                       -> select a session
  -> POST /upload                                 |
  -> POST /generate (202: queued)                 |
  -> GET /stream (live previews)                  |
       -> job_complete                            |
              |                                   |
              +----------> GET /sessions/{session_id}
                            |
                            v
                  questions[current_position]
                    |                  |
                 POST /chat         POST /answer
                 stay here          feedback + topic updates
                                       |
                                 next question or done
```

Short paths above are relative to `/sessions/{session_id}`. After generation,
reload the session before answering. Live approvals preview new questions
only. The saved order includes reviews and determines which answer the API accepts.

## Where to start

- [main.py](main.py): FastAPI routes, authentication dependencies,
  ownership checks, rate limits, error handling, job submission and streaming.
- [models.py](models.py): Pydantic request and response types, question
  constraints, session state and AI tool schemas. `Question` includes answers
  and rubrics; `QuestionDTO` omits them. `Question.question_id` is the string
  clients submit; `Question.id` is the internal database UUID.
  `GeneratedQuestion` requires 2-5 FRQ failure modes with distinct IDs,
  categories and integer penalties (1-100 points each). IDs and failure
  descriptions must be unique; categories may repeat. Possible penalties
  need not sum to 100 because errors may be alternatives. MCQs use null.
  The FRQ judge receives the prompt, reference, unweighted rubric, topic
  names and submission, not learner statistics. It identifies evidenced
  violations by ID. Python subtracts each penalty once from 100 (floor zero),
  applies it to the named topics, and treats 85% as correct. Legacy string
  criteria split 100 points equally. No meaningful progress scores zero;
  incomplete work with valid reasoning remains eligible for partial credit.
  For independent errors outside the rubric, `other_findings` records the
  error, evidence, topics and severity. Python deducts 10 for a local slip,
  25 for a step needing rework or 50 for a flawed central premise, within
  the same 100-point budget. The error text is retained in `misconception`.
  A valid alternative method is not an error.
- [processing.py](processing.py): PDF extraction, image and text
  filtering, page ranking, question generation and review, grading and chat.
  AI calls here use this file's `MODEL`, not the separate constant in `main.py`.
- [scheduler.py](scheduler.py): `QuestionSchedule.build` requests ranked
  reviews from the session store, removes unusable and duplicate reviews,
  and supplies the remaining MCQ and FRQ counts. `interleave` spaces the
  reviews using the actual number of approved questions.
  `review_question` uses `fsrs==6.3.4` at 90% desired retention. The existing
  FRQ score thresholds map to Again, Hard, Good and Easy. Correct MCQs receive
  Good and incorrect MCQs receive Again without changing the binary grade.
  Learning and relearning
  steps and random interval fuzzing are disabled. After each answer, the card
  is in Review with no step, so no new database columns are required.
  `submit_answer` stores stability, difficulty and due time alongside the
  attempt count and last attempt timestamp. Existing due dates remain in effect
  until the next answer. Invalid legacy state (such as zero stability on a
  seen card) is logged and restarted on the next review.
  `get_resurfacing_candidates` filters by due time. The worker loads the
  learner's schedules in batches and ranks by topic overlap, lower FSRS
  recall probability, then lower mastery of the weakest topic. Recall is
  calculated on demand, not persisted. Enabling timed steps later would
  require persisting card state and step across reviews.
- [generator.py](generator.py): the ARQ worker. `generate_questions_task`
  verifies ownership, loads material and learner context, publishes approvals
  through Valkey, then saves and orders the questions.
- [difficulty_engine.py](difficulty_engine.py): `DifficultyController`
  updates each topic's skill rating (Elo), estimated probability of mastery
  (`p_known`), and attempt count. It appends the result to session history;
  the answer handler advances the position and requests persistence.

## Endpoint reference

All routes require an authenticated user. Routes with a session UUID check
ownership. Requests use JSON unless noted. Limits below are per client IP
per minute, as declared in `main.py`.

### Start or resume

- **`POST /sessions`** (`create_session`, 5/min). Send `{}` or
  `{"label":"Physics"}`. Returns **201** with a `SessionSummary` at position
  zero. The default label is `Untitled Session`.
- **`GET /sessions`** (`list_sessions`, 20/min). Returns session summaries
  ordered by most recent activity first.
- **`GET /sessions/{session_id}`** (`get_session`, 20/min). Returns
  `SessionStateDTO`: identifiers, label, current position, ordered questions,
  topic stats, answer history and chat history. When the position reaches the
  question count, there is no current question.

### Prepare material and generate questions

- **`POST /sessions/{session_id}/study-set`** (`create_study_set`, 5/min).
  Creates a study set for the session. Optional **query** parameter `label`
  defaults to `Untitled Study Set`. Returns **201** with `study_set_id`.
- **`POST /sessions/{session_id}/upload`** (`upload`, 3/min). Send multipart
  `file` (PDF up to 10 MiB), `raw_markdown`, or both. The handler filters
  images, prioritizes PDF text, combines it with supplied text and stores
  the input. `UploadResponse` includes `study_set_id`, `generation_input_id`,
  `content`, `raw_markdown` and `pdf_path`. Missing input or study set gives
  **400**, an oversized PDF **413**, and unusable extracted content **422**.
  `ImageFilter.semantic_filter` runs up to three batches of four candidates
  concurrently per upload. After preparation, each nonempty batch uses a
  cached tool schema sized to the surviving images. Temporary `img_N` keys
  map decisions back to original records before storage, regardless of
  response order. Empty batches make no model call.
- **`POST /sessions/{session_id}/generate`** (`generate`, 2/min). Send
  `{"label":"Practice"}`. Returns **202** with `job_id` and `status: pending`.
  An active job is reused. The worker reads stored content, images, topic
  profile and recent misconceptions; `GenerateRequest.raw_markdown` and
  `topic_profile` do not override those inputs. The route checks for a study
  set, but missing upload context can still fail later in the worker.
- **`GET /sessions/{session_id}/stream`** (`stream_questions`, no route-level
  limit declared). Opens a server-sent event stream (`text/event-stream`).
  It subscribes before replaying saved questions, filters duplicate live
  events, emits `question_approved` and idle `heartbeat` events, then closes
  on `job_complete`. The status in that last event determines the outcome.

Before generation the worker requests up to three reviews, using historical
study-set topics for relevance. Each review counts toward the session target
of 10 multiple-choice and 10 free-response questions. Two MCQ reviews and one
FRQ review leave 8 new MCQs and 9 new FRQs for `QuestionGenerator.generate_questions`.
It validates batches of five plus any remainder
and uses rejection feedback to request replacements, with up to three attempts.
The worker publishes new approvals before saving the final list. It spaces
reviews across the completed list (positions 6, 11 and 16 in a 20-question
session with three reviews, counting from one). Finalization resets the
position to zero, so early review answers are not supported.

- `generated`: both targets met.
- `failed_validation`: targets missed, but a nonempty approved subset can
  still be saved. Fetch the session to see what is available.
- `failed`: worker error, including zero approved questions. Do not assume
  streamed previews were saved.

### Practice and manage the session

- **`POST /sessions/{session_id}/answer`** (`submit_answer`, 45/min).
  Send `{"question_id":"Q7","choice_index":1}` for the second choice, or
  `{"question_id":"Q8","response":"My reasoning..."}` for free response.
  Multiple choice is graded locally; free response is graded against the
  rubric by the AI with scores calculated in Python. The handler checks that grading covers the question's
  topics, updates learner stats, advances once and calls `submit_answer_atomic`
  with the result, scheduling data, stats and next position. Returns feedback,
  score, affected topic stats, topic updates and any misconception. A valid
  repeat returns the previous result without advancing. Invalid answer format
  gives **400**, an unknown question **404**, and an unanswered question out
  of order **409**.
- **`POST /sessions/{session_id}/chat`** (`chat`, 45/min). Send a nonblank
  `user_message`. The assistant receives the current question, if any, and
  the last ten chat history entries. The handler saves the exchange and
  returns `reply` and unchanged `current_position`.
- **`POST /sessions/{session_id}/reset`** (`reset_session`, 2/min). Delegates
  reset to the session store, reloads the session and returns `SessionStateDTO`.
  Use the returned state rather than assuming which history was cleared.
- **`DELETE /sessions/{session_id}`** (`delete_session`, 50/min). Deletes the
  session row and returns **204** without a body. The route does not explicitly
  delete the study set or uploaded files.

For **429** responses, respect `Retry-After`. Database and storage outages
generally return **503**. After a **202**, check the stream for worker failures
rather than treating the HTTP response as completion.

## Agent handoff

Before finishing any task that accesses code, follow [AGENTS.md](AGENTS.md)
and append an entry to [changelog.md](changelog.md), including for read-only work.
