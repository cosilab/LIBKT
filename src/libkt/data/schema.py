"""
Data schemas for the Open-Ended Knowledge Tracing project.

All classes are plain dataclasses. ``Dataset.from_dict`` loads the normalized
JSON representation illustrated below. CodeWorkoutS19 semantic data is
normalized by the loader before these classes are constructed; executable
outcomes can be retained separately as ``testcase_rubric_scores``.

Expected JSON layout
--------------------
::

    {
      "skills": [
        {
          "id": 0,
          "name": "Recursion",
          "description": "Write recursive functions",
          "prerequisites": []
        }
      ],
      "questions": [
        {
          "id": "q_01",
          "content": "Write a recursive factorial function.",
          "skill_ids": [
            0
          ],
          "rubrics": [
            {
              "id": "r_01_1",
              "description": "Base case is correct",
              "skill_ids": [
                0
              ],
              "max_score": 1.0,
              "rubric_type": "semantic"
            }
          ]
        }
      ],
      "students": [
        {
          "student_id": "stu_001",
          "time_steps": [
            {
              "t": 0,
              "responses": [
                {
                  "question_id": "q_01",
                  "answer_text": "def factorial(n): return 1 if n == 0 else n * factorial(n - 1)",
                  "rubric_scores": [
                    1
                  ]
                }
              ]
            }
          ]
        }
      ]
    }
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Skill
# ---------------------------------------------------------------------------


@dataclass
class Skill:
    """Represents a single latent skill node *S^n* in the DBN.

    Attributes:
        id:             Integer index ``n`` in ``0 … N-1``.
        name:           Human-readable short name.
        description:    Natural-language description (fed to the LLM for
                        embedding-based Q-matrix construction).
        prerequisites:  List of skill indices that are prerequisites of this
                        skill (used for the transition model).
    """

    id: int
    name: str
    description: str = ""
    prerequisites: List[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Rubric
# ---------------------------------------------------------------------------


@dataclass
class Rubric:
    """A single rubric criterion *r* associated with a question.

    Attributes:
        id:              Unique string identifier.
        description:     Natural-language description of the rubric criterion.
        skill_ids:       Skills assessed by this rubric (row of the Q-matrix).
        solution_index:  Optional index of the correct solution for this rubric
                         (used for semantic-aware training).
        criterion:       Optional string describing the rubric criterion
                         (e.g., "Criterion 1").
        max_score:       Maximum score for this rubric (default 1.0).
        rubric_type:     Target family. CodeWorkout executable testcase rubrics
                         use ``"testcase"``; all other rubrics use
                         ``"semantic"``.
        input:           Optional executable testcase input.
        expected:        Optional expected testcase output.
    """

    id: str
    description: str
    skill_ids: List[int] = field(default_factory=list)
    solution_index: int | None = None
    criterion: str | None = None
    max_score: float = 1.0
    rubric_type: str = "semantic"
    input: str | None = None
    expected: str | None = None


# ---------------------------------------------------------------------------
# Question
# ---------------------------------------------------------------------------


@dataclass
class Question:
    """A question *q_j* with its associated rubrics.

    Attributes:
        id:         Unique string identifier.
        content:    Full question text.
        skill_ids:  Global skills that this question assesses (union of
                    rubric-level skill_ids).
        rubrics:    Ordered list of :class:`Rubric` objects.
    """

    id: str
    content: str
    skill_ids: List[int] = field(default_factory=list)
    rubrics: List[Rubric] = field(default_factory=list)

    @property
    def num_rubrics(self) -> int:
        return len(self.rubrics)


# ---------------------------------------------------------------------------
# Student response (single question in a time step)
# ---------------------------------------------------------------------------


@dataclass
class Response:
    """A student's response to a single question at one time step.

    Attributes:
        question_id:    References :attr:`Question.id`.
        answer_text:    The student's free-form answer string ``a_{t,j}``.
        rubric_scores:  Normalised binary targets
                        ``[Y^1_{t,j}, …, Y^R_{t,j}]``. For CodeWorkoutS19 this
                        contains semantic scores and, when requested, the raw
                        ``testcase_rubric_scores`` appended by the loader.
        testcase_rubric_scores: Optional original binary testcase outcomes.
        testcase_score: Optional pass rate derived from
                        ``testcase_rubric_scores``. This is auxiliary metadata;
                        models use the individual testcase results when enabled.
        score:          Optional original overall correctness, used as LLMKT
                        history feedback when rubric scores are excluded.
    """

    question_id: str
    answer_text: str
    rubric_scores: List[int] = field(default_factory=list)
    solution_index: int | None = None
    testcase_rubric_scores: List[int] | None = None
    testcase_score: float | None = None
    score: float | None = None


# ---------------------------------------------------------------------------
# Time step
# ---------------------------------------------------------------------------


@dataclass
class TimeStep:
    """One discrete time step in a student's learning trajectory.

    Attributes:
        t:          0-indexed time step index.
        responses:  List of :class:`Response` objects (one per question
                    answered at this time step).
    """

    t: int
    responses: List[Response] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Student record
# ---------------------------------------------------------------------------


@dataclass
class StudentRecord:
    """Complete record for one student (learner).

    Attributes:
        student_id:   Unique string identifier.
        time_steps:   Ordered list of :class:`TimeStep` objects.
    """

    student_id: str
    time_steps: List[TimeStep] = field(default_factory=list)

    @property
    def num_time_steps(self) -> int:
        return len(self.time_steps)


# ---------------------------------------------------------------------------
# Top-level dataset container
# ---------------------------------------------------------------------------


@dataclass
class Dataset:
    """Top-level container that mirrors the JSON file.

    Attributes:
        skills:     List of :class:`Skill` definitions.
        questions:  List of :class:`Question` definitions.
        students:   List of :class:`StudentRecord` objects.
        original_question_ids:
                    Question order before optional loader-side filtering.
        original_question_num_rubrics:
                    Number of rubric rows per original question.
        removed_uninformative_question_ids:
                    Questions removed by ``load_dataset`` filtering.
    """

    name: str = field(default_factory=str)
    skills: List[Skill] = field(default_factory=list)
    questions: List[Question] = field(default_factory=list)
    students: List[StudentRecord] = field(default_factory=list)
    original_question_ids: List[str] = field(default_factory=list)
    original_question_num_rubrics: Dict[str, int] = field(default_factory=dict)
    removed_uninformative_question_ids: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Convenience look-ups
    # ------------------------------------------------------------------

    def question_by_id(self, qid: str) -> Optional[Question]:
        """Return the :class:`Question` with the given ``id``, or ``None``."""
        for q in self.questions:
            if q.id == qid:
                return q
        return None

    def skill_by_id(self, sid: int) -> Optional[Skill]:
        """Return the :class:`Skill` with the given integer ``id``, or ``None``."""
        for s in self.skills:
            if s.id == sid:
                return s
        return None

    def update_skill_graph(self, skill_graph: Dict[int, List[int]]) -> None:
        """Update the skill graph for all skills in the dataset."""
        for skill in self.skills:
            skill.prerequisites = skill_graph.get(skill.id, [])

    @property
    def num_skills(self) -> int:
        return len(self.skills)

    @property
    def num_questions(self) -> int:
        return len(self.questions)

    @property
    def num_rubrics(self) -> int:
        return sum(q.num_rubrics for q in self.questions)

    @property
    def num_students(self) -> int:
        return len(self.students)

    # ------------------------------------------------------------------
    # Deserialisation
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, name: str, d: Dict[str, Any]) -> Dataset:
        """Construct a :class:`Dataset` from a raw dictionary (parsed JSON).

        This mirrors the JSON layout documented at the top of this module.
        """
        skills = [Skill(**s) for s in d.get("skills", [])]

        questions: List[Question] = []
        for qd in d.get("questions", []):
            qd = dict(qd)  # shallow copy to avoid mutating input
            rubrics = [Rubric(**r) for r in qd.pop("rubrics", [])]
            questions.append(Question(**qd, rubrics=rubrics))

        students: List[StudentRecord] = []
        for sd in d.get("students", []):
            time_steps: List[TimeStep] = []
            for ts in sd.get("time_steps", []):
                responses = [Response(**r) for r in ts.get("responses", [])]
                time_steps.append(TimeStep(t=ts["t"], responses=responses))
            students.append(
                StudentRecord(student_id=sd["student_id"], time_steps=time_steps)
            )

        return cls(
            name=name,
            skills=skills,
            questions=questions,
            students=students,
            original_question_ids=[q.id for q in questions],
            original_question_num_rubrics={q.id: q.num_rubrics for q in questions},
        )
