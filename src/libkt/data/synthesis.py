from __future__ import annotations

import random
import logging
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

# -- LIBKT modules --------------------------------------------------------
from libkt.data.schema import (
    Dataset,
    Skill,
    Rubric,
    Question,
    Response,
    TimeStep,
    StudentRecord,
)
from ..config import ExperimentConfig
from ..model import TransitionModel, EmissionModel
from ..utils import set_seed, project_root_from_config

logger = logging.getLogger(__name__)


def build_scenario(seed: int) -> Tuple[
    List[Skill],
    List[Question],
    Dict[int, List[int]],
    torch.Tensor,
    EmissionModel,
    Dict[str, List[int]],
]:
    """Define a small, fully-specified educational scenario.

    Scenario
    --------
    Three skills with a prerequisite chain::

        S0 (Variables)  →  S1 (Loops)  →  S2 (Functions)

    Ten open-ended questions with 23 rubrics in total. The first five are:

    * **Q1** — "Declare and use a variable" (tests S0)
        - R0: Correct declaration
        - R1: Correct initialisation
    * **Q2** — "Write a for-loop that sums …" (tests S0, S1)
        - R2: Loop syntax
        - R3: Iterator usage
        - R4: Accumulator update
    * **Q3** — "Write a function that …" (tests S1, S2)
        - R5: Function signature
        - R6: Return value
    * **Q4** — "Build a list of squares using a loop" (tests S0, S1)
        - R7: Variable initialisation
        - R8: Loop body logic
    * **Q5** — "Write a function with a loop to filter even numbers"
               (tests S0, S1, S2)
        - R9:  Function definition
        - R10: Loop structure
        - R11: Condition / variable usage

    Returns:
        skills, questions, prerequisite_map, q_matrix,
        emission_model, scoring_table
    """
    set_seed(seed)

    # ── Skills ───────────────────────────────────────────────────────────
    skills = [
        Skill(id=0, name="Variables", description="Variable declaration and usage"),
        Skill(id=1, name="Loops", description="Loop constructs (for / while)"),
        Skill(id=2, name="Functions", description="Function definition and calls"),
    ]
    prerequisite_map: Dict[int, List[int]] = {
        1: [0],  # Loops depends on Variables
        2: [1],  # Functions depends on Loops
    }
    N = len(skills)  # 3

    # ── Questions & rubrics ──────────────────────────────────────────────
    questions = [
        Question(
            id="q1",
            content="Declare and use a variable.",
            skill_ids=[0],
            rubrics=[
                Rubric(id="r0", description="Correct declaration", skill_ids=[0]),
                Rubric(id="r1", description="Correct initialisation", skill_ids=[0]),
            ],
        ),
        Question(
            id="q2",
            content="Write a for-loop to sum a list.",
            skill_ids=[0, 1],
            rubrics=[
                Rubric(id="r2", description="Loop syntax", skill_ids=[1]),
                Rubric(id="r3", description="Iterator usage", skill_ids=[0, 1]),
                Rubric(id="r4", description="Accumulator update", skill_ids=[0, 1]),
            ],
        ),
        Question(
            id="q3",
            content="Write a function that returns the max of two numbers.",
            skill_ids=[1, 2],
            rubrics=[
                Rubric(id="r5", description="Function signature", skill_ids=[2]),
                Rubric(id="r6", description="Return value", skill_ids=[1, 2]),
            ],
        ),
        Question(
            id="q4",
            content="Build a list of squares using a loop.",
            skill_ids=[0, 1],
            rubrics=[
                Rubric(id="r7", description="Variable initialisation", skill_ids=[0]),
                Rubric(id="r8", description="Loop body logic", skill_ids=[1]),
            ],
        ),
        Question(
            id="q5",
            content="Write a function with a loop to filter even numbers.",
            skill_ids=[0, 1, 2],
            rubrics=[
                Rubric(id="r9", description="Function definition", skill_ids=[2]),
                Rubric(id="r10", description="Loop structure", skill_ids=[1]),
                Rubric(
                    id="r11",
                    description="Condition / variable usage",
                    skill_ids=[0, 1],
                ),
            ],
        ),
        Question(
            id="q6",
            content="Use a variable inside a conditional statement.",
            skill_ids=[0],
            rubrics=[
                Rubric(id="r12", description="Variable declaration", skill_ids=[0]),
                Rubric(id="r13", description="Condition logic", skill_ids=[0]),
            ],
        ),
        Question(
            id="q7",
            content="Write a nested for-loop to print a matrix.",
            skill_ids=[0, 1],
            rubrics=[
                Rubric(id="r14", description="Outer loop", skill_ids=[1]),
                Rubric(id="r15", description="Inner loop / variable", skill_ids=[0, 1]),
            ],
        ),
        Question(
            id="q8",
            content="Write a recursive function that counts down.",
            skill_ids=[1, 2],
            rubrics=[
                Rubric(id="r16", description="Base case", skill_ids=[2]),
                Rubric(id="r17", description="Recursive call", skill_ids=[1, 2]),
                Rubric(id="r18", description="Return value", skill_ids=[2]),
            ],
        ),
        Question(
            id="q9",
            content="Write a function that swaps two variables.",
            skill_ids=[0, 2],
            rubrics=[
                Rubric(id="r19", description="Function definition", skill_ids=[2]),
                Rubric(id="r20", description="Variable swap logic", skill_ids=[0]),
            ],
        ),
        Question(
            id="q10",
            content="Accumulate values in a list using a loop and function.",
            skill_ids=[0, 1, 2],
            rubrics=[
                Rubric(
                    id="r21", description="Loop with accumulation", skill_ids=[0, 1]
                ),
                Rubric(id="r22", description="Function wrapping", skill_ids=[2]),
            ],
        ),
    ]
    R = sum(q.num_rubrics for q in questions)  # 23

    # ── Q-matrix (R×N) ──────────────────────────────────────────────────
    # Entry (r, n) = 1 if rubric r depends on skill n.
    q_matrix = torch.zeros(R, N)
    q_matrix[0, 0] = 1.0  # r0  ← S0
    q_matrix[1, 0] = 1.0  # r1  ← S0
    q_matrix[2, 1] = 1.0  # r2  ← S1
    q_matrix[3, 0] = 0.5  # r3  ← S0, S1
    q_matrix[3, 1] = 0.5
    q_matrix[4, 0] = 0.5  # r4  ← S0, S1
    q_matrix[4, 1] = 0.5
    q_matrix[5, 2] = 1.0  # r5  ← S2
    q_matrix[6, 1] = 0.5  # r6  ← S1, S2
    q_matrix[6, 2] = 0.5
    q_matrix[7, 0] = 1.0  # r7  ← S0
    q_matrix[8, 1] = 1.0  # r8  ← S1
    q_matrix[9, 2] = 1.0  # r9  ← S2
    q_matrix[10, 1] = 1.0  # r10 ← S1
    q_matrix[11, 0] = 0.5  # r11 ← S0, S1
    q_matrix[11, 1] = 0.5
    q_matrix[12, 0] = 1.0  # r12 ← S0
    q_matrix[13, 0] = 1.0  # r13 ← S0
    q_matrix[14, 1] = 1.0  # r14 ← S1
    q_matrix[15, 0] = 0.5  # r15 ← S0, S1
    q_matrix[15, 1] = 0.5
    q_matrix[16, 2] = 1.0  # r16 ← S2
    q_matrix[17, 1] = 0.5  # r17 ← S1, S2
    q_matrix[17, 2] = 0.5
    q_matrix[18, 2] = 1.0  # r18 ← S2
    q_matrix[19, 2] = 1.0  # r19 ← S2
    q_matrix[20, 0] = 1.0  # r20 ← S0
    q_matrix[21, 0] = 0.5  # r21 ← S0, S1
    q_matrix[21, 1] = 0.5
    q_matrix[22, 2] = 1.0  # r22 ← S2

    # ── Emission model (ground-truth 4PL IRT parameters) ────────────────
    # Sample a list of 'a' from Gamma(10, 0.1)
    # init_a = torch.distributions.Gamma(10, 10).sample((R,)).tolist()
    init_a = (torch.rand(R) * 2 + 0.5).tolist()

    # Sample a list of 'b' from Normal(0.0, 1.0)
    init_b = torch.distributions.Normal(0.0, 1.0).sample((R,)).tolist()

    # Sample lists of 'c' from beta(2, 40)
    # init_c = torch.distributions.Beta(2.0, 40.0).sample((R,)).tolist()
    init_c = (torch.sigmoid(torch.randn(R)) * 0.25).tolist()

    # Sample lists of 'd' from beta(2, 100)
    # init_d = torch.distributions.Beta(2.0, 100.0).sample((R,)).tolist()
    init_d = (torch.sigmoid(torch.randn(R)) * 0.1).tolist()

    emission = EmissionModel(
        num_skills=N,
        num_rubrics=R,
        qmatrix=q_matrix,
        init_a=init_a,  # discrimination
        init_b=init_b,  # difficulty
        init_c=torch.logit(torch.tensor(init_c)),  # guessing logits
        init_d=torch.logit(torch.tensor(init_d)),  # legacy slipping logits
    )

    # ── Predefined scoring table  P(Y | answer, question) ───────────────
    scoring_table: Dict[str, List[int]] = {
        # Q1 answers (2 rubrics)
        "x = 5": [1, 1],
        "x": [1, 0],
        "dunno": [0, 0],
        # Q2 answers (3 rubrics)
        "for i in range(n): s += a[i]": [1, 1, 1],
        "for i in range(n): pass": [1, 1, 0],
        "while True: break": [0, 0, 0],
        # Q3 answers (2 rubrics)
        "def f(a,b): return max(a,b)": [1, 1],
        "def f(a,b): pass": [1, 0],
        "max(a,b)": [0, 1],
        # Q4 answers (2 rubrics)
        "sq = []; for i in range(n): sq.append(i*i)": [1, 1],
        "lst = []; for i in range(n): lst.append(0)": [1, 0],
        "idk_q4": [0, 0],
        # Q5 answers (3 rubrics)
        "def evens(lst): return [x for x in lst if x%2==0]": [1, 1, 1],
        "def evens(lst): pass": [1, 0, 0],
        "for x in lst: if x%2==0: print(x)": [0, 1, 1],
        # Q6 answers (2 rubrics)
        "if x > 0: print(x)": [1, 1],
        "if: print": [0, 0],
        # Q7 answers (2 rubrics)
        "for i in range(n): for j in range(m): pass": [1, 1],
        "for i in range(n): pass_nested": [1, 0],
        # Q8 answers (3 rubrics)
        "def countdown(n): if n<=0: return; countdown(n-1)": [1, 1, 1],
        "def countdown(n): countdown(n-1)": [0, 1, 0],
        # Q9 answers (2 rubrics)
        "def swap(a,b): return b,a": [1, 1],
        "a,b = b,a": [0, 1],
        # Q10 answers (2 rubrics)
        "def acc(lst): r=[]; for x in lst: r.append(x); return r": [1, 1],
        "for x in lst: r.append(x)": [1, 0],
    }

    return (
        skills,
        questions,
        prerequisite_map,
        q_matrix,
        emission,
        scoring_table,
    )


# =========================================================================
# 2. SYNTHETIC DATA GENERATION
# =========================================================================


def sample_skill_trajectory(
    transition: TransitionModel,
    T: int,
    initial_probs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sample a T-step binary skill trajectory for one student.

    Parameters:
        transition:      Ground-truth transition model (can be per-student).
        T:               Number of time steps.
        initial_probs:   P(S_0^n = 1); defaults to 0.2 for every skill.

    Returns:
        ``(T, N)`` binary tensor of skill states.
    """
    N = transition.num_skills
    if initial_probs is None:
        initial_probs = torch.full((N,), 0.2)

    skills = torch.zeros(T, N, dtype=torch.long)

    # t = 0: sample from prior
    for n in range(N):
        skills[0, n] = int(torch.bernoulli(initial_probs[n]).item())

    # t >= 1: sample from transition model
    for t in range(1, T):
        for n in range(N):
            prereqs = transition.skill_graph.get(n, [])
            s_prev_n = skills[t - 1, n].item()

            learn = torch.sigmoid(transition.beta[n])
            forget = torch.sigmoid(transition.eta[n])
            if prereqs:
                previous = skills[t - 1, prereqs].float()
                gamma = torch.sigmoid(transition.gamma[str(n)])
                learn = learn * torch.prod(previous + (1.0 - previous) * gamma)
                forget = forget * torch.prod(previous * gamma + (1.0 - previous))
            p_one = ((1.0 - s_prev_n) * learn + s_prev_n * (1.0 - forget)).item()

            skills[t, n] = int(torch.bernoulli(torch.tensor(p_one)).item())

    return skills


def sample_rubric_scores(
    emission: EmissionModel,
    skills_t: torch.Tensor,
) -> torch.Tensor:
    """Sample binary rubric scores given skill states at one time step.

    Parameters:
        emission:  Ground-truth emission model.
        skills_t:  ``(N,)`` binary skill vector.

    Returns:
        ``(R,)`` binary tensor of rubric scores.
    """
    R = emission.num_rubrics
    scores = torch.zeros(R, dtype=torch.long)
    for r in range(R):
        p = emission.prob_correct(skills_t.float(), r).item()
        scores[r] = int(torch.bernoulli(torch.tensor(p)).item())
    return scores


def generate_students(
    emission: EmissionModel,
    questions: List[Question],
    prerequisite_map: Dict[int, List[int]],
    num_students: int = 50,
    T: int = 5,
    seed: int = 42,
) -> Tuple[List[StudentRecord], List[torch.Tensor], List[TransitionModel]]:
    """Generate a synthetic student population.

    Each student receives their own (β, η, γ) transition parameters
    sampled as Gaussian perturbations around the base transition model.
    At each time step a student answers **1–2 randomly chosen questions**
    from those not yet attempted.  **No question is retaken**.

    Parameters:
        emission:     Ground-truth emission model (shared).
        questions:    Available questions.
        prerequisite_map:  Mapping of skills to their prerequisites.
        num_students: How many students to generate.
        T:            Number of time steps per student.
        seed:         Random seed.

    Returns:
        student_records:          List of StudentRecord objects.
        true_skills:              List of (T, N) tensors.
        student_transitions:      List of per-student TransitionModel.
    """
    set_seed(seed)

    # Num of skills and rubrics (for convenience)
    N = emission.num_skills
    student_records: List[StudentRecord] = []
    true_skills: List[torch.Tensor] = []
    student_transitions: List[TransitionModel] = []

    # Build a global rubric offset map  question_id → start_rubric_idx
    rubric_offset: Dict[str, int] = {}
    idx = 0
    for q in questions:
        rubric_offset[q.id] = idx
        idx += q.num_rubrics

    for i in range(num_students):
        # ── Per-student transition parameters ────────────────────────────
        # Sample beta from Beta(3, 4), eta from Beta(2, 20), and gamma from Beta(4, 3) per prerequisite combo
        beta_i = torch.distributions.Beta(3.0, 4.0).sample((N,))
        eta_i = torch.distributions.Beta(2.0, 20.0).sample((N,))
        gamma_i: Dict[int, torch.Tensor] = {}
        for n in range(N):
            prereqs = prerequisite_map.get(n, [])
            if len(prereqs) > 0:
                gamma_i[n] = torch.distributions.Beta(4.0, 3.0).sample((len(prereqs),))

        # ── Transition model (base / ground-truth parameters) ────────────────
        stu_trans = TransitionModel(
            num_skills=N,
            skill_graph=prerequisite_map,
            init_beta=torch.logit(beta_i),
            init_eta=torch.logit(eta_i),
            init_gamma={n: torch.logit(value) for n, value in gamma_i.items()},
        )
        student_transitions.append(stu_trans)

        # Sample skill trajectory with this student's own transition model
        skills = sample_skill_trajectory(
            stu_trans, T, initial_probs=torch.full((N,), 0.2)
        )
        true_skills.append(skills)

        time_steps: List[TimeStep] = []
        remaining = list(range(len(questions)))  # indices of unanswered questions

        for t in range(T):
            responses: List[Response] = []

            if remaining:
                # Pick 1 or 2 random questions from the remaining pool
                num_q = min(random.choice([1, 2]), len(remaining))
                chosen = random.sample(remaining, num_q)
                for ci in chosen:
                    remaining.remove(ci)

                for qi in chosen:
                    q = questions[qi]
                    r_start = rubric_offset[q.id]

                    rubric_scores: List[int] = []
                    for r_idx in range(r_start, r_start + q.num_rubrics):
                        p = emission.prob_correct(skills[t].float(), r_idx).item()
                        score = int(torch.bernoulli(torch.tensor(p)).item())
                        rubric_scores.append(score)

                    responses.append(
                        Response(
                            question_id=q.id,
                            answer_text=f"answer_s{i}_t{t}_{q.id}",
                            rubric_scores=rubric_scores,
                        )
                    )

            time_steps.append(TimeStep(t=t, responses=responses))
        student_records.append(
            StudentRecord(student_id=f"stu_{i:03d}", time_steps=time_steps)
        )

    return student_records, true_skills, student_transitions


def prepare_synthesis_dataset(
    config: ExperimentConfig,
    config_path: Path | None = None,
) -> None:
    """Generate and persist the synthetic dataset for synthesis experiments."""

    project_root = project_root_from_config(config_path)

    if config.data.data_path:
        dataset_path = Path(config.data.data_path)
        if not dataset_path.is_absolute():
            dataset_path = project_root / dataset_path
    else:
        dataset_path = project_root / "data" / "synthesis" / "dataset.json"

    dataset_path.parent.mkdir(parents=True, exist_ok=True)

    skills, questions, prerequisite_map, q_matrix, emission, _ = build_scenario(
        seed=config.training.seed
    )

    for skill in skills:
        skill.prerequisites = prerequisite_map.get(skill.id, [])

    synthesis_time_steps = config.data.max_time_steps
    if synthesis_time_steps == -1:
        # In synthesis mode there is no raw trajectory to "not truncate", so use
        # a full positive horizon tied to the generated question pool.
        synthesis_time_steps = max(1, len(questions))
        logger.info(
            "max_time_steps=-1 for synthesis; using generated horizon T=%d.",
            synthesis_time_steps,
        )
    elif synthesis_time_steps <= 0:
        raise ValueError("config.data.max_time_steps must be a positive integer or -1.")

    student_records, _, _ = generate_students(
        emission=emission,
        questions=questions,
        prerequisite_map=prerequisite_map,
        T=synthesis_time_steps,
        seed=config.training.seed,
    )

    synthetic_dataset = Dataset(
        name=config.exp_name,
        skills=skills,
        questions=questions,
        students=student_records,
    )

    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(asdict(synthetic_dataset), f, indent=2)

    qmatrix_path = dataset_path.parent / "qmatrix.json"
    with open(qmatrix_path, "w", encoding="utf-8") as f:
        json.dump(q_matrix.tolist(), f, indent=2)

    # Synthesis runs should use the generated dataset and ground-truth Q-matrix.
    config.data.data_path = str(dataset_path)
    config.qmatrix.construction_method = "predefined"
    config.qmatrix.predefined_path = str(qmatrix_path)

    logger.info("Synthetic dataset generated at %s", dataset_path)
    logger.info("Synthetic Q-matrix generated at %s", qmatrix_path)
