"""Offline predefined scoring contracts."""

import torch

from libkt.data.schema import Question, Rubric
from libkt.llm.scoring import PredefinedScorer
from libkt.model.emission import EmissionModel


def test_predefined_scores_cover_lookup_skill_state_and_unknown_answer():
    question = Question(
        "q1",
        "Question",
        [0, 1],
        [Rubric("r1", "First skill", [0]), Rubric("r2", "Second skill", [1])],
    )
    emission = EmissionModel(2, 2, qmatrix=torch.eye(2), init_c=-5.0, init_d=-5.0)
    scorer = PredefinedScorer({"known": [0, 1]}, [question], emission)

    assert scorer.score("q1", "known", torch.tensor([1.0, 0.0])) == [0, 1]
    assert scorer.score("q1", "new", torch.tensor([1.0, 0.0])) == [1, 0]
    sampled = scorer.score("q1", "new")
    assert len(sampled) == 2
    assert set(sampled) <= {0, 1}
