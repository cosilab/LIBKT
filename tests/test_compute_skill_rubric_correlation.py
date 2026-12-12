import pytest

from libkt.analysis.compute_skill_rubric_correlation import (
    DEFAULT_MIN_TOTAL_PRED,
    _build_argument_parser,
    build_report,
    rank_wrong_rubrics,
)


def _predictions() -> dict:
    steps = []
    for index in range(20):
        rubric_scores = [
            {
                "rubric_key": "twenty",
                "true": 1,
                "pred_prob": 0.0 if index == 0 else 1.0,
            }
        ]
        if index < 19:
            rubric_scores.append(
                {
                    "rubric_key": "nineteen",
                    "true": 1,
                    "pred_prob": 0.0 if index == 0 else 1.0,
                }
            )
        steps.append(
            {
                "student_parameters": {"beta": [float(index)]},
                "rubric_scores": rubric_scores,
            }
        )
    return {
        "skills": [{"skill_index": 0, "skill_id": 0, "name": "Skill 0"}],
        "students": [{"split": "test", "time_steps": steps}],
    }


def test_rank_wrong_rubrics_filters_by_total_predictions_before_ranking() -> None:
    predictions = _predictions()

    default_ranking = rank_wrong_rubrics(predictions, top_k=-1)
    unfiltered_ranking = rank_wrong_rubrics(predictions, top_k=-1, min_total_pred=0)

    assert [row["rubric_key"] for row in default_ranking] == ["twenty"]
    assert [row["rubric_key"] for row in unfiltered_ranking] == [
        "nineteen",
        "twenty",
    ]


def test_build_report_records_filter_and_preserves_unfiltered_error_count() -> None:
    report = build_report(_predictions())

    assert report["min_total_pred"] == DEFAULT_MIN_TOTAL_PRED
    assert report["rubrics_with_wrong_predictions"] == 2
    assert report["rubrics_meeting_min_total_pred"] == 1
    assert report["analyzed_rubrics"] == 1
    assert report["rubrics"][0]["rubric_key"] == "twenty"


def test_min_total_pred_cli_default_and_override() -> None:
    parser = _build_argument_parser()

    default_args = parser.parse_args(["--result-dir", "results"])
    overridden_args = parser.parse_args(
        ["--result-dir", "results", "--min_total_pred", "7"]
    )

    assert default_args.min_total_pred == DEFAULT_MIN_TOTAL_PRED
    assert overridden_args.min_total_pred == 7


def test_rank_wrong_rubrics_rejects_negative_minimum() -> None:
    with pytest.raises(ValueError, match="min_total_pred"):
        rank_wrong_rubrics(_predictions(), min_total_pred=-1)
