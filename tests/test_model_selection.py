import pytest

from mlops_core.models import CandidateResult, TrainingError, select_best_model


def candidates(**scores):
    """name=(mean, std) -> CandidateResult stubs carrying only CV F1 scores."""
    return {
        name: CandidateResult(
            name=name, params={}, cross_validation={"f1": {"mean": mean, "std": std, "folds": []}},
            test=None, estimator=None,
        )
        for name, (mean, std) in scores.items()
    }


def test_highest_mean_wins():
    selection = select_best_model(candidates(simple=(0.90, 0.01), complex=(0.95, 0.01)), "f1")
    assert selection.best == "complex"
    assert selection.ranking == ["complex", "simple"]
    assert not selection.close_call
    assert "test set was not used" in selection.rationale


def test_tie_on_mean_prefers_lower_std():
    selection = select_best_model(candidates(simple=(0.95, 0.04), complex=(0.95, 0.01)), "f1")
    assert selection.best == "complex"
    assert "more stable" in selection.rationale


def test_full_tie_prefers_the_candidate_listed_first():
    selection = select_best_model(candidates(simple=(0.95, 0.02), complex=(0.95, 0.02)), "f1")
    assert selection.best == "simple"
    assert "listed first" in selection.rationale


def test_margin_within_fold_noise_is_flagged():
    selection = select_best_model(candidates(simple=(0.9796, 0.0273), complex=(0.9789, 0.0285)), "f1")
    assert selection.best == "simple"
    assert selection.close_call
    assert "perform comparably" in selection.rationale


def test_no_candidates():
    with pytest.raises(TrainingError):
        select_best_model({}, "f1")
