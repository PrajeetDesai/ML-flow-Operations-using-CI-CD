import pandas as pd
import pytest

from mlops_core.preprocessing import (
    DataLeakageError,
    PreprocessingError,
    SplitData,
    check_no_leakage,
    split_features_target,
    stratified_split,
)


@pytest.fixture
def wine_xy(wine_frame):
    return split_features_target(wine_frame, "target")


def split_wine(wine_xy, **overrides):
    settings = {"test_size": 0.2, "random_state": 42, "stratify": True, **overrides}
    return stratified_split(*wine_xy, **settings)


def test_split_sizes_and_disjoint_rows(wine_xy):
    split = split_wine(wine_xy)
    assert (len(split.X_train), len(split.X_test)) == (142, 36)
    assert split.X_train.index.intersection(split.X_test.index).empty
    assert sorted(split.X_train.index.append(split.X_test.index)) == list(range(178))
    assert split.y_train.index.equals(split.X_train.index)


def test_stratification_preserves_class_proportions(wine_xy):
    _, labels = wine_xy
    split = split_wine(wine_xy)
    overall = labels.value_counts(normalize=True)
    for part in (split.y_train, split.y_test):
        shares = part.value_counts(normalize=True)
        # rounding to whole rows limits how close the test share can get
        assert (shares - overall).abs().max() < 1 / len(split.y_test)


def test_same_seed_gives_same_split(wine_xy):
    first, second = split_wine(wine_xy), split_wine(wine_xy)
    assert first.X_train.index.equals(second.X_train.index)
    assert first.X_test.index.equals(second.X_test.index)


def test_different_seed_gives_different_split(wine_xy):
    assert not split_wine(wine_xy).X_test.index.equals(split_wine(wine_xy, random_state=7).X_test.index)


def test_impossible_stratification_raises(wine_xy):
    features, labels = wine_xy
    labels = labels.copy()
    labels.iloc[0] = 99  # a class with a single member cannot be stratified
    with pytest.raises(PreprocessingError, match="Could not split"):
        stratified_split(features, labels, test_size=0.2, random_state=42)


def test_clean_split_passes_leakage_checks(wine_xy):
    checks = check_no_leakage(split_wine(wine_xy), "target")
    assert checks == {"target_in_features": False, "shared_row_indices": 0, "shared_feature_rows": 0}


def test_shared_row_index_is_leakage(wine_xy):
    split = split_wine(wine_xy)
    leaked = SplitData(
        X_train=split.X_train,
        X_test=pd.concat([split.X_test, split.X_train.iloc[:1]]),
        y_train=split.y_train,
        y_test=pd.concat([split.y_test, split.y_train.iloc[:1]]),
    )
    with pytest.raises(DataLeakageError, match="in both train and test"):
        check_no_leakage(leaked, "target")


def test_identical_feature_row_under_new_index_is_leakage(wine_xy):
    split = split_wine(wine_xy)
    copied_row = split.X_train.iloc[[0]].set_axis([10_000])
    leaked = SplitData(split.X_train, pd.concat([split.X_test, copied_row]), split.y_train, split.y_test)
    with pytest.raises(DataLeakageError, match="identical feature row"):
        check_no_leakage(leaked, "target")


def test_target_in_features_is_leakage(wine_frame):
    split = stratified_split(wine_frame, wine_frame["target"], test_size=0.2, random_state=42)
    with pytest.raises(DataLeakageError, match="Target column"):
        check_no_leakage(split, "target")
