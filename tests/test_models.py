"""The saved, deployed models (artifacts/full) reproduce the reported results."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config as C


# ---------------------------------------------------------------- deployed artifacts
@pytest.fixture(scope="module")
def deployed():
    if not (C.ARTIFACTS_FULL / "models.joblib").exists():
        pytest.skip("full artifacts not present")
    import joblib
    return joblib.load(C.ARTIFACTS_FULL / "models.joblib")


def test_saved_models_reproduce_saved_hold_out_predictions(deployed):
    preds = pd.read_parquet(C.ARTIFACTS_FULL / "test_predictions.parquet").head(300)
    X = preds[C.FEATURE_COLS]
    for key in ("knn", "svm", "mlp", "xgb"):
        np.testing.assert_allclose(deployed[key].predict_proba(X)[:, 1], preds[key], atol=1e-6, err_msg=key)


def test_reported_hold_out_metrics_match_predictions():
    preds = pd.read_parquet(C.ARTIFACTS_FULL / "test_predictions.parquet")
    reported = json.loads((C.ARTIFACTS_FULL / "metrics.json").read_text())["models"]
    from src.evaluation import metrics_from_proba
    for key in ("knn", "svm", "mlp", "xgb"):
        assert metrics_from_proba(preds["y_true"], preds[key])["F1"] == pytest.approx(reported[key]["F1"], abs=1e-9)


def test_installed_versions_match_the_saved_models():
    """The pickled models must be used with the library versions recorded when they were saved."""
    from src.store import environment_mismatches
    assert environment_mismatches(C.ARTIFACTS_FULL) == []
