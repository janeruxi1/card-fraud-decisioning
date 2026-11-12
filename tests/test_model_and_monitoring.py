import numpy as np
import pandas as pd

from fraudrisk import anomaly, model, monitoring


def test_at_capacity_known_answer():
    score = np.array([0.9, 0.8, 0.1, 0.2] * 25)
    y = np.array([1, 0, 0, 0] * 25)
    r = model.at_capacity(score, y, np.ones(100) * 10, capacity=0.25)
    assert r["reviewed"] == 25 and r["recall"] == 1.0 and r["precision"] == 1.0


def test_design_encodes_from_training_months_only(synthetic):
    from fraudrisk import data, features

    con = data.connect(synthetic)
    features.build(con)
    F = features.frame(con)
    raw = con.sql(f"SELECT {', '.join(model.raw_columns(with_v=False))} FROM tx").df()
    d = model.design(F, raw, with_v=False)
    tr = d.split == "train"
    for c in model.CATEGORICAL:
        cats = set(d.X[c].cat.categories)
        assert cats <= set(raw.set_index("TransactionID").loc[d.transaction_id[tr], c].dropna().astype(str))
    assert d.X["card1_freq"][tr].notna().all()


def test_psi_is_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert monitoring.psi(a, rng.normal(0, 1, 5000)) < 0.02
    assert monitoring.psi(a, rng.normal(1.5, 1, 5000)) > 0.25


def test_label_arrival_median():
    d = monitoring.label_arrival(20000, 30)
    assert abs(np.median(d) - 30) < 1.5


def test_blend_capacity_keeps_total_and_adds_new():
    primary = np.arange(100, dtype=float)
    secondary = -np.arange(100, dtype=float)
    picked = anomaly.blend_capacity(primary, secondary, 0.1, 0.3)
    assert picked.sum() == 10
    assert picked[:3].all() and picked[-7:].all()


def test_robust_distance_ranks_outliers_high():
    Z = pd.DataFrame({"a": np.r_[np.zeros(99), 50.0], "b": np.r_[np.ones(99), 1.0]})
    s = anomaly.fit_robust_distance(Z)(Z)
    assert s.argmax() == 99


def test_tuning_stays_inside_the_training_months(synthetic):
    from fraudrisk import data, features

    con = data.connect(synthetic)
    features.build(con)
    F = features.frame(con)
    raw = con.sql(f"SELECT {', '.join(model.raw_columns(with_v=False))} FROM tx").df()
    d = model.design(F, raw, with_v=False)
    seen = []
    real_fit = model.fit_lightgbm

    def spy(sub, *a, **k):
        seen.append(set(np.unique(sub.split)))
        assert sub.day[sub.split == "valid"].min() >= model.TUNE_START
        assert sub.day[np.isin(sub.split, ["train", "valid"])].max() < 120
        return real_fit(sub, *a, **k)

    model.fit_lightgbm = spy
    try:
        out = model.tune_lightgbm(d, n_trials=2, rounds=20, patience=5)
    finally:
        model.fit_lightgbm = real_fit
    assert len(seen) == 2 and out["default_value"] > 0
    assert len(out["trials"]) == 2


def test_recall_draws_bracket_the_point_value():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.05
    score = y + rng.normal(0, 0.8, 5000)
    point = model.at_capacity(score, y.astype(int), np.ones(5000), capacity=0.05)["recall"]
    d = monitoring.recall_draws(score, y, np.arange(5000) // 2, capacity=0.05, n_boot=200)
    assert np.percentile(d, 2.5) < point < np.percentile(d, 97.5)


def test_feature_labels_say_when_a_field_is_masked():
    assert model.feature_label("C1") == "C1 (masked count)"
    assert "masked" in model.feature_label("D4_date")
    assert model.feature_label("cust_tx_1h") == "customer's payments, past hour"


def test_feedback_labels_hide_declined_payments():
    y = np.array([1, 1, 0, 0, 1, 0])
    live = np.array([False, True, True, True, True, True])
    would = np.array([True, True, True, False, False, False])   # row 0 is before launch, so it is never declined
    control = np.array([False, True, False, False, False, False])
    lab, w, keep = monitoring.feedback_labels(y, would, live, "all labels")
    assert keep.all() and (lab == y).all() and (w == 1).all()
    lab, w, keep = monitoring.feedback_labels(y, would, live, "declined dropped")
    assert keep.tolist() == [True, False, False, True, True, True]
    lab, w, keep = monitoring.feedback_labels(y, would, live, "declined counted as fraud")
    assert keep.all() and lab.tolist() == [1, 1, 1, 0, 1, 0]
    lab, w, keep = monitoring.feedback_labels(y, would, live, "control group, reweighted", control, 0.05)
    assert keep.tolist() == [True, True, False, True, True, True]   # the control payment keeps its label
    assert w[1] == 20 and (np.delete(w, 1) == 1).all()


def test_recall_diff_draws_is_zero_for_the_same_score_and_signed():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.05).astype(int)
    good = y + rng.normal(0, 0.3, 2000)
    noise = rng.normal(0, 1, 2000)
    groups = np.arange(2000) // 2
    assert np.allclose(monitoring.recall_diff_draws(good, good, y, groups, 0.05, n_boot=20), 0)
    assert np.median(monitoring.recall_diff_draws(good, noise, y, groups, 0.05, n_boot=50)) > 0.3


def test_fit_lightgbm_uses_row_weights():
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"a": rng.normal(size=600)})
    y = (X["a"] + rng.normal(0, 1, 600) > 1).astype(int).to_numpy()
    split = np.where(np.arange(600) < 450, "train", "valid")
    d = model.Design(X=X, y=y, split=split, amount=np.ones(600), day=np.arange(600), transaction_id=np.arange(600))
    p = {"num_leaves": 4, "min_child_samples": 5, "learning_rate": 0.2}
    base = model.fit_lightgbm(d, p, rounds=30).predict(X)
    same = model.fit_lightgbm(d, p, rounds=30, weight=np.ones(600)).predict(X)
    heavy = model.fit_lightgbm(d, p, rounds=30, weight=np.where(y == 1, 10.0, 1.0)).predict(X)
    assert np.allclose(base, same)
    assert heavy.mean() > base.mean()   # up-weighting fraud raises the predicted rates
