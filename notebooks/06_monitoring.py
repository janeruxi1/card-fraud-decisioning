# %% [markdown]
# # 06 · Decay, drift and late labels
#
# A fraud model starts decaying the day it ships: fraudsters adapt, and the labels that would show
# it arrive weeks later, when chargebacks come in. Three questions:
#
# 1. How fast does a gradient-boosting model (the phase-3 primary model's parameters, without the `V`
#    columns) decay over the later months, and does refitting it help?
# 2. Which inputs drift, and does the score's own distribution move (a signal available at once)?
# 3. With chargebacks arriving weeks late, what can monitoring see in time, and what fills the gap?


# %% [markdown]
# | | |
# |---|---|
# | **Question** | After launch, how fast does the model decay, what drifts, and how do late chargeback labels affect monitoring? |
# | **Answer** | Recall at review capacity ends two months after training 9 points below where it started (37% to 28%, 95% interval -13 to -5), though not in a straight line, and refitting on the labels a live system would have does not help. The score's own distribution barely moves while recall falls, so a score-drift alarm alone would miss the decay. With chargebacks arriving weeks late, performance can only be measured with a lag, so dashboards need to say how complete their labels are. |
# | **Next** | Back to the [README](../README.md) or the [decision memo](../reports/decision_memo.md). |

# %%
import sys
from pathlib import Path


def _project_root() -> Path:
    here = Path.cwd().resolve()
    for p in (here, *here.parents):
        if (p / "src" / "fraudrisk" / "__init__.py").exists():
            return p
    raise FileNotFoundError("run from inside the project folder")


sys.path.insert(0, str(_project_root() / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraudrisk import config, data, features, model, monitoring
from fraudrisk.records import show_verdict, write_metrics

SOURCE = data.source()
# several refits here are comparisons, not the production model: a faster learning rate keeps them affordable
GBM_PARAMS = {"learning_rate": 0.1} if SOURCE == "real" else {"learning_rate": 0.2, "num_leaves": 15}
GBM_ROUNDS = 400 if SOURCE == "real" else 150
if SOURCE == "real":   # the phase-3 primary model's parameters (tuned or default), at this notebook's learning rate
    from fraudrisk.records import read_metrics
    GBM_PARAMS = {**{k: v for k, v in read_metrics("03_model")["primary_params"].items() if k != "learning_rate"},
                  **GBM_PARAMS}
WIDTH = 15                                     # days per monitoring window
con = data.connect()
features.build(con)
F = features.frame(con)
raw = con.sql(f"SELECT {', '.join(model.raw_columns(with_v=False))} FROM tx").df()
D = model.design(F, raw, with_v=False)
del raw
groups = (con.sql("SELECT TransactionID, COALESCE(uid, 'tx_' || CAST(TransactionID AS VARCHAR)) AS uid FROM base").df()
          .set_index("TransactionID").loc[D.transaction_id, "uid"].to_numpy())
y, amount, day, split = D.y, D.amount, D.day, D.split
win = monitoring.windows(day, data.TRAIN_END, WIDTH)
print(SOURCE, D.X.shape, f"{win.max() + 1} windows of {WIDTH} days after day {data.TRAIN_END}")

# %% [markdown]
# ## 1. Decay, and refitting
#
# **Frozen**: fitted once on days 0–104, with days 105–119 for early stopping, so **no window below
# was used to fit or stop it**. (An earlier version stopped on days 120–149, which are the first two
# windows here; that flattered them.) **Refitted**: before each window, refitted on every transaction
# whose label would have arrived by then, i.e. older than the median chargeback delay, so the refit
# does not use labels it could not have had.
#
# Each window's recall carries a 95% interval from resampling customers, because a window holds only
# 1,300–1,800 frauds and the top 1.5% of a window is a few hundred payments.

# %%
def fit_on(mask_train, mask_stop):
    sub_split = np.where(mask_train, "train", np.where(mask_stop, "valid", "other"))
    d = model.Design(X=D.X, y=y, split=sub_split, amount=amount, day=day, transaction_id=D.transaction_id)
    return model.fit_lightgbm(d, GBM_PARAMS, GBM_ROUNDS)


STOP_START = data.TRAIN_END - WIDTH                 # days 105-119: early stopping, inside the training months
frozen = fit_on((split == "train") & (day < STOP_START), (split == "train") & (day >= STOP_START))
s_frozen = frozen.predict(D.X, num_iteration=frozen.best_iteration)
delay = config.LABEL_DELAY_MEDIAN_DAYS
rows = []
s_refit = np.full(len(y), np.nan)
for w in range(win.max() + 1):
    start = data.TRAIN_END + w * WIDTH
    known = day < start - delay                       # labels available at the window's start (by the median delay)
    stop = (day >= start - delay - WIDTH) & known     # the most recent known window, for early stopping
    g = fit_on(known & ~stop, stop)
    in_w = win == w
    s_refit[in_w] = g.predict(D.X[in_w], num_iteration=g.best_iteration)
    for name, s in (("frozen", s_frozen), ("refitted", s_refit)):
        e = model.evaluate(s[in_w], y[in_w], amount[in_w])
        rows.append({"window": w, "first_day": start, "model": name, "payments": int(in_w.sum()),
                     "frauds": int(y[in_w].sum()), "pr_auc": e["pr_auc"], "recall_at_capacity": e["recall_at_capacity"]})
decay = pd.DataFrame(rows)
draws = {}
for w in range(win.max() + 1):
    in_w = win == w
    for name, s in (("frozen", s_frozen), ("refitted", s_refit)):
        draws[(w, name)] = monitoring.recall_draws(s[in_w], y[in_w], groups[in_w], config.REVIEW_CAPACITY, seed=w)
decay["recall_ci_low"] = [float(np.percentile(draws[(r.window, r.model)], 2.5)) for r in decay.itertuples()]
decay["recall_ci_high"] = [float(np.percentile(draws[(r.window, r.model)], 97.5)) for r in decay.itertuples()]
# windows hold different payments, so the draws are independent: the change is the difference of draws
n_w = int(win.max())
n_d = min(len(draws[(0, "frozen")]), len(draws[(n_w, "frozen")]))
change = draws[(n_w, "frozen")][:n_d] - draws[(0, "frozen")][:n_d]
change_ci = (float(np.percentile(change, 2.5)), float(np.percentile(change, 97.5)))
print(f"frozen recall, last window minus first: 95% interval {100 * change_ci[0]:+.1f} to {100 * change_ci[1]:+.1f} points")
decay.pivot(index="first_day", columns="model", values=["pr_auc", "recall_at_capacity", "recall_ci_low", "recall_ci_high"]).round(3)

# %% [markdown]
# ## 2. Drift
#
# PSI of each input between the training months and the test months, and of the frozen model's
# score in each window against its training distribution. The score's PSI needs no labels, so it is
# available the same day.

# %%
tr, te = split == "train", split == "test"
num = [c for c in D.X.columns if str(D.X[c].dtype) != "category"]
feature_psi = pd.Series({c: monitoring.psi(D.X.loc[tr, c], D.X.loc[te, c]) for c in num}).sort_values(ascending=False)
score_psi = pd.Series({int(data.TRAIN_END + w * WIDTH): monitoring.psi(s_frozen[tr], s_frozen[win == w])
                       for w in range(win.max() + 1)}, name="score PSI")
print(f"inputs with PSI > 0.25: {int((feature_psi > 0.25).sum())} of {len(feature_psi)}")
feature_psi.head(10).round(3)

# %%
score_psi.round(3)

# %% [markdown]
# ## 3. What monitoring sees when labels are late
#
# Chargeback delays are simulated (exponential, median 30 days: a scenario assumption). For each
# window, the share of its fraud labels known 7, 30 and 60 days after the window closes, and the
# recall at capacity a dashboard would show then (computed on the labels known so far) against the
# final value. The review queue is different: reviewers' verdicts arrive the same day, so the
# queue's hit rate (precision) is known at once.

# %%
arrive = monitoring.label_arrival(len(y), delay)
lag_rows = []
for w in range(win.max() + 1):
    in_w = win == w
    end = int(day[in_w].max()) + 1
    s = s_frozen[in_w]
    k = max(1, int(round(config.REVIEW_CAPACITY * in_w.sum())))
    flagged = np.zeros(in_w.sum(), bool)
    flagged[np.argsort(-s, kind="stable")[:k]] = True
    yw = y[in_w]
    for lag in (7, 30, 60, None):
        if lag is None:
            known_label = np.ones(in_w.sum(), bool)
        else:
            known_label = (day[in_w] + arrive[in_w]) <= end + lag
        y_known = yw * known_label
        lag_rows.append({"window_first_day": data.TRAIN_END + w * WIDTH, "days after window": "final" if lag is None else lag,
                         "share_of_fraud_labels_known": float(y_known.sum() / max(yw.sum(), 1)),
                         "measured_recall": float(y_known[flagged].sum() / max(y_known.sum(), 1)),
                         "review_queue_hit_rate": float(yw[flagged].mean())})
lags = pd.DataFrame(lag_rows)
lags.pivot(index="window_first_day", columns="days after window", values="share_of_fraud_labels_known").round(2)

# %%
lags.pivot(index="window_first_day", columns="days after window", values="measured_recall").round(3)

# %% [markdown]
# ## 4. Figure

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
ax = axes[0]
for (name, g), dx in zip(decay.groupby("model"), (-0.6, 0.6)):
    ax.errorbar(g["first_day"] + dx, 100 * g["recall_at_capacity"],
                yerr=[100 * (g["recall_at_capacity"] - g["recall_ci_low"]), 100 * (g["recall_ci_high"] - g["recall_at_capacity"])],
                marker="o", capsize=3, label=name)
ax.set(title="Recall at review capacity, by window", xlabel="first day of window", ylabel="% of fraud")
ax.legend(fontsize=8, frameon=False)
ax = axes[1]
ax.barh(feature_psi.head(10).index[::-1], feature_psi.head(10).to_numpy()[::-1], color="#2c3e50")
ax.axvline(0.25, color="#c0392b", ls=":")
ax.set(title="Most drifted inputs (PSI, train vs test)", xlabel="PSI")
ax = axes[2]
known = lags[lags["days after window"] != "final"]
for lag, g in known.groupby("days after window"):
    ax.plot(g["window_first_day"], 100 * g["share_of_fraud_labels_known"], marker="o", label=f"{lag} days after")
ax.set(title="Share of a window's fraud labels known", xlabel="first day of window", ylabel="%")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
data.savefig(fig, "06_monitoring", SOURCE)


# %% [markdown]
# **How to read the figure.** Left: recall at review capacity in each 15-day window after training, for the frozen model and for one refitted before each window; the bars are 95% intervals, so two windows whose bars overlap a lot are not clearly different. Middle: the inputs that drifted most between training and test months (PSI; above 0.25 is strong drift). Right: for each window, the share of its fraud labels already known a given number of days later; this is how long performance monitoring has to wait before its numbers are complete.

# %% [markdown]
# ## Record and verdict

# %%
piv = decay.pivot(index="first_day", columns="model", values="recall_at_capacity")
record = {
    "window_days": WIDTH, "label_delay_median_days": delay,
    "frozen_fit_days": [0, STOP_START - 1], "frozen_early_stopping_days": [STOP_START, data.TRAIN_END - 1],
    "frozen_recall_change_first_to_last": float(piv["frozen"].iloc[-1] - piv["frozen"].iloc[0]),
    "frozen_recall_change_ci": list(change_ci),
    "decay": decay.to_dict(orient="records"),
    "feature_psi_top10": {k: float(v) for k, v in feature_psi.head(10).items()},
    "features_psi_over_0_25": int((feature_psi > 0.25).sum()),
    "score_psi": {str(k): float(v) for k, v in score_psi.items()},
    "label_lag": lags.to_dict(orient="records"),
}
write_metrics("06_monitoring", record, SOURCE)

# %%
first, last = piv.iloc[0], piv.iloc[-1]
known30 = lags[lags["days after window"] == 30]["share_of_fraud_labels_known"].mean()
known7 = lags[lags["days after window"] == 7]["share_of_fraud_labels_known"].mean()
gain = (piv["refitted"] - piv["frozen"]).mean()
hit = lags[lags["days after window"] == "final"].set_index("window_first_day")["review_queue_hit_rate"]
m7 = lags[lags["days after window"] == 7].set_index("window_first_day")["measured_recall"]
mf = lags[lags["days after window"] == "final"].set_index("window_first_day")["measured_recall"]
err7 = float((m7 - mf).abs().mean())
record["review_queue_hit_rate"] = {str(k): float(v) for k, v in hit.items()}
record["measured_recall_error_at_7_days"] = err7
write_metrics("06_monitoring", record, SOURCE)
show_verdict(
    "Verdict: phase 6, decay and monitoring",
    [
        f"**Frozen, recall at capacity goes from {first['frozen']:.0%} in the first {WIDTH}-day window after training to "
        f"{last['frozen']:.0%} in the last** (change {100 * (last['frozen'] - first['frozen']):+.0f} points, 95% interval "
        f"{100 * change_ci[0]:+.0f} to {100 * change_ci[1]:+.0f}" + ("; a real decline, not noise" if change_ci[1] < 0 else
                                                                   "; within noise, so decay is not established") + "). "
        + (f"It is not a steady slide: window by window it ranges from {piv['frozen'].min():.0%} to {piv['frozen'].max():.0%}, "
           "so four windows cannot separate decay from fraud arriving in waves. "
           if not (np.diff(piv["frozen"].to_numpy()) <= 0).all() else "")
        + f"No window was used to fit or stop the model. Refitting before each window on only the labels a live system would have by "
        f"then changes it by {100 * gain:+.1f} percentage points on average" + (": no better. " if gain < 0.01 else ". ") + "Part of the frozen model's early lead is hindsight, since it "
        "was trained on labels up to the day before the first window, which a live system would not yet have.",
        f"**{int((feature_psi > 0.25).sum())} of {len(feature_psi)} inputs drift strongly** (PSI > 0.25, train vs test); the "
        f"largest is `{feature_psi.index[0]}`" + (", which drifts by construction: the `_date` inputs are calendar dates"
                                                  if feature_psi.index[0].endswith("_date") else "") + ". "
        + (f"**The score's own distribution barely moved** (PSI at most {score_psi.max():.3f}) while recall fell, "
         "so score drift alone would not have raised an alarm." if score_psi.max() < 0.1 else
         f"The score's own distribution moved (PSI up to {score_psi.max():.2f}), a label-free warning available the same day."),
        f"**Late labels slow the dashboard; the review queue does not wait.** With a {delay}-day median chargeback delay, "
        f"{known7:.0%} of a window's fraud labels are known a week after it closes and {known30:.0%} after a month. If delays "
        f"do not depend on the kind of fraud (an assumption), recall measured on early labels is noisy but not biased "
        f"(off by {err7:.1%} on average at one week). The reviewers' same-day verdicts are the fastest signal: the queue's "
        f"hit rate went from {hit.iloc[0]:.0%} in the first window to {hit.iloc[-1]:.0%} in the last.",
    ],
    "Packaging: README, decision memo, model card and the demo.",
)


# %% [markdown]
# ## 5. The feedback loop: labels the policy never sees
#
# *Added 2026-11-12, after the results above; see `PROJECT_PLAN.md`. It has its own record
# (`06b_feedback_loop`) so the phase 6 record stays as it was.*
#
# Once a model declines payments, those payments never complete, so they never get a chargeback: the
# next model is retrained without them. The declined payments are the ones the model was surest were
# fraud, so the retrained model sees less of the very fraud the first one caught. This section measures
# how much that costs, using the fact that this data set has every label.
#
# **The simulation.** A model is "launched" on day 60, fitted on days 0–44 and stopped on days 45–59. From
# day 60 to the end of the training months it declines its highest-scoring payments, at the expected-cost
# policy's decline rate (notebook 05) and at the higher rate it would have without the good-customer
# guardrail; its decline threshold is set before launch, on days 45–59. A random 5% of payments bypass the
# policy as a control group. A new model is then retrained on days 0–119, exactly like the frozen model in
# section 1, under four ways of handling the declined payments, and scored on every payment after day 120:
#
# 1. **all labels**: the truth, which no live system has (this is the frozen model of section 1);
# 2. **declined dropped**: left out of training, the usual default;
# 3. **declined counted as fraud**: the other common shortcut;
# 4. **control group, reweighted**: declined payments left out, and control payments the policy would have
#    declined weighted by 20 (one over 5%) so they stand in for the declined ones.

# %%
CONTROL_SHARE = 0.05
LAUNCH = data.TRAIN_END - 4 * WIDTH                     # day 60: half the training months run under the policy
launch_model = fit_on(day < LAUNCH - WIDTH, (day >= LAUNCH - WIDTH) & (day < LAUNCH))
s_launch = launch_model.predict(D.X, num_iteration=launch_model.best_iteration)
live = (day >= LAUNCH) & (day < data.TRAIN_END)
before_launch = (day >= LAUNCH - WIDTH) & (day < LAUNCH)  # the decline threshold is set here, before launch
control = np.random.default_rng(6).random(len(y)) < CONTROL_SHARE
after = day >= data.TRAIN_END
if SOURCE == "real":
    p5 = read_metrics("05_policy")["policies"]
    RATES = {"expected-cost policy": p5["Model: expected-cost policy"]["decline_rate"],
             "no good-customer guardrail": p5["Model: expected cost, no guardrail"]["decline_rate"]}
else:
    RATES = {"expected-cost policy": 0.003, "no good-customer guardrail": 0.03}
fit_mask = (split == "train") & (day < STOP_START)
stop_mask = (split == "train") & (day >= STOP_START)
N_BOOT_LOOP = 300 if SOURCE == "real" else 50

loop_rows = []
for rate_name, rate in RATES.items():
    threshold = float(np.quantile(s_launch[before_launch], 1 - rate))
    would = live & (s_launch >= threshold)          # declined, or would have been for a control payment
    hidden = would & ~control
    base = {"decline_setting": rate_name, "decline_rate_target": float(rate),
            "declined_share_of_live": float(hidden.sum() / live.sum()),
            "fraud_labels_hidden_share": float(y[hidden].sum() / max(y[live].sum(), 1)),
            "declined_that_were_fraud": float(y[hidden].mean()) if hidden.any() else None}
    for regime in monitoring.REGIMES:
        if regime == "all labels":
            s = s_frozen
        else:
            labels, w, keep = monitoring.feedback_labels(y, would, live, regime, control, CONTROL_SHARE)
            d = model.Design(X=D.X, y=labels, split=np.where(keep & fit_mask, "train", np.where(keep & stop_mask, "valid", "other")),
                             amount=amount, day=day, transaction_id=D.transaction_id)
            g = model.fit_lightgbm(d, GBM_PARAMS, GBM_ROUNDS, weight=None if (w == 1).all() else w)
            s = g.predict(D.X, num_iteration=g.best_iteration)
        e = model.evaluate(s[after], y[after], amount[after])
        diff = (monitoring.recall_diff_draws(s[after], s_frozen[after], y[after], groups[after], config.REVIEW_CAPACITY,
                                             n_boot=N_BOOT_LOOP, seed=11) if regime != "all labels" else np.zeros(1))
        loop_rows.append({**base, "regime": regime, "recall_at_capacity": e["recall_at_capacity"], "pr_auc": e["pr_auc"],
                          "recall_vs_all_labels": e["recall_at_capacity"] - model.evaluate(s_frozen[after], y[after], amount[after])["recall_at_capacity"],
                          "recall_vs_all_labels_ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]})
loop = pd.DataFrame(loop_rows)
loop[["decline_setting", "regime", "recall_at_capacity", "recall_vs_all_labels", "pr_auc"]].round(3)

# %%
fig, axes = plt.subplots(1, len(RATES), figsize=(12, 3.6), sharex=True)
for ax, (rate_name, g) in zip(np.atleast_1d(axes), loop.groupby("decline_setting", sort=False)):
    g = g[g["regime"] != "all labels"].iloc[::-1]
    lo = np.array([c[0] for c in g["recall_vs_all_labels_ci"]])
    hi = np.array([c[1] for c in g["recall_vs_all_labels_ci"]])
    yy = np.arange(len(g))
    ax.errorbar(100 * g["recall_vs_all_labels"], yy, xerr=[100 * (g["recall_vs_all_labels"] - lo), 100 * (hi - g["recall_vs_all_labels"])],
                fmt="o", capsize=3, color="#2c3e50")
    ax.axvline(0, color="#7f8c8d", lw=1)
    ax.set_yticks(yy, g["regime"])
    ax.set(title=f"Decline rate: {rate_name}\n({g['fraud_labels_hidden_share'].iloc[0]:.0%} of live fraud labels never seen)",
           xlabel="recall at review capacity vs all labels (points)")
fig.tight_layout()
data.savefig(fig, "06b_feedback_loop", SOURCE)

# %% [markdown]
# **How to read the figure.** Each panel is one decline rate. Each point is a retrained model's recall at
# review capacity on the payments after day 120, minus the recall of a model retrained with every label;
# the bars are 95% intervals from resampling customers, paired on the same payments. Points left of zero
# are what the lost labels cost; a bar that crosses zero means no loss could be detected.

# %%
write_metrics("06b_feedback_loop", {
    "added": "2026-11-12, after the results above; see PROJECT_PLAN.md",
    "launch_day": int(LAUNCH), "control_share": CONTROL_SHARE, "retrain_days": [0, data.TRAIN_END - 1],
    "evaluated_from_day": int(data.TRAIN_END), "rates": RATES,
    "results": loop.to_dict(orient="records"),
}, SOURCE)


def _loop_line(rate_name):
    g = loop[loop["decline_setting"] == rate_name].set_index("regime")
    parts = []
    for regime in monitoring.REGIMES[1:]:
        r = g.loc[regime]
        lo, hi = r["recall_vs_all_labels_ci"]
        parts.append(f"{regime} {100 * r['recall_vs_all_labels']:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    first = g.iloc[0]
    return (f"**At the {rate_name} decline rate** ({first['declined_share_of_live']:.2%} of live payments declined, hiding "
            f"{first['fraud_labels_hidden_share']:.0%} of their fraud labels), recall against a model retrained with every label: "
            + "; ".join(parts) + ".")


show_verdict(
    "Check: the feedback loop",
    [_loop_line(n) for n in RATES]
    + ["A bar that crosses zero means the loss is too small to detect with this much data; a control group costs the "
       "fraud it lets through, so its size is a trade-off to price with fraud operations, as the review capacity was "
       "in notebook 05."],
    "Packaging: README, decision memo, model card and the demo.",
)
