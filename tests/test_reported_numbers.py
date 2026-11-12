"""README, memo and model card quote numbers from reports/metrics; this checks them."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "reports" / "metrics"
NAMES = ["01_audit", "02_features", "03_model", "04_anomaly", "05_policy", "06_monitoring",
         "03b_model_checks", "05b_policy_checks"]

pytestmark = pytest.mark.skipif(not all((M / f"{n}.json").exists() for n in NAMES), reason="records not present")


def rec(name):
    return json.loads((M / f"{name}.json").read_text(encoding="utf-8"))


def usd(x):
    return f"${x:,.0f}"


def expected():
    a, f, m, an, p, mo, mb, pb = (rec(n) for n in NAMES)
    prim = m["primary_model"]
    t = m["test"][prim]
    pol = p["policies"]
    pc, top, free = pol["Model: expected-cost policy"], pol["Model: review the top 1.5%"], pol["Model: expected cost, no guardrail"]
    lp, lk = a["label_propagation"], a["leakage"]
    sel = m["selection"]
    sel_prim = sel[prim]
    sel_runner = sorted(sel.values(), key=lambda r: r["valid_policy_cost_per_1000"])[1]
    pair = mb["paired_policy_cost"]
    gt, sh = pb["guardrail_test"], pb["shadow_trial"]["sizing"]
    seg = {(r["dimension"], r["group"]): r for r in pb["segments"]}
    cap = {round(r["capacity"], 4): r for r in pb["capacity"]}
    ch, ci6 = mo["frozen_recall_change_first_to_last"], mo["frozen_recall_change_ci"]

    def signed(x):
        return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"
    decay = [r for r in mo["decay"] if r["model"] == "frozen"]
    hit = list(mo["review_queue_hit_rate"].values())
    week = [r["share_of_fraud_labels_known"] for r in mo["label_lag"] if r["days after window"] == 7]
    shared = {
        usd(pc["cost_per_1000"]), usd(top["cost_per_1000"]), usd(free["cost_per_1000"]),
        usd(p["saving_vs_model_top_per_1000"]), f"{free['good_decline_rate']:.2%}",
        usd(pc["cost_per_1000"] - free["cost_per_1000"]),
        f"{decay[0]['recall_at_capacity']:.0%}", f"{decay[-1]['recall_at_capacity']:.0%}",
        f"{hit[0]:.0%}", f"{hit[-1]:.0%}", f"{sum(week) / len(week):.0%}",
        f"{m['known_customers']['recall_at_capacity'][prim]['new to fraud']:.0%}",
        f"{100 * ch:.0f} points", f"{100 * ci6[0]:.0f} to {100 * ci6[1]:.0f}",
        f"{gt['good_payments']:,}", f"{seg[('product', 'W')]['share_of_fraud']:.0%} of the fraud",
        f"{sh['policy vs rules: the measured saving']['days_until_80pct_labels']} days",
        f"${cap[0.02]['net_value_per_extra_review']:.0f}",
    }
    readme = shared | {
        f"{a['shape']['transactions']:,}", f"{a['shape']['fraud_rate']:.2%}", f"{t['recall_at_capacity']:.0%}",
        f"**{lp['previous transaction fraud']['fraud_rate']:.0%}**", f"**{lp['previous transaction not fraud']['fraud_rate']:.2%}**",
        f"**{lk['random 20% hold-out']['recall']:.0%}**", f"**{lk['test']['recall']:.0%}**",
        f"[95% interval {100 * m['test_ci'][prim]['recall_at_capacity'][0]:.0f}–{m['test_ci'][prim]['recall_at_capacity'][1]:.0%}]",
        f"PSI ≤ {max(mo['score_psi'].values()):.3f}",
        f"{t['dollar_recall_at_capacity']:.0%} of fraud dollars", f"{t['precision_at_capacity']:.0%} precision",
        f"Brier {m['calibration']['brier']['calibrated']:.4f} vs {m['calibration']['brier']['base rate only']:.4f}",
        f"PR-AUC **{an['test']['Isolation Forest']['pr_auc']:.3f}**", f"{usd(pol['Approve everything']['cost_per_1000'])}",
        f"{p['decline_threshold']:.2f}",
        f"from {m['tuning']['default_pr_auc']:.3f} to {m['tuning']['best_pr_auc']:.3f}",
        f"**{usd(sel_runner['valid_policy_cost_per_1000'] - sel_prim['valid_policy_cost_per_1000'])}**",
        f"{usd(pair['valid']['diff_per_1000'])} [95% interval {signed(pair['valid']['ci'][0])} to {signed(pair['valid']['ci'][1])}]",
        f"{usd(pair['test']['diff_per_1000'])} [{signed(pair['test']['ci'][0])} to {signed(pair['test']['ci'][1])}]",
        f"{gt['extra_per_10000_good']:.1f} per 10,000 good payments",
        f"[95% interval {gt['extra_per_10000_good_ci'][0]:.1f} to {gt['extra_per_10000_good_ci'][1]:+.1f}]",
        f"PSI ≤ {max(mo['score_psi'].values()):.3f}",
        f"${cap[0.02]['cost_per_1000']:,.0f} per 1,000",
        f"{seg[('device data', 'missing')]['model_recall_top']:.0%}** (with it: {seg[('device data', 'present')]['model_recall_top']:.0%})",
        f"**{gt['good_declined_policy']}** good payments", f"**{seg[('product', 'W')]['model_recall_top']:.0%}** of it",
        f"[95% interval {usd(p['saving_vs_model_top_ci_per_1000'][0])}–{usd(p['saving_vs_model_top_ci_per_1000'][1])}]",
        f"{f['point_in_time']['changed_values']}** values",
    }
    memo = shared | {
        f"{signed(pair['valid']['ci'][0])} to {signed(pair['valid']['ci'][1])}",
        f"{gt['good_declined_policy']} good payments out of", f"only {seg[('product', 'W')]['model_recall_top']:.0%} of it",
        f"{sh['policy vs rules: the measured saving']['days_of_payments']:.0f} days of traffic",
        f"({sh['policy vs rules: half the measured saving']['days_of_payments']:.0f} days for half of it)",
        f"(95% interval {usd(p['saving_vs_model_top_ci_per_1000'][0])}–{usd(p['saving_vs_model_top_ci_per_1000'][1])})",
        usd(pol["Today's rules"]["cost_per_1000"]), f"at least {p['decline_threshold']:.2f}",
    }
    return readme, memo


def test_readme_numbers_match_records():
    readme, _ = expected()
    text = "\n".join((ROOT / p).read_text(encoding="utf-8") for p in ("README.md", "docs/results.md"))  # README + full results
    assert not sorted(s for s in readme if s not in text)


def test_memo_numbers_match_records():
    _, memo = expected()
    text = (ROOT / "reports" / "decision_memo.md").read_text(encoding="utf-8")
    assert not sorted(s for s in memo if s not in text)


def test_feedback_loop_numbers_match_record():
    """The feedback-loop check (notebook 06, section 5) has its own record; README, results page,
    memo and model card quote it."""
    if not (M / "06b_feedback_loop.json").exists():
        pytest.skip("06b record not present")
    r = {(x["decline_setting"], x["regime"]): x for x in rec("06b_feedback_loop")["results"]}
    pol, free = "expected-cost policy", "no good-customer guardrail"

    def pts(x):
        return f"{100 * x:+.1f}".replace("+-", "-")

    drop, ctrl, fraud = (r[(free, k)] for k in ("declined dropped", "control group, reweighted", "declined counted as fraud"))

    def diff(row):
        lo, hi = row["recall_vs_all_labels_ci"]
        return f"{pts(row['recall_vs_all_labels'])} [{pts(lo)}, {pts(hi)}]"

    rate, loss = f"{drop['declined_share_of_live']:.2%}", diff(drop)
    readme = {f"{rate} rate", f"{loss.split(' [')[0]} points [{loss.split(' [')[1]}"}
    results = {f"{rate} rate", f"**{pts(drop['recall_vs_all_labels'])} points** of recall [{loss.split(' [')[1]}",
               f"**{r[(pol, 'declined dropped')]['declined_share_of_live']:.2%}** of payments",
               f"hiding {r[(pol, 'declined dropped')]['fraud_labels_hidden_share']:.0%} of fraud labels",
               f"({drop['fraud_labels_hidden_share']:.0%} of fraud labels hidden)", f"({diff(ctrl)})", f"({diff(fraud)})",
               f"the {1 - drop['declined_that_were_fraud']:.0%} of declines"}
    card = {f"at {rate} declines", f"{loss.split(' [')[0]} points [{loss.split(' [')[1]}"}
    memo = {f"at the {drop['declined_share_of_live']:.2%} rate", f"costs {abs(100 * drop['recall_vs_all_labels']):.1f} points"}
    # no detectable loss at the policy's own rate: every interval there includes zero
    assert all(r[(pol, k)]["recall_vs_all_labels_ci"][0] <= 0 <= r[(pol, k)]["recall_vs_all_labels_ci"][1] for k in ("declined dropped", "declined counted as fraud",
                                                                           "control group, reweighted"))
    for path, claims in (("README.md", readme), ("docs/results.md", results), ("reports/model_card.md", card),
                         ("reports/decision_memo.md", memo)):
        text = (ROOT / path).read_text(encoding="utf-8")
        assert not sorted(s for s in claims if s not in text), path
