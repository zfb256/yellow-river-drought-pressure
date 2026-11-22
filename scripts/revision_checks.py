"""Revision checks: response-model calibration, prospective onset-window responses and matching diagnostics."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

import propagation
from propagation import events
from mechanism_analysis import (PROC, ROOT, SEASON, TARGETS, NUMERIC, Design, anomaly, block_weights,
                                climatology, fit_model, read_indices)
from mechanism_robustness import analyze

ALL_VARS = ("pet_excess_mean", "p_deficit_mean", "soil_pre")
ALL_SEASONS = ("DJF", "MAM", "JJA", "SON")
HORIZON = 6


def response_frame(f, target):
    col = f"y_{target}"
    source = f.assign(soil_pre=f.soil_pre_gleam) if target == "gleam_agri" else f
    return source.dropna(subset=NUMERIC + [col]).copy().assign(y=lambda x: x[col].astype(int)).reset_index(drop=True)


def calibration(f, cs, n_boot=500, seed=42):
    """Held-out 2000+ calibration of the spline model fitted to events up to 1999."""
    rows, curves = [], []
    for target in TARGETS:
        g = response_frame(f, target)
        train, test = g[g.year <= 1999], g[g.year >= 2000]
        test = test[test.basin.isin(train.basin.unique())].reset_index(drop=True)
        des = Design(train)
        p = fit_model(des.transform(train), train.y, cs[target]).predict_proba(des.transform(test))[:, 1]
        lp = logit(np.clip(p, 1e-6, 1 - 1e-6))
        slope = LogisticRegression(C=np.inf, max_iter=1000).fit(lp[:, None], test.y).coef_[0, 0]
        # Calibration-in-the-large: offset that makes the mean prediction equal the observed rate.
        intercept = brentq(lambda a: expit(lp + a).mean() - test.y.mean(), -10, 10)
        rng, aucs = np.random.default_rng(seed), []
        for _ in range(n_boot):
            w = block_weights(test, rng)
            if test.y[w > 0].nunique() == 2:
                aucs.append(roc_auc_score(test.y, p, sample_weight=w))
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        rows.append({"target": target, "test_n": len(test), "observed_rate": test.y.mean(),
                     "predicted_rate": p.mean(), "brier": brier_score_loss(test.y, p),
                     "brier_constant": brier_score_loss(test.y, np.full(len(test), train.y.mean())),
                     "calibration_intercept": intercept, "calibration_slope": slope,
                     "auc": roc_auc_score(test.y, p), "auc_lo": lo, "auc_hi": hi})
        bins = pd.qcut(p, 10, labels=False, duplicates="drop")
        for b, k in pd.DataFrame({"p": p, "y": test.y, "b": bins}).groupby("b"):
            curves.append({"target": target, "bin": b, "n": len(k), "predicted": k.p.mean(), "observed": k.y.mean()})
        print(f"calibration {target}: {rows[-1]}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(curves)


def prospective_events(d, reference=("1961", "1990"), horizon=HORIZON):
    """Pressure over the onset window (s-2 to s); outcome is a new target onset in s+1 to s+horizon."""
    rows = []
    for bid, group in d.groupby("basin", sort=True):
        g = group.set_index("date").sort_index()
        attr = json.loads((ROOT / "data/hydromlyr/1_data" / bid / "attributes.json").read_text())
        dp, de = climatology(g.p, reference) - g.p, g.pet - climatology(g.pet, reference)
        soils = {"abcd": anomaly(g.soil), "gleam": anomaly(g.sm_gleam, ("1980", "2024"))}
        target_events = {k: events(g[c].dropna()) for k, c in TARGETS.items()}
        for e in events(g["spei3"].loc["1961":"2024"].dropna()):
            s = e["start"]
            left, first, last = s - pd.DateOffset(months=2), s + pd.DateOffset(months=1), s + pd.DateOffset(months=horizon)
            r = {"basin": bid, "start": s, "end": e["end"], "duration": e["duration"],
                 "p_deficit_mean": dp.loc[left:s].mean(), "pet_excess_mean": de.loc[left:s].mean(),
                 "soil_pre": soils["abcd"].loc[s - pd.DateOffset(months=5):s - pd.DateOffset(months=3)].mean(),
                 "soil_pre_gleam": soils["gleam"].loc[s - pd.DateOffset(months=5):s - pd.DateOffset(months=3)].mean(),
                 # Constant: the fixed follow-up removes the exposure-time adjustment.
                 "log_duration": np.log(horizon), "elev_km": attr["elev"] / 1000, "area_km2": attr["area"],
                 "season": SEASON[s.month], "year": s.year}
            for k, col in TARGETS.items():
                valid = g[col].dropna()
                complete = (not valid.empty and left >= valid.index.min() and last <= valid.index.max()
                            and not g[col].loc[s:last].isna().any())
                active = any(a["start"] <= s <= a["end"] for a in target_events[k])
                hit = any(first <= a["start"] <= last for a in target_events[k])
                r[f"y_{k}"] = float(hit) if complete and not active else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def matching_diagnostics(f, d):
    """How often one target onset is matched by several events, and how much exposure follows target onset."""
    rows = []
    for k, col in TARGETS.items():
        matched = f[f[f"y_{k}"] == 1]
        onset = [s + pd.DateOffset(months=int(l)) for s, l in zip(matched.start, matched[f"lag_{k}"])]
        keys = pd.Series(list(zip(matched.basin, onset)))
        counts = keys.value_counts()
        left = matched.start - pd.DateOffset(months=2)
        months_total = ((matched.end.dt.year - left.dt.year) * 12 + matched.end.dt.month - left.dt.month + 1)
        after = np.maximum(0, (matched.end.dt.year - pd.Series(onset, index=matched.index).dt.year) * 12
                           + matched.end.dt.month - pd.Series(onset, index=matched.index).dt.month + 1)
        rows.append({"target": k, "matched_events": len(matched), "matched_target_onsets": len(counts),
                     "onsets_matched_by_several_events": int((counts > 1).sum()),
                     "share_onsets_matched_by_several": (counts > 1).mean(),
                     "share_exposure_months_after_target_onset": after.sum() / months_total.sum(),
                     "share_events_lag0": (matched[f"lag_{k}"] == 0).mean()})
        print(f"matching {k}: {rows[-1]}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=100)
    args = ap.parse_args()
    base = pd.read_csv(PROC / "mechanism_events.csv", dtype={"basin": str}, parse_dates=["start", "end"])
    val = pd.read_csv(PROC / "response_validation.csv")
    cs = val[val.model == "spline_logit"].set_index("target").C.to_dict()

    cal, curves = calibration(base, cs)
    cal.to_csv(PROC / "revision_calibration.csv", index=False)
    curves.to_csv(PROC / "revision_calibration_curves.csv", index=False)

    d = read_indices()
    matching_diagnostics(base, d).to_csv(PROC / "revision_matching.csv", index=False)

    pro = prospective_events(d)
    pro.to_csv(PROC / "revision_prospective_events.csv", index=False)
    rows = analyze(pro, "prospective_onset_window", cs, args.bootstrap, variables=ALL_VARS, seasons=ALL_SEASONS)
    r = pd.DataFrame(rows)
    r.to_csv(PROC / "revision_prospective.csv", index=False)
    print("\nProspective onset-window contrasts:\n" + r.round(4).to_string(index=False))

    support = pd.read_csv(PROC / "response_margins.csv")[["target", "season", "variable", "n", "supported_n", "support_fraction"]]
    print("\nJoint-support retention (main model):\n" + support.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
