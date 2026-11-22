"""Revision checks: modeled snow storage against ERA5-Land snow water equivalent, and runoff drought months against gauges."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from counterfactual import snowpack
from mechanism_analysis import PROC, ROOT, read_indices

HYD = ROOT / "data/hydromlyr/1_data"
THRESHOLD = -0.5


def month_z(s):
    return s.groupby(s.index.month).transform(lambda x: (x - x.mean()) / x.std())


def snow_check(d, elev):
    """Seasonal cycle and interannual anomalies of end-of-month snow storage, 1961-2024."""
    era = pd.read_csv(PROC / "basin_monthly.csv", dtype={"basin": str}, parse_dates=["date"], usecols=["basin", "date", "sd"])
    era["basin"] = era.basin.str.zfill(4)
    rows = []
    for bid, g in d.groupby("basin"):
        g = g.set_index("date").sort_index()
        model = pd.Series(snowpack(g.p.values, g.t.values)[0], index=g.index).loc["1961":"2024"]
        # ERA5-Land sd is snow depth water equivalent in m; converted to mm.
        e = era[era.basin == bid].set_index("date").sd.reindex(model.index) * 1000
        j = pd.concat([model.rename("abcd"), e.rename("era5land")], axis=1).dropna()
        clim = j.groupby(j.index.month).mean()
        winter = j[j.index.month.isin([12, 1, 2, 3, 4])]
        a = month_z(winter).dropna()
        rows.append({"basin": bid, "high": elev[bid] >= 2.5,
                     "abcd_mean_mm": j.abcd.mean(), "era5land_mean_mm": j.era5land.mean(),
                     "abcd_peak_month": int(clim.abcd.idxmax()), "era5land_peak_month": int(clim.era5land.idxmax()),
                     "abcd_melt_out_month": int(clim.abcd.loc[3:9].lt(0.1 * clim.abcd.max()).idxmax()),
                     "era5land_melt_out_month": int(clim.era5land.loc[3:9].lt(0.1 * clim.era5land.max()).idxmax()),
                     "r_seasonal_cycle": pearsonr(clim.abcd, clim.era5land)[0],
                     "r_winter_anomaly": a.abcd.corr(a.era5land)})
    return pd.DataFrame(rows)


def observed_monthly(bid):
    q = pd.read_csv(HYD / bid / "streamflow_raw.txt", parse_dates=["date"]).set_index("date").q
    qm = q.resample("MS").agg(["mean", "count"])
    return qm[qm["count"] >= 3]["mean"]


def skill(obs, sim):
    o, s = obs < THRESHOLD, sim < THRESHOLD
    hits, misses, false = (o & s).sum(), (o & ~s).sum(), (~o & s).sum()
    n, agree = len(o), (o == s).mean()
    expected = (o.mean() * s.mean()) + ((1 - o.mean()) * (1 - s.mean()))
    return {"pod": hits / max(hits + misses, 1), "far": false / max(hits + false, 1),
            "kappa": (agree - expected) / (1 - expected) if expected < 1 else np.nan, "n": n, "obs_drought_months": int(o.sum())}


def lowflow_check(d, min_months=24):
    """Drought months (monthly z below -0.5) on the months each gauge observed, all series standardized on those months."""
    rows = []
    for bid, g in d.groupby("basin"):
        g = g.set_index("date").sort_index()
        obs = observed_monthly(bid)
        for period, (a, b) in {"2011-2019": ("2011", "2019"), "2000-2019": ("2000", "2019")}.items():
            j = pd.concat([obs.rename("obs"), g.q.rename("abcd"), g.q_grun.rename("grun")], axis=1).loc[a:b].dropna()
            if len(j) < min_months or j.groupby(j.index.month).size().min() < 3:
                continue
            z = month_z(j).dropna()
            for product in ("abcd", "grun"):
                rows.append({"basin": bid, "period": period, "product": product, **skill(z.obs, z[product])})
    return pd.DataFrame(rows)


def main():
    d = read_indices()
    elev = pd.read_csv(PROC / "mechanism_events.csv", dtype={"basin": str}).groupby("basin").elev_km.first()
    elev.index = elev.index.str.zfill(4)

    s = snow_check(d, elev)
    s.to_csv(PROC / "revision_snow_check.csv", index=False)
    for high, label in ((True, ">=2500 m"), (False, "<2500 m")):
        g = s[s.high == high]
        print(f"Snow storage, {label} ({len(g)} catchments), medians:\n"
              + g.drop(columns=["basin", "high"]).median().round(2).to_string(), flush=True)
        print("  peak month agreement within one month:",
              f"{(abs(g.abcd_peak_month - g.era5land_peak_month) <= 1).mean():.0%}", flush=True)

    q = lowflow_check(d)
    q.to_csv(PROC / "revision_lowflow_check.csv", index=False)
    summary = q.groupby(["period", "product"]).agg(basins=("basin", "nunique"), months=("n", "median"),
                                                  pod=("pod", "median"), far=("far", "median"), kappa=("kappa", "median"))
    print("\nObserved runoff drought months (z < -0.5) against modeled runoff, catchment medians:\n"
          + summary.round(2).to_string())


if __name__ == "__main__":
    main()
