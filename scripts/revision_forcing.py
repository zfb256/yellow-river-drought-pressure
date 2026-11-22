"""Revision checks: station-forcing pressure decomposition, two PET temperature interventions, elevation split."""
import json

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from counterfactual import forcing_scenarios, remove_trend
from drought_indices import standardize
from mechanism_analysis import PROC, ROOT, block_weights, climatology, pressure_parts
from pet_check import cmfd_variants, station_et0
from propagation import events

HYD = ROOT / "data/hydromlyr/1_data"
COMMON = ("2000", "2019")


def station_precipitation(bid):
    m = pd.read_csv(HYD / bid / "meteorological.txt", parse_dates=["date"]).set_index("date").pre
    return m.resample("MS").sum(min_count=25).loc[COMMON[0]:COMMON[1]]


def event_pressures(p, pet, bid, source):
    """SPEI-3 events and pressures with a 2000-2019 climatology and standardization, identical for both sources."""
    spei = standardize((p - pet).rolling(3).sum())
    dp, de = climatology(p, COMMON) - p, pet - climatology(pet, COMMON)
    rows = []
    for e in events(spei.dropna()):
        left = e["start"] - pd.DateOffset(months=2)
        x, z = dp.loc[left:e["end"]], de.loc[left:e["end"]]
        if x.isna().any() or z.isna().any() or left < p.index.min():
            continue
        rows.append({"basin": bid, "source": source, "year": e["start"].year, "exposure_months": len(x),
                     **pressure_parts(x.values, z.values)})
    return rows


def station_decomposition(forcing):
    rows, coverage = [], []
    for bid, c in forcing.groupby("basin"):
        c = c.set_index("date").sort_index()
        attr = json.loads((HYD / bid / "attributes.json").read_text())
        cm_p = (c.prec * 86400 * c.index.days_in_month).loc[COMMON[0]:COMMON[1]]
        cm_pet = cmfd_variants(c, attr["lat"], attr["elev"])["cmfd_fao_rnl"].clip(lower=0).loc[COMMON[0]:COMMON[1]]
        st = pd.concat([station_precipitation(bid).rename("p"), station_et0(bid).rename("pet")], axis=1)
        st = st.reindex(cm_p.index)
        complete = st.notna().all(axis=1)
        coverage.append({"basin": bid, "complete_months": int(complete.sum())})
        if complete.sum() < 0.9 * len(st):
            continue
        # CMFD is masked to the same months so that both sources see identical gaps.
        mask = ~complete
        rows += event_pressures(st.p.mask(mask), st.pet.mask(mask), bid, "station")
        rows += event_pressures(cm_p.mask(mask), cm_pet.mask(mask), bid, "cmfd")
    f = pd.DataFrame(rows)
    by = f.groupby(["source", "basin", "year"]).agg(demand=("demand_pressure_mm", "sum"), supply=("supply_pressure_mm", "sum"),
                                                   gross=("gross_pressure_mm", "sum"), months=("exposure_months", "sum"))
    by["share"] = by.demand / by.gross
    annual = by.groupby(["source", "year"]).share.mean().unstack(0)
    per_month = by.groupby(["source", "basin"])[["demand", "supply", "months"]].sum()
    per_month = (per_month[["demand", "supply"]].div(per_month.months, axis=0)).groupby("source").mean()
    summary = []
    for s in ("cmfd", "station"):
        a = annual[s].dropna()
        summary.append({"source": s, "basins": int(f[f.source == s].basin.nunique()), "events": int((f.source == s).sum()),
                        "mean_share": a.mean(), "sen_slope_pp_per_decade": theilslopes(a.values, a.index)[0] * 1000,
                        "demand_per_month": per_month.loc[s, "demand"], "supply_per_month": per_month.loc[s, "supply"]})
    out = pd.DataFrame(summary)
    out["annual_share_correlation"] = annual.cmfd.corr(annual.station)
    return out, annual.reset_index(), pd.DataFrame(coverage)


def annual_trend(series):
    a = series.loc["1961":"2024"].resample("YS").sum()
    return theilslopes(a.values, a.index.year)[0] * 10


def pet_interventions(forcing):
    """Temperature contribution to the 1961-2024 PET trend with specific humidity or relative humidity held."""
    rows = []
    for bid, c in forcing.groupby("basin"):
        c = c.set_index("date").sort_index()
        attr = json.loads((HYD / bid / "attributes.json").read_text())
        actual, scenarios, _ = forcing_scenarios(c, attr)
        modified = c.copy()
        modified["temp"] = remove_trend(c.temp)[0]
        fixed_q = cmfd_variants(modified, attr["lat"], attr["elev"])["cmfd_fao_rnl"].clip(lower=0)
        total = annual_trend(actual.pet)
        rows.append({"basin": bid, "pet_trend": total,
                     "temperature_fixed_specific_humidity": total - annual_trend(fixed_q),
                     "temperature_fixed_relative_humidity": total - annual_trend(scenarios["pet_rh"][0])})
    return pd.DataFrame(rows)


def elevation_split(n_boot=2000, seed=42):
    """Recent (1995-2024) scenario minus factual differences for catchments at or above and below 2500 m."""
    a = pd.read_csv(PROC / "counterfactual_annual.csv", dtype={"basin": str})
    a["basin"] = a.basin.str.zfill(4)
    elev = pd.read_csv(PROC / "mechanism_events.csv", dtype={"basin": str}).groupby("basin").elev_km.first()
    elev.index = elev.index.str.zfill(4)
    a["high"] = a.basin.map(elev) >= 2.5
    metrics = ["q", "snow", "melt", "ssmi_drought", "sri_drought"]
    actual = a[a.scenario == "factual"].drop(columns="scenario")
    rows = []
    for scenario in ("snow_temperature", "pet_rh", "combined_rh"):
        paired = a[a.scenario == scenario].merge(actual, on=["basin", "year", "season", "high"], suffixes=("_cf", "_actual"))
        for high, label in ((True, ">=2500 m"), (False, "<2500 m")):
            for season in ("DJF", "MAM", "JJA", "SON"):
                g = paired[paired.year.between(1995, 2024) & (paired.season == season) & (paired.high == high)].reset_index(drop=True)
                d = np.column_stack([g[f"{m}_cf"] - g[f"{m}_actual"] for m in metrics])
                rng = np.random.default_rng(seed)
                boots = np.array([np.average(d, weights=block_weights(g, rng), axis=0) for _ in range(n_boot)])
                lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
                for i, m in enumerate(metrics):
                    rows.append({"scenario": scenario, "elevation": label, "season": season, "metric": m,
                                 "basins": g.basin.nunique(), "factual_mean": g[f"{m}_actual"].mean(),
                                 "difference": d[:, i].mean(), "lo": lo[i], "hi": hi[i]})
    return pd.DataFrame(rows)


def main():
    forcing = pd.read_csv(PROC / "cmfd_basin_monthly.csv", dtype={"basin": str}, parse_dates=["date"])
    forcing["basin"] = forcing.basin.str.zfill(4)

    s, annual, coverage = station_decomposition(forcing)
    s.to_csv(PROC / "revision_station_pressure.csv", index=False)
    annual.to_csv(PROC / "revision_station_pressure_annual.csv", index=False)
    coverage.to_csv(PROC / "revision_station_coverage.csv", index=False)
    print("Station vs CMFD pressure decomposition, 2000-2019:\n" + s.round(3).to_string(index=False), flush=True)

    p = pet_interventions(forcing)
    p.to_csv(PROC / "revision_pet_interventions.csv", index=False)
    print("\nPET trend and temperature contributions, mm per decade (basin median):\n"
          + p.drop(columns="basin").median().round(2).to_string(), flush=True)

    e = elevation_split()
    e.to_csv(PROC / "revision_elevation_split.csv", index=False)
    print("\nElevation split, 1995-2024:\n" + e[e.metric.isin(["q", "snow", "melt"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
