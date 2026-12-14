"""Compare mRS by a preselected FDC–NT clustering, one follow-up at a time."""

from itertools import combinations
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2, kruskal, mannwhitneyu, norm
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests


TAGS = ("m3", "m6", "m12")
CONTINUOUS = {"age", "a_nihss", "log_volume", "cst_load(%)", "mean_fdc", "mean_sdc"}
CATEGORICAL = {"gender", "h_mrs", "h_stroke", "d_hypt", "d_diab", "d_lipid"}
Z95 = norm.ppf(0.975)


def _holm(table, families=()):
    """Keep unestimable tests in the planned Holm family with p=1 internally."""
    table = table.copy()
    table["p_holm"] = np.nan
    groups = (table.groupby(list(families), sort=False).groups.values() if families else [table.index])
    for rows in groups:
        raw = table.loc[rows, "p_value"]
        if not raw.empty:
            adjusted = pd.Series(multipletests(raw.fillna(1.0), method="holm")[1], index=rows)
            table.loc[rows, "p_holm"] = adjusted.where(raw.notna())
    return table


def _numeric(values):
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _prepare(frame, tag, covariates, assignments):
    outcome = f"{tag}_mrs"
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError(f"{tag}: follow-up requires unique, nonmissing patient IDs")
    joined = frame[[outcome, *covariates]].join(assignments[["cluster", "pc1"]], how="inner", validate="one_to_one")
    numeric_mrs = _numeric(joined[outcome])
    joined["mrs"] = numeric_mrs.where(numeric_mrs.isin(range(7)))
    for name in covariates:
        if name in CONTINUOUS:
            joined[name] = _numeric(joined[name])
        else:
            labels = joined[name].astype("string").str.strip()
            joined[name] = labels.where(labels.ne(""))
    valid = joined.dropna(subset=["mrs"])
    complete = valid.dropna(subset=[*covariates, "pc1"])
    return joined, valid, complete


def _distributions(tag, joined, complete, clusters, cluster_totals):
    rows = []
    for cluster in clusters:
        selected = joined.loc[joined.cluster.eq(cluster), "mrs"]
        counts = selected.value_counts()
        quartiles = selected.quantile([0.25, 0.5, 0.75])
        rows.append({
            "timepoint": tag, "cluster": cluster, "n_assigned": int(cluster_totals[cluster]),
            "n_followup_roster": len(selected), "n_valid_mrs": int(selected.notna().sum()),
            "n_no_valid_mrs_in_roster": int(selected.isna().sum()),
            "n_adjusted_complete": int(complete.cluster.eq(cluster).sum()),
            "q1": quartiles.loc[0.25], "median": quartiles.loc[0.5], "q3": quartiles.loc[0.75],
            **{f"n_mrs_{level}": int(counts.get(level, 0)) for level in range(7)},
        })
    return rows


def _unadjusted(tag, valid, clusters):
    samples = {cluster: valid.loc[valid.cluster.eq(cluster), "mrs"].to_numpy(float) for cluster in clusters}
    global_row = dict(timepoint=tag, test="kruskal_wallis", n=len(valid), n_clusters=len(clusters),
                      df=len(clusters) - 1, h_statistic=np.nan, p_value=np.nan, status="ok", reason="")
    if min(map(len, samples.values())) < 5:
        global_row.update(status="not_estimable", reason="At least one group has fewer than five observed mRS values")
    elif valid.mrs.nunique() == 1:
        global_row.update(h_statistic=0.0, p_value=1.0, status="all_equal")
    else:
        test = kruskal(*samples.values())
        global_row.update(h_statistic=float(test.statistic), p_value=float(test.pvalue))

    pairs = []
    for first, second in combinations(clusters, 2):
        a, b = samples[first], samples[second]
        row = dict(timepoint=tag, test="mann_whitney_u", cluster_a=first, cluster_b=second,
                   n_a=len(a), n_b=len(b), u_statistic=np.nan, rank_biserial_a_minus_b=np.nan,
                   p_value=np.nan, status="ok", reason="")
        if min(len(a), len(b)) < 5:
            row.update(status="not_estimable", reason="At least one group has fewer than five observed mRS values")
        else:
            test = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
            row.update(u_statistic=float(test.statistic), p_value=float(test.pvalue),
                       rank_biserial_a_minus_b=2 * float(test.statistic) / (len(a) * len(b)) - 1)
        pairs.append(row)
    return global_row, pairs


def _clinical_design(sample, covariates):
    if sample.empty:
        raise ValueError("No complete adjusted cases")
    pieces = []
    for name in covariates:
        values = sample[name]
        if values.nunique() < 2:
            raise ValueError(f"No variation in adjustment variable {name}")
        if name in CONTINUOUS:
            numbers = values.astype(float)
            pieces.append(((numbers - numbers.mean()) / numbers.std(ddof=1)).rename(name))
        else:
            pieces.append(pd.get_dummies(values.astype("category"), prefix=name, drop_first=True, dtype=float))
    return pd.concat(pieces, axis=1)


def _fit_ordinal(y, x):
    if len(y) < max(20, x.shape[1] + 5) or y.nunique() < 2:
        raise ValueError("Insufficient patients or observed mRS levels")
    # Thresholds serve as intercepts. The centered design must have full rank.
    matrix = x.to_numpy(dtype=float)
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix - matrix.mean(axis=0)) != x.shape[1]:
        raise ValueError("Nonfinite design or collinearity among model terms")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = OrderedModel(y, x, distr="logit").fit(method="bfgs", maxiter=500, disp=False)
    messages = sorted({str(event.message) for event in caught})
    if not fit.mle_retvals.get("converged", False) or not np.isfinite(fit.llf):
        raise ValueError("Proportional-odds model failed to converge. " + " | ".join(messages))
    return fit, messages


def _unavailable_effect(reason):
    return dict(beta=np.nan, se=np.nan, odds_ratio_higher_mrs=np.nan, ci95_low=np.nan, ci95_high=np.nan,
                p_value=np.nan, status="not_estimable", reason=reason)


def _wald_effect(beta, se):
    if np.isfinite([beta, se]).all() and se > 0:
        with np.errstate(over="ignore", under="ignore"):
            odds = np.exp([beta, beta - Z95 * se, beta + Z95 * se])
        if np.isfinite(odds).all() and (odds > 0).all():
            return dict(beta=beta, se=se, odds_ratio_higher_mrs=odds[0], ci95_low=odds[1],
                        ci95_high=odds[2], p_value=float(2 * norm.sf(abs(beta / se))), status="ok", reason="")
    return _unavailable_effect("Nonfinite coefficient, standard error, or odds ratio")


def _std_errors(fit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        errors = fit.bse
    return errors, [str(w.message) for w in caught]


def _ordinal(tag, complete, covariates, clusters):
    terms = {cluster: f"cluster_{cluster}" for cluster in clusters[1:]}
    terms_x = pd.DataFrame({name: complete.cluster.eq(k).astype(float) for k, name in terms.items()}, index=complete.index)
    rows, contrasts = [], []
    y = complete.mrs.astype(int)
    models = ("adjusted", "adjusted_plus_pc1")
    pc1_effect = dict(timepoint=tag, model="clinical_adjusted_pc1", term="pc1", n_complete=len(complete),
                      **_unavailable_effect("PC1 model not fitted"))
    try:
        if set(complete.cluster) != set(clusters):
            raise ValueError("Not all clusters have complete adjusted cases")
        base = _clinical_design(complete, covariates)
        design_reason = ""
    except (ValueError, np.linalg.LinAlgError) as exc:
        base = None
        design_reason = str(exc)

    for specification in models:
        row = dict(timepoint=tag, model=specification, primary=(specification == "adjusted"),
                   n_complete=len(complete), n_clusters=int(complete.cluster.nunique()), n_mrs_levels=int(y.nunique()),
                   df=len(terms), lrt_chi2=np.nan, aic_base=np.nan, aic_cluster=np.nan, p_value=np.nan,
                   status="ok", reason="", warnings="")
        estimates = []
        try:
            if design_reason:
                raise ValueError(design_reason)
            reduced_x = base if specification == "adjusted" else base.assign(pc1=complete.pc1)
            full_x = reduced_x.join(terms_x)
            reduced, w0 = _fit_ordinal(y, reduced_x)
            if specification == "adjusted_plus_pc1":
                errors, cov_warnings = _std_errors(reduced)
                pc1_effect.update(_wald_effect(float(reduced.params["pc1"]), float(errors["pc1"])),
                                  warnings=" | ".join(sorted(set(w0 + cov_warnings))))
            full, w1 = _fit_ordinal(y, full_x)
            lr = 2.0 * (float(full.llf) - float(reduced.llf))
            if lr < -1e-4:
                raise ValueError("Nested fit returned lower likelihood for the expanded model")
            lr = max(lr, 0.0)
            row.update(lrt_chi2=lr, aic_base=float(reduced.aic), aic_cluster=float(full.aic),
                       p_value=float(chi2.sf(lr, len(terms))), warnings=" | ".join(sorted(set(w0 + w1))))
            errors, cov_warnings = _std_errors(full)
            row["warnings"] = " | ".join(sorted(set(w0 + w1 + cov_warnings)))
            for cluster, name in terms.items():
                estimates.append(dict(cluster=cluster, **_wald_effect(float(full.params[name]), float(errors[name]))))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
            row.update(status="not_estimable", reason=str(exc), lrt_chi2=np.nan, p_value=np.nan)
            estimates = [dict(cluster=cluster, **_unavailable_effect(str(exc))) for cluster in terms]
            if specification == "adjusted_plus_pc1" and pc1_effect["reason"] == "PC1 model not fitted":
                pc1_effect.update(reason=str(exc))

        rows.append(row)
        contrasts.extend(dict(timepoint=tag, model=specification, reference_cluster=clusters[0],
                              n_complete=len(complete), n_in_cluster=int(complete.cluster.eq(estimate["cluster"]).sum()),
                              n_in_reference=int(complete.cluster.eq(clusters[0]).sum()), **estimate)
                         for estimate in estimates)
    return rows, contrasts, pc1_effect


def analyze_mrs(visit_frames, assignments, out_dir, covariates):
    """Save distributions, rank tests, and adjusted proportional-odds models.

    All fits use the preselected cluster assignments. The two adjusted variants
    share one complete-case sample per visit, including the continuous PC1.
    """
    covariates = list(covariates)
    if len(covariates) != 12 or set(covariates) != CONTINUOUS | CATEGORICAL:
        raise ValueError("The mRS analysis requires the 12 C3 adjustment variables")
    if not assignments.index.is_unique or assignments.index.hasnans:
        raise ValueError("The cluster table must have unique, nonmissing patient IDs")
    assignments = assignments.copy()
    labels = _numeric(assignments["cluster"])
    scores = _numeric(assignments["pc1"])
    if labels.empty or labels.isna().any() or (labels % 1 != 0).any() or scores.isna().any():
        raise ValueError("Cluster labels must be integers and PC1 must be finite")
    assignments["cluster"] = labels.astype(int)
    assignments["pc1"] = scores.astype(float)
    clusters = sorted(assignments.cluster.unique())
    if len(clusters) < 2 or clusters != list(range(1, len(clusters) + 1)):
        raise ValueError("The cluster table must contain consecutive labels from 1 to K")
    totals = assignments.cluster.value_counts()

    dist, global_tests, pairwise, ordinal, contrasts, pc1_effects = [], [], [], [], [], []
    for tag in TAGS:
        joined, valid, complete = _prepare(visit_frames[tag], tag, covariates, assignments)
        dist.extend(_distributions(tag, joined, complete, clusters, totals))
        global_row, pairs = _unadjusted(tag, valid, clusters)
        global_tests.append(global_row)
        pairwise.extend(pairs)
        adjusted_rows, adjusted_contrasts, pc1_effect = _ordinal(tag, complete, covariates, clusters)
        ordinal.extend(adjusted_rows)
        contrasts.extend(adjusted_contrasts)
        pc1_effects.append(pc1_effect)

    tables = {
        "mrs_by_cluster.csv": pd.DataFrame(dist),
        "mrs_unadjusted_global.csv": _holm(pd.DataFrame(global_tests)),
        "mrs_unadjusted_pairwise.csv": _holm(pd.DataFrame(pairwise)),
        "mrs_ordinal_global.csv": _holm(pd.DataFrame(ordinal), ("model",)),
        "mrs_ordinal_contrasts.csv": _holm(pd.DataFrame(contrasts), ("model",)),
        "mrs_pc1_effect.csv": _holm(pd.DataFrame(pc1_effects)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, table in tables.items():
        table.to_csv(out_dir / filename, index=False, encoding="utf-8-sig")
    return {
        "n_valid_mrs_by_visit": {r["timepoint"]: r["n"] for r in global_tests},
        "n_complete_adjusted_by_visit": {r["timepoint"]: r["n_complete"] for r in ordinal if r["primary"]},
        "adjusted_global_status": {r["timepoint"]: r["status"] for r in ordinal if r["primary"]},
        "pc1_sensitivity_global_status": {r["timepoint"]: r["status"] for r in ordinal if not r["primary"]},
        "pc1_effect_status": {r["timepoint"]: r["status"] for r in pc1_effects},
        "proportional_odds_assumption": "not_formally_tested",
    }
