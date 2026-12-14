"""Outcome-independent clustering and PC1 of patient-level FDC–NT features."""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


_SILHOUETTE_LIMIT = 3000
_SUBSAMPLE_FRACTION = 0.8


def _clustering_options(args, n):
    kmax = args.kmax
    requested_k = args.k
    fraction = args.min_cluster_fraction
    if not 2 <= kmax < n:
        raise ValueError(f"Require 2 <= kmax < number of complete patients (n={n}).")
    if requested_k is not None and not 2 <= requested_k <= kmax:
        raise ValueError("The selected K must be between 2 and kmax.")
    if not 0 < fraction < 0.5:
        raise ValueError("The minimum cluster fraction must be greater than 0 and smaller than 0.5.")
    if args.resamples < 0:
        raise ValueError("The number of stability resamples must be nonnegative.")
    if not 0 <= args.seed < 2**32:
        raise ValueError("The random seed must be between 0 and 2**32 - 1.")


def _kmeans_grid(values, args, silhouette_rows):
    models, rows = {}, []
    n = len(values)
    unique_n = len(np.unique(values, axis=0))
    for k in range(2, args.kmax + 1):
        row = {
            "k": k, "status": "ok", "eligible": False, "silhouette": np.nan,
            "silhouette_n": len(silhouette_rows), "n_clusters_found": np.nan,
            "min_cluster_n": np.nan, "min_cluster_fraction": np.nan, "cluster_sizes": "", "inertia": np.nan,
        }
        rows.append(row)
        if unique_n < k:
            row["status"] = "fewer_distinct_feature_rows_than_k"
            continue

        # Distinct but numerically coincident centers are handled by the size checks below.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = KMeans(n_clusters=k, n_init=20, random_state=args.seed).fit(values)
        labels = model.labels_
        sizes = np.bincount(labels, minlength=k)
        row.update(
            n_clusters_found=int(np.count_nonzero(sizes)),
            min_cluster_n=int(sizes.min()),
            min_cluster_fraction=float(sizes.min() / n),
            cluster_sizes=";".join(map(str, sorted(sizes, reverse=True))),
            inertia=float(model.inertia_),
        )
        sample_labels = labels[silhouette_rows]
        if len(np.unique(sample_labels)) != k or len(sample_labels) <= k:
            row["status"] = "silhouette_sample_missing_or_undersized_cluster"
            continue
        row["silhouette"] = float(silhouette_score(values[silhouette_rows], sample_labels))
        if row["min_cluster_fraction"] < args.min_cluster_fraction:
            row["status"] = "cluster_below_minimum_fraction"
            continue
        row["eligible"] = True
        models[k] = model
    return models, pd.DataFrame(rows)


def _stability(values, reference_models, args, rng):
    """Compare refits with the full-fit labels on omitted patients."""
    rows = []
    sample_n = int(len(values) * _SUBSAMPLE_FRACTION)
    for repeat in range(1, args.resamples + 1):
        perm = rng.permutation(len(values))
        sampled, omitted = perm[:sample_n], perm[sample_n:]
        scaler = StandardScaler().fit(values[sampled])
        train = scaler.transform(values[sampled])
        test = scaler.transform(values[omitted])
        unique_n = len(np.unique(train, axis=0))
        repeat_seed = int(rng.integers(0, 2**32))
        for k, reference in reference_models.items():
            row = {
                "k": k, "resample": repeat, "n_refit": sample_n, "n_held_out": len(omitted),
                "ari_held_out": np.nan, "status": "ok",
            }
            rows.append(row)
            if unique_n < k or len(omitted) < 3:
                row["status"] = "insufficient_distinct_refit_or_held_out_rows"
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = KMeans(n_clusters=k, n_init=10, random_state=repeat_seed).fit(train)
            if len(np.unique(model.labels_)) != k:
                row["status"] = "collapsed_refit_clusters"
                continue
            predicted = model.predict(test)
            expected = reference.labels_[omitted]
            if not (2 <= len(np.unique(expected)) < len(omitted)):
                row["status"] = "uninformative_reference_labels_on_holdout"
                continue
            row["ari_held_out"] = float(adjusted_rand_score(expected, predicted))

    columns = ["k", "resample", "n_refit", "n_held_out", "ari_held_out", "status"]
    return pd.DataFrame(rows, columns=columns).astype({"ari_held_out": float})


def _mixture_grid(values, args):
    rows = []
    for k in range(1, args.kmax + 1):
        row = {"k": k, "covariance_type": "full", "bic": np.nan, "converged": False,
               "min_weight": np.nan, "status": "ok"}
        rows.append(row)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = GaussianMixture(n_components=k, covariance_type="full", n_init=3, max_iter=300,
                                        reg_covar=1e-6, random_state=args.seed).fit(values)
            row.update(bic=float(model.bic(values)), converged=bool(model.converged_),
                       min_weight=float(model.weights_.min()),
                       status="ok" if model.converged_ else "not_converged")
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            row["status"] = f"fit_failed: {exc}"
    table = pd.DataFrame(rows)
    valid = table["converged"] & np.isfinite(table["bic"])
    table["delta_bic_from_converged_minimum"] = (table["bic"] - table.loc[valid, "bic"].min()).where(valid)
    return table


def _oriented_pc1(values):
    pca = PCA(n_components=1, svd_solver="full").fit(values)
    weights = pca.components_[0].copy()
    anchor = float(weights.sum())
    rule = "positive_sum_of_loadings"
    if abs(anchor) <= 1e-12:
        anchor = float(weights[np.flatnonzero(np.abs(weights) > 1e-12)[0]])
        rule = "positive_first_nonzero_loading"
    if anchor < 0:
        weights *= -1
    raw = (values - pca.mean_) @ weights
    mean, scale = float(raw.mean()), float(raw.std(ddof=1))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("PC1 has no finite positive sample standard deviation.")
    return (raw - mean) / scale, {
        "feature_means_in_standardized_matrix": pca.mean_.tolist(),
        "weights": weights.tolist(), "score_mean": mean, "score_sd_ddof1": scale,
        "explained_variance_ratio": float(pca.explained_variance_ratio_[0]), "sign_rule": rule,
    }


def _centers_and_labels(features, model, scaler, pc1):
    # Number clinical groups using imaging PC1 alone. This keeps names independent of mRS.
    means = [float(pc1[model.labels_ == raw].mean()) for raw in range(model.n_clusters)]
    ordered = sorted(range(model.n_clusters), key=lambda raw: (means[raw], raw))
    labels = np.empty(model.n_clusters, dtype=int)
    labels[ordered] = np.arange(1, model.n_clusters + 1)
    raw_centers = scaler.inverse_transform(model.cluster_centers_)
    centers, sizes = [], []
    for raw in ordered:
        n = int(np.count_nonzero(model.labels_ == raw))
        cluster_info = {"cluster": int(labels[raw]), "n": n, "fraction": n / len(features), "mean_pc1": means[raw]}
        sizes.append(cluster_info)
        for column, standardized, units in zip(features.columns, model.cluster_centers_[raw], raw_centers[raw]):
            centers.append({**cluster_info, "feature": column, "center_standardized": float(standardized),
                            "center_in_input_units": float(units)})
    assignments = pd.DataFrame({"cluster": labels[model.labels_], "pc1": pc1}, index=features.index.copy())
    return assignments, pd.DataFrame(centers), sizes, labels.tolist()


def fit_clusters(features, args, out_dir):
    """Fit C3 subgroups using only the complete imaging feature matrix."""
    if not features.index.is_unique or features.index.hasnans or not features.columns.is_unique:
        raise ValueError("Clustering requires unique nonmissing patient IDs and unique feature columns.")
    values = features.to_numpy(dtype=float)
    if values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("Clustering requires at least two fully observed finite features.")
    _clustering_options(args, len(values))
    if np.any(np.ptp(values, axis=0) == 0):
        raise ValueError("Clustering features include a constant column. Review the selected imaging features.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = np.sort(rng.choice(len(values), size=min(len(values), _SILHOUETTE_LIMIT), replace=False))

    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(values)
        standardized = scaler.transform(values)
        models, candidates = _kmeans_grid(standardized, args, rows)
        if not models or (args.k is not None and args.k not in models):
            candidates.to_csv(out_dir / "cluster_kmeans_metrics.csv", index=False)
            raise ValueError("No eligible K for the requested rule. See cluster_kmeans_metrics.csv.")
        best = candidates.loc[candidates["eligible"]].sort_values(["silhouette", "k"], ascending=[False, True])
        selected_k = int(best.iloc[0]["k"]) if args.k is None else args.k
        stability = _stability(values, models, args, rng)
        valid = stability.loc[stability["status"].eq("ok")].groupby("k")["ari_held_out"]
        summary = valid.agg(stability_n="count", stability_mean_ari="mean", stability_median_ari="median")
        summary["stability_q05_ari"] = valid.quantile(0.05)
        candidates = candidates.merge(summary, on="k", how="left")
        candidates["stability_n"] = candidates["stability_n"].fillna(0).astype(int)
        candidates["selected"] = candidates["k"].eq(selected_k)
        candidates.to_csv(out_dir / "cluster_kmeans_metrics.csv", index=False)
        stability.to_csv(out_dir / "cluster_stability_resamples.csv", index=False)

        gmm_best = None
        if not args.skip_gmm:
            mixture = _mixture_grid(standardized, args)
            mixture.to_csv(out_dir / "cluster_gmm_bic.csv", index=False)
            converged = mixture.loc[mixture["converged"] & np.isfinite(mixture["bic"])]
            if not converged.empty:
                gmm_best = int(converged.loc[converged["bic"].idxmin(), "k"])

        pc1, pc1_meta = _oriented_pc1(standardized)
        selected = models[selected_k]
        assignments, centers, sizes, label_map = _centers_and_labels(features, selected, scaler, pc1)
        centers.to_csv(out_dir / "cluster_centers.csv", index=False)

    rule = "prespecified_k" if args.k is not None else "highest_silhouette_among_eligible_k_then_smallest_k"
    frozen = {
        "schema_version": 1, "feature_columns": list(features.columns),
        "standard_scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "kmeans": {"n_clusters": selected_k, "centers_standardized_model_order": selected.cluster_centers_.tolist(),
                   "cluster_labels_model_order": label_map, "cluster_numbering": "ascending_cluster_mean_pc1"},
        "pc1": pc1_meta, "seed": args.seed, "selection_rule": rule,
    }
    (out_dir / "frozen_cluster_model.json").write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    selected_metrics = candidates.loc[candidates["selected"]].iloc[0]
    mean_ari = selected_metrics["stability_mean_ari"]
    audit = {
        "selected_k": selected_k, "selection_rule": rule, "n_clustered": len(assignments),
        "n_features": len(features.columns), "min_cluster_fraction": args.min_cluster_fraction,
        "silhouette": float(selected_metrics["silhouette"]), "silhouette_n": len(rows),
        "stability_resamples_requested": args.resamples, "stability_n_successful": int(selected_metrics["stability_n"]),
        "stability_mean_held_out_ari": float(mean_ari) if np.isfinite(mean_ari) else None,
        "gmm_best_converged_bic_k": gmm_best, "gmm_skipped": bool(args.skip_gmm),
        "pc1_explained_variance_ratio": pc1_meta["explained_variance_ratio"], "clusters": sizes,
    }
    return assignments, audit
