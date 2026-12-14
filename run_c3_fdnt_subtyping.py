#!/usr/bin/env python3
"""Cluster C3 patient-level FDC–NT features and compare follow-up mRS by cluster."""
from __future__ import annotations

import argparse
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys


for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np

from c3_subtype_cluster import fit_clusters
from c3_subtype_inputs import load_inputs
from c3_subtype_stats import analyze_mrs


SOURCE_RUN = Path('/data02/linzhenzong/GB2/Pan-neuro/C3_CV/results_c3_7582/run_20261213_154153')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=SOURCE_RUN, help='Successful expanded C3 run directory.')
    parser.add_argument('--pipeline-status', type=Path, help='Explicit successful script-34 pipeline_status.json.')
    parser.add_argument('--expected-count', type=int, default=7582, help='Expected unique IDs in the C3 clinical roster.')
    parser.add_argument('--features', choices=('fixed9', 'all13'), default='fixed9')
    feature_input = parser.add_mutually_exclusive_group()
    feature_input.add_argument('--feature-csv', type=Path, help='Explicit patient-level FDC–NT Fisher Z CSV.')
    feature_input.add_argument('--analysis17-variant', choices=('within', 'volume', 'within_volume'),
                               help='Use one Analysis17 C3 patient_scores.csv instead of the standard ABS visits.')
    parser.add_argument('--feature-id-col', help='Patient ID header override for --feature-csv.')
    parser.add_argument('--analysis17-entry', choices=('fixed9', 'union13'), default='fixed9')
    parser.add_argument('--analysis17-stage', choices=('pilot', 'run', 'cv', 'spatial'), default='run')
    parser.add_argument('--analysis17-root', type=Path, help='Override the Analysis17 result directory.')
    parser.add_argument('--k', type=int, help='Prespecify K. Default selects the highest eligible silhouette.')
    parser.add_argument('--kmax', type=int, default=6)
    parser.add_argument('--min-cluster-fraction', type=float, default=0.05)
    parser.add_argument('--resamples', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261213)
    parser.add_argument('--skip-gmm', action='store_true', help='Skip the supplemental K=1..Kmax GMM BIC diagnostic.')
    parser.add_argument('--out-dir', type=Path, help='New result folder. Defaults to a timestamped folder in the source run.')
    parser.add_argument('--check-only', action='store_true', help='Audit inputs and eligible subjects without fitting or writing results.')
    args = parser.parse_args()
    if args.expected_count < 1 or args.kmax < 2 or (args.k is not None and not 2 <= args.k <= args.kmax):
        parser.error('Require --expected-count >= 1 and 2 <= --k <= --kmax when K is prespecified.')
    if args.resamples < 0 or not 0 <= args.seed < 2**32 or not 0 < args.min_cluster_fraction <= 0.5:
        parser.error('Check --resamples, --seed, and --min-cluster-fraction.')
    if args.feature_id_col and not args.feature_csv:
        parser.error('--feature-id-col requires --feature-csv.')
    if args.analysis17_root and not args.analysis17_variant:
        parser.error('--analysis17-root requires --analysis17-variant.')
    return args


def audit_inputs(features, visits, clinical_ids, new_ids, details):
    if not features.index.is_unique or not features.index.isin(clinical_ids).all():
        raise ValueError('Feature rows must have unique patient IDs from the archived clinical roster.')
    complete = np.isfinite(features.to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    usable = features.loc[complete].sort_index()
    present_new = int(features.index.isin(new_ids).sum())
    complete_new = int(usable.index.isin(new_ids).sum())
    visit_counts = {}
    for tag, frame in visits.items():
        valid = frame[f'{tag}_mrs'].isin(range(7))
        has_features = frame.index.isin(usable.index)
        visit_counts[tag] = {
            'n_valid_mrs': int(valid.sum()),
            'n_valid_mrs_and_cluster_features': int((valid & has_features).sum()),
            'n_new_valid_mrs_and_cluster_features': int((valid & has_features & frame.index.isin(new_ids)).sum()),
        }
    details = {**details, 'cluster_coverage': {
        'n_clinical': len(clinical_ids), 'n_clinical_new': len(new_ids), 'n_matched_feature_ids': len(features),
        'n_complete_features': len(usable), 'n_ids_missing_features': len(clinical_ids) - len(features),
        'n_incomplete_feature_rows': len(features) - len(usable), 'n_matched_feature_ids_new': present_new,
        'n_complete_features_new': complete_new, 'mrs_coverage': visit_counts,
    }}
    print(f"Feature source: {details['feature_source']}", flush=True)
    print(f'Clinical N={len(clinical_ids)}, matched features={len(features)}, complete features={len(usable)}, '
          f'new subjects with complete features={complete_new}/{len(new_ids)}', flush=True)
    for tag, row in visit_counts.items():
        print(f'{tag}: valid mRS and complete features={row["n_valid_mrs_and_cluster_features"]}, '
              f'new={row["n_new_valid_mrs_and_cluster_features"]}', flush=True)
    if usable.empty or (new_ids and complete_new == 0):
        raise ValueError('Chosen feature source has no usable rows for the newly added C3 subjects.')
    return usable, details


def write_manifest(path, manifest):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False, default=str) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def run(args):
    os.umask(0o077)
    features, visits, clinical_ids, new_ids, provenance = load_inputs(args)
    features, provenance = audit_inputs(features, visits, clinical_ids, new_ids, provenance)
    if args.check_only:
        print('Input audit complete.', flush=True)
        return 0

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    default_out = args.source_run.expanduser().resolve() / 'FDNT_subtyping' / f'run_{stamp}'
    out = (args.out_dir or default_out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest_path = out / 'subtyping_manifest.json'
    manifest = {'status': 'started', 'source_run': str(args.source_run.expanduser().resolve()),
                'options': vars(args), 'inputs': provenance,
                'packages': {name: version(name) for name in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'statsmodels')}}
    write_manifest(manifest_path, manifest)
    print(f'Output directory: {out}', flush=True)
    try:
        assignments, clustering = fit_clusters(features, args, out)
        if not assignments.index.equals(features.index):
            raise ValueError('Cluster assignment IDs differ from the ordered feature roster.')
        assignments = assignments.assign(new_subject=assignments.index.isin(new_ids))
        assignments.rename_axis('id').reset_index().to_csv(out / 'cluster_membership.csv', index=False,
                                                            encoding='utf-8-sig')
        manifest['clustering'] = clustering
        write_manifest(manifest_path, manifest)
        print(f'Cluster results: {clustering}', flush=True)
        manifest['mrs'] = analyze_mrs(visits, assignments, out, provenance['covariates'])
        manifest['status'] = 'complete'
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        write_manifest(manifest_path, manifest)
        raise
    write_manifest(manifest_path, manifest)
    print(f'Completed: {manifest_path}', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(run(parse_args()))
    except (OSError, ImportError, KeyError, ValueError) as exc:
        print(f'C3 FDC–NT subtyping: {exc}', file=sys.stderr, flush=True)
        sys.exit(2)
