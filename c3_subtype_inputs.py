"""Read the archived 7582 C3 inputs and one outcome-independent feature matrix."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import pandas as pd

import cv_inputs
from c3_fixed9_atlas_inputs import ID_COLUMNS, _numeric, _parcel_means, _read_csv


TAGS = ('m3', 'm6', 'm12')
ROI_MEAN_METHOD = 'equal mean of 156 complete ROIs, including zero values'
PATH_FLAGS = {'clinical_csv1': 'clinical_model.csv', 'clinical_csv2': 'clinical_supplement.csv',
              'cst_load_csv': 'cst.csv'}
ID_ALIASES = ID_COLUMNS | {'code_n', '_merge_id'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def file_hash(path):
    with path.open('rb') as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def completed_stages(run, explicit):
    candidates = ([Path(explicit).expanduser().resolve(strict=True)] if explicit else
                  sorted(run.glob('logs_*/pipeline_status.json'), reverse=True))
    completed = {}
    for path in candidates:
        record = read_json(path)
        if record.get('check_only') or Path(record.get('run_dir', '.')).resolve() != run:
            continue
        for name in ('cv', 'full_pca'):
            stage = record.get('stages', {}).get(name, {})
            if stage.get('returncode') == 0:
                completed.setdefault(name, (stage, path))
        if len(completed) == 2:
            break
    missing = {'cv', 'full_pca'} - set(completed)
    if missing:
        raise ValueError(f"{explicit or run}: completed pipeline stage records missing for {', '.join(sorted(missing))}.")
    return completed


def parse_stage_inputs(cv_stage, pca_stage):
    common = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    cv_inputs.add_input_args(common)
    cv, _ = common.parse_known_args(cv_stage['arguments'])
    pca_inputs, _ = common.parse_known_args(pca_stage['arguments'])
    if vars(cv) != vars(pca_inputs):
        raise ValueError('Completed CV and full_pca stages have different clinical or visit inputs.')
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--sdc-mean-csv', type=Path, required=True)
    parser.add_argument('--sdc-mean-id-col')
    parser.add_argument('--sdc-mean-col')
    pca, _ = parser.parse_known_args(pca_stage['arguments'])
    return cv, pca


def verify_snapshot(run, cv, expected_count):
    folder = run / 'inputs'
    meta = read_json(folder / 'input_manifest.json')
    if meta['settings']['expected_count'] != expected_count:
        raise ValueError(f'Snapshot expected {meta["settings"]["expected_count"]} clinical patients, '
                         f'but --expected-count is {expected_count}.')
    locations = {**PATH_FLAGS, **{f'{tag}_fdnt': meta['visits'][tag] for tag in TAGS}}
    files = {}
    for flag, filename in locations.items():
        if Path(filename).name != filename:
            raise ValueError(f'Invalid prepared input filename: {filename!r}.')
        path = (folder / filename).resolve(strict=True)
        if path.parent != folder or Path(getattr(cv, flag)).expanduser().resolve() != path:
            raise ValueError(f'Archived {flag} does not refer to the selected run snapshot.')
        files[filename] = path
        setattr(cv, flag, str(path))

    files['new_ids.txt'] = folder / 'new_ids.txt'
    digests = {}
    for filename, path in files.items():
        digest = file_hash(path)
        if digest != meta['prepared_sha256'][filename]:
            raise ValueError(f'Prepared snapshot checksum mismatch: {path}.')
        digests[filename] = digest
    new = files['new_ids.txt'].read_text(encoding='utf-8').splitlines()
    if len(set(new)) != len(new) or len(new) != meta['n_new_ids']:
        raise ValueError('The number of unique new IDs does not match the prepared snapshot.')
    return set(new), digests


def use_patient_index(table, field, model, path):
    if field not in table:
        raise ValueError(f'{path}: ID column {field!r} is missing.')
    try:
        ids = pd.Index(model.normalize_id(table.pop(field)), name='id', dtype='string')
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f'{path}: the patient ID column must contain integer identifiers.') from exc
    if ids.hasnans or not ids.is_unique:
        raise ValueError(f'{path}: missing or duplicate normalized patient IDs.')
    table.index = ids
    return table


def load_mean_sdc(pca, full_manifest, model):
    path = pca.sdc_mean_csv.expanduser().resolve(strict=True)
    saved = full_manifest['mean_sdc']
    digest = file_hash(path)
    if digest != saved['sha256']:
        raise ValueError(f'4S156 mean SDC does not match the completed full_pca input checksum: {path}.')
    field = saved['id_column']
    method = saved['method']
    if (pca.sdc_mean_id_col and pca.sdc_mean_id_col.strip().lower() != field or
            pca.sdc_mean_col and pca.sdc_mean_col.strip().lower() != method):
        raise ValueError('The full_pca command and archive disagree on the 4S156 mean SDC column selection.')
    table = use_patient_index(_read_csv(path, allow_unnamed_id=True), field, model, path)
    values = (_parcel_means(table, path, 156).mean(axis=1, skipna=False) if method == ROI_MEAN_METHOD
              else _numeric(table[[method]], path)[method])
    return values.rename('mean_sdc'), {'path': str(path), 'sha256': digest, 'id_column': field, 'method': method}


def pooled_features(frames, features):
    visit_features = []
    for tag in TAGS:
        selected = frames[tag].loc[:, features].copy()
        selected.attrs = {}
        visit_features.append(selected.replace([np.inf, -np.inf], np.nan))
    grouped = pd.concat(visit_features).groupby(level=0, sort=True)
    lo = grouped.min().to_numpy(dtype=float, na_value=np.nan)
    hi = grouped.max().to_numpy(dtype=float, na_value=np.nan)
    agree = np.isclose(lo, hi, rtol=1e-7, atol=1e-9, equal_nan=True)
    if not agree.all():
        columns = np.asarray(features)[(~agree).any(axis=0)]
        raise ValueError(f'Conflicting finite FDC–NT values across C3 visits for {", ".join(columns)}.')
    return grouped.first()


def resolve_analysis17(args, run):
    entry = getattr(args, 'analysis17_entry', None) or 'fixed9'
    stage = getattr(args, 'analysis17_stage', None) or 'run'
    variant = getattr(args, 'analysis17_variant', None)
    if (entry not in ('fixed9', 'union13') or stage not in ('run', 'pilot', 'cv', 'spatial', 'audit') or
            variant not in ('within', 'volume', 'within_volume')):
        raise ValueError('Analysis17 selection requires fixed9/union13 and a supported stage and variant.')
    root = Path(getattr(args, 'analysis17_root', None) or run / 'analysis17_4S156').expanduser().resolve()
    marker = root / entry / f'latest_{stage}.json'
    latest = read_json(marker)
    if (latest.get('status') not in ('complete', 'partial_no_freeze') or latest.get('entry') != entry or
            latest.get('stage') != stage or 'C3' not in latest.get('cohorts', [])):
        raise ValueError(f'Analysis17 marker does not describe a completed C3 {entry}/{stage} output: {marker}.')
    stage_dir = Path(latest['path']).expanduser().resolve(strict=True)
    config = read_json(stage_dir.parent / 'model_manifest.json')
    if (latest != read_json(stage_dir / 'completed.json') or config.get('digest') != latest.get('digest') or
            Path(config.get('config', {}).get('source_run', '.')).resolve() != run):
        raise ValueError('Analysis17 marker, model manifest, and selected C3 source run do not match.')
    path = (stage_dir.parent / variant / 'C3' / 'patient_scores.csv').resolve(strict=True)
    return path, {'kind': 'analysis17_c3_patient_scores', 'entry': entry, 'variant': variant,
                  'stage': stage, 'run_digest': latest['digest'], 'marker': str(marker)}


def load_feature_table(args, run, features, frames, model):
    explicit = getattr(args, 'feature_csv', None)
    variant = getattr(args, 'analysis17_variant', None)
    if explicit and variant:
        raise ValueError('Choose --feature-csv or an Analysis17 variant.')
    if explicit:
        path = Path(explicit).expanduser().resolve(strict=True)
        meta = {'kind': 'explicit_patient_feature_csv'}
    elif variant:
        path, meta = resolve_analysis17(args, run)
    else:
        return pooled_features(frames, features), {'kind': 'pooled_4S156_ABS_visit_FisherZ'}

    table = _read_csv(path, allow_unnamed_id=True)
    override = getattr(args, 'feature_id_col', None)
    candidates = [override.strip().lower()] if override else sorted(ID_ALIASES.intersection(table.columns))
    if len(candidates) != 1:
        raise ValueError(f'{path}: need one patient ID column. Use --feature-id-col to disambiguate.')
    data = use_patient_index(table, candidates[0], model, path)
    missing = sorted(set(features) - set(data.columns))
    if missing:
        raise ValueError(f'{path}: required Fisher Z columns missing: {", ".join(missing)}.')
    meta.update(path=str(path), sha256=file_hash(path), id_column=candidates[0])
    return _numeric(data.loc[:, features], path), meta


def load_inputs(args):
    """Return Fisher Z rows, archived per-visit clinical data, and aggregate input provenance."""
    run = Path(args.source_run).expanduser().resolve(strict=True)
    stages = completed_stages(run, getattr(args, 'pipeline_status', None))
    cv_stage, cv_status = stages['cv']
    pca_stage, pca_status = stages['full_pca']
    cv, pca = parse_stage_inputs(cv_stage, pca_stage)
    expected_count = getattr(args, 'expected_count', 7582)
    new_ids, digests = verify_snapshot(run, cv, expected_count)
    core = import_module('08_run_repeated_cv')
    upstream = core.get_upstream()
    model = upstream['06']
    pca_manifest_path = Path(pca_stage['output']).resolve(strict=True) / 'analysis_manifest.json'
    full_manifest = read_json(pca_manifest_path)
    all_features = [str(name).lower() for name in upstream['04'].feature_cols]
    fixed_features = [str(name).lower() for name in full_manifest['features']]
    if (len(all_features) != 13 or len(set(all_features)) != 13 or len(fixed_features) != 9 or
            len(set(fixed_features)) != 9 or not set(fixed_features).issubset(all_features)):
        raise ValueError('The archived fixed-nine features must be a unique subset of the 13 C3 candidate templates.')
    feature_set = getattr(args, 'features', 'fixed9')
    if feature_set not in ('fixed9', 'all13'):
        raise ValueError('Feature set must be fixed9 or all13.')
    chosen_features = fixed_features if feature_set == 'fixed9' else all_features
    covariates = [*model.clinical_candidate_covariates, 'cst_load(%)', 'mean_fdc', 'mean_sdc']

    roster = cv_inputs._read_patients(Path(cv.clinical_csv1), 'C3 clinical snapshot', cv.clinical_id_col, model)
    clinical_index = pd.Index(roster[cv.clinical_id_col], dtype='string', name='id')
    if len(clinical_index) != expected_count or not new_ids.issubset(clinical_index):
        raise ValueError('The clinical roster size or new-subject IDs do not match the 7582-run snapshot.')
    cst = cv_inputs._read_patients(Path(cv.cst_load_csv), 'C3 CST snapshot', cv.cst_id_col, model)
    values = pd.to_numeric(cst[cv.cst_load_col], errors='raise').dropna()
    if set(cst[cv.cst_id_col]) != set(clinical_index) or values.empty or not values.between(0, 100).all():
        raise ValueError('The archived CST table must cover the clinical roster and use percentages 0–100.')

    mean_sdc, sdc_info = load_mean_sdc(pca, full_manifest, model)
    frames = cv_inputs.load_inputs(cv, upstream)
    visit_counts = {}
    for tag in TAGS:
        frame = frames[tag]
        frame.attrs = {}
        frame = frame.join(mean_sdc, validate='one_to_one')
        frames[tag] = frame
        eligible = frame[f'{tag}_mrs'].notna()
        visit_counts[tag] = {'n_in_visit_roster': len(frame), 'n_valid_mrs': int(eligible.sum()),
                             'n_complete_adjustment': int((eligible & frame[covariates].notna().all(axis=1)).sum())}
    x, feature_audit = load_feature_table(args, run, chosen_features, frames, model)
    matched = x.index.intersection(clinical_index, sort=False)
    if matched.empty:
        raise ValueError('No feature IDs overlap the selected C3 clinical roster.')
    x_in_cohort = x.loc[matched].sort_index()
    feature_audit.update(n_feature_file_rows=len(x), n_feature_ids_outside_c3=len(x) - len(matched),
                         n_c3_ids_with_features=len(matched),
                         n_c3_complete_features=int(x_in_cohort.notna().all(axis=1).sum()),
                         n_new_complete_features=int((x_in_cohort.index.isin(new_ids) &
                                                      x_in_cohort.notna().all(axis=1)).sum()))
    audit = {'source_run': str(run), 'clinical_input': str(cv.clinical_csv1), 'cst_input': str(cv.cst_load_csv),
             'baseline_sas': cv.baseline_sas, 'cv_pipeline_status': str(cv_status),
             'full_pca_pipeline_status': str(pca_status), 'full_pca_manifest': str(pca_manifest_path),
             'n_clinical': len(clinical_index), 'n_new_clinical': len(new_ids), 'visit_counts': visit_counts,
             'visit_feature_inputs': {tag: str(getattr(cv, f'{tag}_fdnt')) for tag in TAGS},
             'prepared_sha256': digests, 'covariates': covariates, 'mean_sdc': sdc_info,
             'feature_selection': feature_set, 'features': chosen_features, 'feature_source': feature_audit}
    return x_in_cohort, frames, clinical_index, new_ids, audit
