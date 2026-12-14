import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'further_experiments'))
import features as F
import evaluation as E


RESULTS = HERE / 'results'
FEATURES = RESULTS / 'all_versions_features.csv'
DATA = ROOT / 'ExtendedBallroomData'

RHYTHM = F.CYCLIC_COLUMNS + F.RATIO_COLUMNS + F.PLP_COLUMNS
TEMPO_FREE = F.SHIFTED_COLUMNS + F.RATIO_COLUMNS + F.PLP_COLUMNS
SETS = {
    'Timbral': F.TIMBRAL_COLUMNS,
    'Rhythm': RHYTHM,
    'Tempo only': ['tau_hat'],
    'Tempo-free rhythm': TEMPO_FREE,
    'Tempo-free rhythm + tempo': TEMPO_FREE + ['tau_hat'],
    'Timbral + rhythm': F.TIMBRAL_COLUMNS + RHYTHM,
    'Timbral + tempo-free rhythm': F.TIMBRAL_COLUMNS + TEMPO_FREE,
}
GROUPS = {
    'Timbral': {'MFCC': [c for c in F.TIMBRAL_COLUMNS if c.startswith('mfcc')],
                'Spectral centroid': ['spectral_centroid_mean', 'spectral_centroid_std'],
                'Zero-crossing rate': ['zcr_mean', 'zcr_std']},
    'Rhythm': {'Cyclic tempogram': F.CYCLIC_COLUMNS, 'PLP': F.PLP_COLUMNS, 'Bar ratios': F.RATIO_COLUMNS},
}
GROUPS['Timbral + rhythm'] = {**GROUPS['Timbral'], **GROUPS['Rhythm']}
GROUPS['Tempo-free rhythm'] = {'Shifted cyclic tempogram': F.SHIFTED_COLUMNS, 'PLP': F.PLP_COLUMNS,
                               'Bar ratios': F.RATIO_COLUMNS}
GROUPS['Timbral + tempo-free rhythm'] = {**GROUPS['Timbral'], **GROUPS['Tempo-free rhythm']}
GROUPS['Tempo-free rhythm + tempo'] = {**GROUPS['Tempo-free rhythm'], 'Tempo': ['tau_hat']}
MODELS = ['Random Forest', 'SVM-RBF']
MFCC = [c for c in F.TIMBRAL_COLUMNS if c.startswith('mfcc')]
MFCC_SETS = {'MFCC only': MFCC, 'MFCC only, without MFCC 0': [c for c in MFCC if not c.startswith('mfcc_00')]}


def load_clips():
    clips = pd.read_csv(HERE / 'clips.csv', dtype={'id': str, 'group_id': str})
    return clips[clips['exists']].reset_index(drop=True)


def make_folds(clips, by='duplicates'):
    folds = clips[['filename', 'label', 'group_id', 'album']].copy()
    if by == 'album':
        album_of_group = folds.groupby('group_id')['album'].first()
        folds['group_id'] = folds['group_id'].map(album_of_group).fillna(folds['group_id'])
    splitter = StratifiedGroupKFold(n_splits=E.OUTER_FOLDS, shuffle=True, random_state=E.RANDOM_SEED)
    folds['fold'] = -1
    for k, (_, test) in enumerate(splitter.split(folds, folds['label'], groups=folds['group_id']), start=1):
        folds.loc[folds.index[test], 'fold'] = k
    return folds[['filename', 'label', 'group_id', 'fold']]


def extract(tactus_max):
    F.TACTUS_MIN, F.TACTUS_MAX = 60.0, float(tactus_max)
    clips = load_clips()
    print(f'tempo range {F.TACTUS_MIN:.0f}-{F.TACTUS_MAX:.0f} BPM, {len(clips)} clips', flush=True)
    F.extract_all_versions(clips[['filename', 'folder', 'label']], DATA, FEATURES)


def evaluate(by):
    clips = load_clips()
    versions = pd.read_csv(FEATURES).drop(columns=['folder', 'label'])
    data = make_folds(clips, by).merge(versions[versions['condition'] == 'original'], on='filename')
    out = RESULTS / by
    out.mkdir(parents=True, exist_ok=True)

    summary, importance = [], []
    for set_name, columns in SETS.items():
        for model in MODELS:
            print(f'{set_name}, {model}', flush=True)
            result = E.run_nested_cv(data, columns, model)
            metrics, _ = E.evaluate_conditions(result, data, versions, F.CONDITIONS)
            metrics.assign(model=model, feature_set=set_name).to_csv(
                out / 'condition_metrics.csv', mode='a', header=not (out / 'condition_metrics.csv').exists(), index=False)
            summary.append({'feature set': set_name, 'model': model, **E.tempo_effect_row(metrics)})
            if set_name in GROUPS:
                imp = E.group_importance(result, data, GROUPS[set_name])
                importance.append(imp.reset_index().assign(model=model, feature_set=set_name))
    pd.DataFrame(summary).round(1).to_csv(out / 'summary.csv', index=False)
    pd.concat(importance).to_csv(out / 'importance.csv', index=False)
    print(pd.DataFrame(summary).round(1).to_string(index=False))


def mfcc_baseline():
    clips = load_clips()
    extended = pd.read_csv(FEATURES).drop(columns=['folder', 'label'])
    extended_data = make_folds(clips).merge(extended[extended['condition'] == 'original'], on='filename')
    ballroom = pd.read_csv(ROOT / 'further_experiments' / 'all_versions_features.csv')
    ballroom_data = (ballroom[ballroom['condition'] == 'original'].drop(columns=['label'], errors='ignore')
                     .merge(E.make_folds(E.find_clips(ROOT / 'BallroomData')), on='filename'))
    runs = {'ballroom': (ballroom_data, ballroom, {'Timbral': F.TIMBRAL_COLUMNS, **MFCC_SETS}),
            'extended': (extended_data, extended, MFCC_SETS)}
    for dataset, (data, versions, sets) in runs.items():
        out = RESULTS / 'mfcc' / dataset
        out.mkdir(parents=True, exist_ok=True)
        metrics_all, summary = [], []
        for set_name, columns in sets.items():
            for model in MODELS:
                print(f'{dataset}, {set_name}, {model}', flush=True)
                result = E.run_nested_cv(data, columns, model)
                metrics, _ = E.evaluate_conditions(result, data, versions, F.CONDITIONS)
                metrics_all.append(metrics.assign(model=model, feature_set=set_name))
                summary.append({'feature set': set_name, 'model': model, **E.tempo_effect_row(metrics)})
        pd.concat(metrics_all).to_csv(out / 'condition_metrics.csv', index=False)
        pd.DataFrame(summary).round(1).to_csv(out / 'summary.csv', index=False)
        print(pd.DataFrame(summary).round(1).to_string(index=False))


def rubberband(y, rate):
    with tempfile.TemporaryDirectory() as folder:
        source, target = os.path.join(folder, 'in.wav'), os.path.join(folder, 'out.wav')
        sf.write(source, y, F.SR, subtype='FLOAT')
        subprocess.run(['rubberband', '-3', '-q', '--tempo', str(rate), source, target], check=True, capture_output=True)
        return sf.read(target, dtype='float32')[0]


def rubberband_rows(path, clip):
    try:
        y = F.load_audio(path)
        rows = []
        for condition in F.CONDITIONS[1:]:
            rate = condition['rate']
            z = rubberband(y, rate) if condition['kind'] == 'stretch' else rubberband(rubberband(y, rate), 1.0/rate)
            rows.append({**clip, **condition, 'duration': len(z)/F.SR, 'original_duration': len(y)/F.SR,
                         **F.timbral_features(z), **F.rhythm_features(z)})
        return rows, None
    except Exception as e:
        return [], {'filename': clip['filename'], 'error': repr(e)}


def datasets():
    ballroom = E.find_clips(ROOT / 'BallroomData')
    return {'ballroom': (ballroom, ROOT / 'BallroomData', ROOT / 'further_experiments' / 'all_versions_features.csv',
                         ballroom_folds(ballroom)),
            'extended': (load_clips(), DATA, FEATURES, make_folds(load_clips()))}


def ballroom_folds(clips):
    return E.make_folds(clips)[['filename', 'label', 'group_id', 'fold']]


def extract_rubberband(n_jobs=8, batch_size=25):
    for dataset, (clips, audio, phase_vocoder, _) in datasets().items():
        output = RESULTS / 'rubberband' / f'{dataset}_features.csv'
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.is_file():
            continue
        partial = output.with_name(output.stem + '_partial.csv')
        done = set(pd.read_csv(partial, usecols=['filename'])['filename']) if partial.is_file() else set()
        todo = clips[~clips['filename'].isin(done)]
        print(f'{dataset}: {len(done)} clips done, {len(todo)} to go', flush=True)
        failed = []
        for start in range(0, len(todo), batch_size):
            batch = todo.iloc[start:start + batch_size]
            results = Parallel(n_jobs=n_jobs)(
                delayed(rubberband_rows)(audio / clip['folder'] / clip['filename'],
                                         {k: clip[k] for k in ['filename', 'folder', 'label']})
                for _, clip in batch.iterrows())
            rows = [row for clip_rows, _ in results for row in clip_rows]
            failed += [error for _, error in results if error is not None]
            if rows:
                pd.DataFrame(rows).to_csv(partial, mode='a', header=not partial.is_file(), index=False)
            print(f'  {len(done) + start + len(batch)} of {len(clips)} clips', flush=True)
        if failed:
            raise RuntimeError(f'{len(failed)} clips failed: {failed[:5]}')
        original = pd.read_csv(phase_vocoder)
        original = original[original['condition'] == 'original']
        stretched = pd.read_csv(partial)
        pd.concat([original[stretched.columns], stretched]).to_csv(output, index=False)
        partial.unlink()


def evaluate_rubberband():
    for dataset, (_, _, _, folds) in datasets().items():
        versions = pd.read_csv(RESULTS / 'rubberband' / f'{dataset}_features.csv').drop(columns=['folder', 'label'])
        data = folds.merge(versions[versions['condition'] == 'original'], on='filename')
        out = RESULTS / 'rubberband' / dataset
        out.mkdir(parents=True, exist_ok=True)
        metrics_all, summary = [], []
        for set_name, columns in {**SETS, **MFCC_SETS}.items():
            for model in MODELS:
                print(f'{dataset}, {set_name}, {model}', flush=True)
                result = E.run_nested_cv(data, columns, model)
                metrics, _ = E.evaluate_conditions(result, data, versions, F.CONDITIONS)
                metrics_all.append(metrics.assign(model=model, feature_set=set_name))
                summary.append({'feature set': set_name, 'model': model, **E.tempo_effect_row(metrics)})
        pd.concat(metrics_all).to_csv(out / 'condition_metrics.csv', index=False)
        pd.DataFrame(summary).round(1).to_csv(out / 'summary.csv', index=False)
        print(pd.DataFrame(summary).round(1).to_string(index=False))


def cross_dataset():
    ballroom = pd.read_csv(ROOT / 'further_experiments' / 'all_versions_features.csv')
    ballroom = ballroom[ballroom['condition'] == 'original']
    clips = load_clips()
    extended = pd.read_csv(FEATURES)
    extended = extended[extended['condition'] == 'original']
    extended = extended[extended['filename'].isin(clips.loc[~clips['in_ballroom'], 'filename'])]
    rows = []
    for set_name, columns in SETS.items():
        for model in MODELS:
            estimator, grid = E.MODELS[model]['estimator'], E.MODELS[model]['grid']
            folds = E.make_folds(E.find_clips(ROOT / 'BallroomData'))
            train = ballroom.merge(folds[['filename', 'group_id']], on='filename')
            search = GridSearchCV(estimator, grid, scoring='f1_macro', n_jobs=8,
                                  cv=StratifiedGroupKFold(n_splits=E.INNER_FOLDS, shuffle=True, random_state=E.RANDOM_SEED))
            search.fit(train[columns], train['label'], groups=train['group_id'])
            pred = search.predict(extended[columns])
            scores = E.classification_scores(extended['label'], pred, np.sort(train['label'].unique()))
            rows.append({'feature set': set_name, 'model': model, 'macro-F1 (%)': 100*scores['macro_f1'],
                         'accuracy (%)': 100*scores['accuracy']})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).round(1).to_csv(RESULTS / 'cross_dataset.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['extract', 'evaluate', 'evaluate-album', 'cross-dataset', 'mfcc',
                                         'extract-rubberband', 'evaluate-rubberband'])
    parser.add_argument('--tactus-max', type=float, default=280.0)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.step == 'extract':
        extract(args.tactus_max)
    elif args.step == 'evaluate':
        evaluate('duplicates')
    elif args.step == 'evaluate-album':
        evaluate('album')
    elif args.step == 'cross-dataset':
        cross_dataset()
    elif args.step == 'mfcc':
        mfcc_baseline()
    elif args.step == 'extract-rubberband':
        extract_rubberband()
    else:
        evaluate_rubberband()
