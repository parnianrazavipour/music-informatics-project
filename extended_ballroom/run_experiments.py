import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
    parser.add_argument('step', choices=['extract', 'evaluate', 'evaluate-album', 'cross-dataset'])
    parser.add_argument('--tactus-max', type=float, default=280.0)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.step == 'extract':
        extract(args.tactus_max)
    elif args.step == 'evaluate':
        evaluate('duplicates')
    elif args.step == 'evaluate-album':
        evaluate('album')
    else:
        cross_dataset()
