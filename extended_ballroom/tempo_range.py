import os
import sys
import warnings

import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'further_experiments'))
import tempo_range_sweep as S


warnings.filterwarnings('ignore')


def choose(follows):
    best = follows['average'].max()
    close = follows[(follows['average'] >= best - 1) & follows['range'].str.startswith('60-')]
    return close.sort_values('range', key=lambda r: r.str.split('-').str[1].astype(int)).iloc[0]['range']


if __name__ == '__main__':
    clips = pd.read_csv(os.path.join(HERE, 'clips.csv'), dtype={'id': str})
    clips = clips[clips['exists']]
    saved = os.path.join(HERE, 'results', 'tau_hat_per_range.csv')
    if os.path.exists(saved):
        taus = pd.read_csv(saved)
    else:
        data = os.path.join(HERE, '..', 'ExtendedBallroomData')
        paths = [os.path.join(data, f, n) for f, n in zip(clips['folder'], clips['filename'])]
        results = Parallel(n_jobs=8, verbose=2)(delayed(S.clip_rows)(p) for p in paths)
        taus = pd.DataFrame([row for rows in results for row in rows])
        taus.to_csv(saved, index=False)
    bpm = clips.set_index('filename')['bpm_label']
    follows, stability = S.summarise(taus, bpm)

    print('Estimate follows the stretch (% of clips)')
    print(follows.round(1).to_string(index=False))
    print('\nAnnotated tempo and octave jumps')
    print(stability.round(1).to_string(index=False))
    print('\nChosen range:', choose(follows))
