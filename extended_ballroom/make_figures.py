from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXTENDED = HERE / 'results' / 'duplicates'
BALLROOM = ROOT / 'further_experiments' / 'results'
FIGURES = HERE / 'figures'
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})

NAMES = {'Rhythm (as before)': 'Rhythm', 'Rhythm, tempo removed': 'Tempo-free rhythm',
         'Timbral + rhythm, tempo removed': 'Timbral + tempo-free rhythm'}
SETS = {'Rhythm': '#e4672e', 'Tempo only': '#1a9e77', 'Timbral': '#2f74d0', 'MFCC only': '#2f74d0',
        'Tempo-free rhythm': '#d9a20b', 'Timbral + tempo-free rhythm': '#c43b5b'}
MFCC = HERE / 'results' / 'mfcc'
X = [-10, -5, -2, 0, 2, 5, 10]
MODELS = [('Random Forest', '#2f74d0'), ('SVM-RBF', '#e4672e')]


def ballroom_metrics():
    files = [BALLROOM / 'rhythm_without_tempo' / 'stretch_fold_metrics.csv',
             BALLROOM / 'timbre_plus_rhythm' / 'stretch_fold_metrics.csv']
    d = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(['fold', 'variant', 'condition', 'model', 'feature_set'])
    d['feature_set'] = d['feature_set'].replace(NAMES)
    return d


def ballroom_importance():
    rows = []
    for model, folder in [('Random Forest', 'rhythm_random_forest'), ('SVM-RBF', 'rhythm_svm_rbf')]:
        d = pd.read_csv(ROOT / 'results' / folder / 'rhythm' / 'feature_family_importance.csv')
        rows.append(d.assign(model=model, feature_set='Rhythm'))
    d = pd.read_csv(BALLROOM / 'timbre_plus_rhythm' / 'feature_family_importance.csv')
    d = d.rename(columns={'feature set': 'feature_set', 'family': 'feature_family',
                          'macro-F1 drop (pp)': 'mean', 'SD (pp)': 'std'})
    d[['mean', 'std']] = d[['mean', 'std']]/100
    d['feature_set'] = d['feature_set'].replace(NAMES)
    rows.append(d)
    return pd.concat(rows)


def with_mfcc(metrics, dataset):
    mfcc = pd.read_csv(MFCC / dataset / 'condition_metrics.csv')
    return pd.concat([metrics, mfcc[mfcc['feature_set'] == 'MFCC only']])


stretch = {'Ballroom': with_mfcc(ballroom_metrics(), 'ballroom'),
           'Extended Ballroom': with_mfcc(pd.read_csv(EXTENDED / 'condition_metrics.csv'), 'extended')}
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey=True)
for row, (dataset, metrics) in enumerate(stretch.items()):
    metrics = metrics[(metrics['variant'] == 'Tuned') & (metrics['model'] == 'Random Forest')]
    for col, (kind, title) in enumerate([('stretch', 'stretched (tempo changed)'), ('roundtrip', 'round trip (tempo restored)')]):
        ax = axes[row, col]
        for name, color in SETS.items():
            m = metrics[metrics['feature_set'] == name]
            points = []
            for x in X:
                condition = 'original' if x == 0 else f'{kind}_{1 + x/100:.2f}'
                f1 = 100*m.loc[m['condition'] == condition, 'macro_f1']
                points.append((x, f1.mean(), f1.std()))
            xs, ys, sd = zip(*points)
            ax.errorbar(xs, ys, yerr=sd, color=color, marker='o', ms=3.5, lw=1.5, capsize=2, label=name,
                        ls='--' if name == 'MFCC only' else '-', mfc='white' if name == 'MFCC only' else color)
        ax.axhline(12.5, color='grey', ls=':', lw=1)
        ax.set_xticks(X)
        ax.set_ylim(0, 100)
        ax.set_title(f'{dataset}, {title}', fontsize=9)
        ax.grid(alpha=0.25)
        if row == 1:
            ax.set_xlabel('Stretch applied (%)')
    axes[row, 0].set_ylabel('Macro-F1 (%)')
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(FIGURES / 'stretch.png', dpi=220)

importance = {'Ballroom': ballroom_importance(), 'Extended Ballroom': pd.read_csv(EXTENDED / 'importance.csv')}
panels = ['Rhythm', 'Timbral + rhythm', 'Timbral + tempo-free rhythm']
order = ['Cyclic tempogram', 'Shifted cyclic tempogram', 'PLP', 'Bar ratios', 'MFCC', 'Spectral centroid', 'Zero-crossing rate']
labels = [name.replace('Bar ratios', 'Subharmonic ratios') for name in order]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4), sharex=True, sharey=True)
for row, (dataset, table) in enumerate(importance.items()):
    for ax, panel in zip(axes[row], panels):
        d = table[table['feature_set'] == panel].set_index(['model', 'feature_family'])
        for k, (model, color) in enumerate(MODELS):
            for i, family in enumerate(order):
                if (model, family) in d.index:
                    r = d.loc[(model, family)]
                    ax.barh(i - 0.2 + 0.4*k, 100*r['mean'], height=0.38, xerr=100*r['std'], color=color, capsize=1.5)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(labels)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_title(f'{dataset}\n{panel}', fontsize=8.5)
        ax.grid(axis='x', alpha=0.25)
axes[1, 1].set_xlabel('Macro-F1 drop when shuffled (points)')
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in MODELS]
fig.legend(handles, [m for m, _ in MODELS], loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(FIGURES / 'importance.png', dpi=220)

MFCC_SETS = {'Timbral': ('#2f74d0', '-', '#2f74d0'), 'MFCC only': ('#2f74d0', '--', 'white'),
             'MFCC only, without MFCC 0': ('#7b3fb5', '-', '#7b3fb5')}
mfcc = {'Ballroom': pd.concat([ballroom_metrics(), pd.read_csv(MFCC / 'ballroom' / 'condition_metrics.csv')]),
        'Extended Ballroom': pd.concat([pd.read_csv(EXTENDED / 'condition_metrics.csv'),
                                        pd.read_csv(MFCC / 'extended' / 'condition_metrics.csv')])}
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey=True)
for row, (dataset, metrics) in enumerate(mfcc.items()):
    metrics = metrics[(metrics['variant'] == 'Tuned') & (metrics['model'] == 'Random Forest')]
    metrics = metrics.drop_duplicates(['fold', 'condition', 'feature_set'])
    for col, (kind, title) in enumerate([('stretch', 'stretched (tempo changed)'), ('roundtrip', 'round trip (tempo restored)')]):
        ax = axes[row, col]
        for name, (color, style, face) in MFCC_SETS.items():
            m = metrics[metrics['feature_set'] == name]
            points = []
            for x in X:
                condition = 'original' if x == 0 else f'{kind}_{1 + x/100:.2f}'
                f1 = 100*m.loc[m['condition'] == condition, 'macro_f1']
                points.append((x, f1.mean(), f1.std()))
            xs, ys, sd = zip(*points)
            ax.errorbar(xs, ys, yerr=sd, color=color, ls=style, mfc=face, marker='o', ms=3.5, lw=1.5, capsize=2, label=name)
        ax.set_xticks(X)
        ax.set_ylim(30, 60)
        ax.set_title(f'{dataset}, {title}', fontsize=9)
        ax.grid(alpha=0.25)
        if row == 1:
            ax.set_xlabel('Stretch applied (%)')
    axes[row, 0].set_ylabel('Macro-F1 (%)')
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(FIGURES / 'mfcc.png', dpi=220)
