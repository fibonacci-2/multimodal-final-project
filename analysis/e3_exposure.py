"""E3: is the AI-word rise (E1's d) larger in high-exposure (tech/science) shows than in low-exposure shows?

Primary (pre-registered): corpus A, AI-talk filter on; statistic = mean d(high) - mean d(low);
exact permutation of the exposure labels. Writes results/e3_exposure/.
"""
import numpy as np
import pandas as pd
import common as c

OUT = c.out_dir('e3_exposure')
df = c.load()
lex = c.lexicon()
WORDS = [f'w_{w}' for w in sorted(lex['targets'])]
A = df[df.corpus == 'A']


def contrast(g, B=10_000):
    g = g[g.exposure.isin(['high', 'low'])]
    hi = g.exposure.eq('high').values
    diff, p = c.label_perm(g.d.values, hi)
    rng = np.random.default_rng(c.SEED)
    dh, dl = g.d.values[hi], g.d.values[~hi]
    boots = [rng.choice(dh, len(dh)).mean() - rng.choice(dl, len(dl)).mean() for _ in range(B)]   # stratified bootstrap
    lo, up = np.percentile(boots, [2.5, 97.5])
    return dict(n_high=int(hi.sum()), n_low=int((~hi).sum()),
                ratio_high=float(np.exp(dh.mean())), ratio_low=float(np.exp(dl.mean())),
                diff_d=diff, ratio_of_ratios_high_vs_low=float(np.exp(diff)), ci=[float(np.exp(lo)), float(np.exp(up))], p=p)


g = c.window_counts(A, 'noai', WORDS)
primary = contrast(g)
g.to_csv(OUT / 'per_show.csv', index=False)

rob = []
def add(name, data, var, tpl):
    rob.append(dict(analysis=name, **contrast(c.window_counts(data, var, tpl))))
add('primary: A, AI words, AI-talk filter', A, 'noai', WORDS)
add('A, AI words, no AI-talk filter', A, 'all', WORDS)
add('A, AI words, AI-titled episodes dropped', A[~A.ai_title], 'noai', WORDS)
add('A + B pooled, AI words (B unassigned excluded)', df, 'noai', WORDS)
add('A, AI words without potential/significant', A, 'noai', [w for w in WORDS if w not in ('w_potential', 'w_significant')])
add('A, templates (E2 outcome)', A, 'noai', c.MAIN_TEMPLATES)
rob = pd.DataFrame(rob)
rob.to_csv(OUT / 'robustness.csv', index=False)

# figure: d by exposure group
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(4.5, 4))
for i, (grp, col) in enumerate([('high', '#2a6fdb'), ('low', '#e07b39')]):
    v = np.exp(g[g.exposure == grp].d)
    ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.08, .08, len(v)), v, color=col, alpha=.8)
    ax.hlines(np.exp(np.log(v).mean()), i - .25, i + .25, color='k')
ax.axhline(1, color='k', lw=.6, ls=':'); ax.set_yscale('log')
ax.set_xticks([0, 1]); ax.set_xticklabels(['high exposure', 'low exposure'])
ax.set_ylabel('ratio-of-ratios per show (log)'); ax.set_title('E3: AI-word change by exposure (corpus A)', fontsize=10)
fig.tight_layout(); fig.savefig(OUT / 'by_exposure.png', dpi=150)

c.save_json(dict(experiment='E3', question='AI-word change, high vs low exposure', primary=primary), OUT / 'summary.json')
print(primary); print(rob.round(3).to_string())
