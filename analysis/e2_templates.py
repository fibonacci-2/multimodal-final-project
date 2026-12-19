"""E2: did LLM-style discourse templates rise after ChatGPT, relative to the synonyms?

Primary (pre-registered): corpus A, AI-talk filter on, T = 'not X, it's Y' + 'here's the thing'.
Also writes a 50-hit precision sample per main template for hand checking.
Writes results/e2_templates/.
"""
import json, re
import numpy as np
import pandas as pd
import common as c

OUT = c.out_dir('e2_templates')
df = c.load()
lex = c.lexicon()
MAIN = c.MAIN_TEMPLATES
ALL_TPL = [f'tpl_{k}' for k in lex['templates']]
A = df[df.corpus == 'A']
B = df[df.corpus == 'B']

g = c.window_counts(A, 'noai', MAIN)
primary = c.summarize_d(g.d)
primary['poisson_check'] = c.poisson_check(A, 'noai', MAIN)
g.to_csv(OUT / 'per_show.csv', index=False)
c.dot_plot(g, OUT / 'per_show.png', "E2: templates vs synonyms, per show (corpus A)")

# descriptive counts for every template
desc = []
for t in ALL_TPL:
    row = dict(template=t[4:])
    for corp, x in [('A', A), ('B', B)]:
        for w in ['pre', 'post']:
            y = x[x.window == w]
            row[f'{corp}_{w}_hits'] = int(y[f'noai_{t}'].sum())
            row[f'{corp}_{w}_per10k'] = 1e4 * y[f'noai_{t}'].sum() / y.noai_n_words.sum()
    desc.append(row)
pd.DataFrame(desc).to_csv(OUT / 'templates_descriptive.csv', index=False)

rob = []
def add(name, data, var, tpl=MAIN):
    gg = c.window_counts(data, var, tpl)
    rob.append(dict(analysis=name, **c.summarize_d(gg.d)))
add('primary: A, AI-talk filter', A, 'noai')
add('A, no AI-talk filter', A, 'all')
add('A, AI-titled episodes dropped', A[~A.ai_title], 'noai')
add('A + B pooled (B pre/post only)', df, 'noai')
add('B only', B, 'noai')
for t in MAIN:
    add(f'{t[4:]} alone', A, 'noai', [t])
add('all 5 templates', A, 'noai', ALL_TPL)
rob = pd.DataFrame(rob)
rob.to_csv(OUT / 'robustness.csv', index=False)

pwr = c.power(A, 'noai', MAIN)
pwr.to_csv(OUT / 'power.csv', index=False)
mde = pwr[pwr.power >= .8].ratio.min()

# precision sample: 50 random hits per main template, with context, from corpus-A pre/post text
text = pd.read_parquet(c.CORPUS, columns=['episode_id', 'text']).set_index('episode_id').text
rng = np.random.default_rng(c.SEED); rows = []
for t in MAIN:
    pat = re.compile(lex['templates'][t[4:]])
    hits = [(e, m.start(), m.end()) for e in A[A.window.notna()].episode_id for m in pat.finditer(text[e].lower())]
    for i in rng.choice(len(hits), min(50, len(hits)), replace=False):
        e, s, t_end = hits[i]; tx = text[e]
        rows.append(dict(template=t[4:], episode_id=e, match=tx[s:t_end],
                         context=tx[max(0, s - 150):s] + ' [[' + tx[s:t_end] + ']] ' + tx[t_end:t_end + 150], correct=''))
pd.DataFrame(rows).to_csv(OUT / 'precision_sample.csv', index=False)

c.save_json(dict(experiment='E2', question='discourse templates vs synonyms, post vs pre', templates=MAIN, primary=primary,
                 mde_80pct_power=None if pd.isna(mde) else float(mde)), OUT / 'summary.json')
print(primary); print(rob.round(3).to_string()); print(pd.DataFrame(desc).round(2).to_string()); print(pwr.to_string())
