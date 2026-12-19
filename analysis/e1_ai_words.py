"""E1: did AI-associated words rise after ChatGPT, relative to their synonyms?

Primary (pre-registered): corpus A, AI-talk filter on, all 19 target words; sign-flip test over shows.
Writes results/e1_ai_words/.
"""
import numpy as np
import pandas as pd
import common as c

OUT = c.out_dir('e1_ai_words')
df = c.load()
lex = c.lexicon()
WORDS = [f'w_{w}' for w in sorted(lex['targets'])]
A = df[df.corpus == 'A']
B = df[df.corpus == 'B']

# primary
g = c.window_counts(A, 'noai', WORDS)
primary = c.summarize_d(g.d)
primary['poisson_check'] = c.poisson_check(A, 'noai', WORDS)
g.to_csv(OUT / 'per_show.csv', index=False)
c.dot_plot(g, OUT / 'per_show.png', 'E1: AI words vs synonyms, per show (corpus A)')

# descriptive: pooled rates per 10k words
desc = {}
for w in ['pre', 'post']:
    x = A[A.window == w]
    desc[w] = dict(episodes=len(x), words=int(x.noai_n_words.sum()),
                   targets_per10k=1e4 * x.noai_T.sum() / x.noai_n_words.sum(),
                   synonyms_per10k=1e4 * x.noai_S.sum() / x.noai_n_words.sum(),
                   ai_sentences_per10k=1e4 * x.ai_sentences.sum() / x.all_n_words.sum())

# robustness (secondary)
rob = []
def add(name, data, var, words=WORDS, unit=('corpus', 'show')):
    gg = c.window_counts(data, var, words, unit)
    rob.append(dict(analysis=name, **c.summarize_d(gg.d)))
add('primary: A, AI-talk filter', A, 'noai')
add('A, no AI-talk filter', A, 'all')
add('A, AI-titled episodes dropped', A[~A.ai_title], 'noai')
add('A + B pooled (B pre/post only)', df, 'noai')
add('B only', B, 'noai')
for w in WORDS:
    add(f'leave out {w[2:]}', A, 'noai', [x for x in WORDS if x != w])
rob = pd.DataFrame(rob)
rob.to_csv(OUT / 'robustness.csv', index=False)

# per-word estimates
pw = []
for w in WORDS:
    gw = c.window_counts(A, 'noai', [w])
    s = c.summarize_d(gw.d)
    pw.append(dict(word=w[2:], hits_pre=int(gw.T_pre.sum()), hits_post=int(gw.T_post.sum()), ratio=s['ratio'],
                   lo=s['ci_ratio'][0], hi=s['ci_ratio'][1], p=s['p']))
pw = pd.DataFrame(pw).sort_values('hits_pre', ascending=False)
pw.to_csv(OUT / 'per_word.csv', index=False)
c.forest(pd.concat([pd.DataFrame([dict(label='ALL TARGETS', ratio=primary['ratio'], lo=primary['ci_ratio'][0], hi=primary['ci_ratio'][1])]),
                    pw.assign(label=pw.word + ' (' + (pw.hits_pre + pw.hits_post).astype(str) + ')')[['label', 'ratio', 'lo', 'hi']]]),
         OUT / 'per_word.png', 'E1: per target word (hits in brackets), corpus A')

# power
pwr = c.power(A, 'noai', WORDS)
pwr.to_csv(OUT / 'power.csv', index=False)
mde = pwr[pwr.power >= .8].ratio.min()

c.save_json(dict(experiment='E1', question='AI words vs synonyms, post vs pre', primary=primary, descriptive=desc,
                 mde_80pct_power=None if pd.isna(mde) else float(mde)), OUT / 'summary.json')
print(OUT / 'summary.json'); print(primary); print(rob.round(3).to_string()); print(pw.round(3).to_string()); print(pwr.to_string())
