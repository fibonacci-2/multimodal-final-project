"""Shared loading, counting and statistics for the E1-E3 analyses (see PLAN.md, 'Analysis').

Counts are recomputed from `data/corpus.parquet` in one spaCy pass, in two variants per episode:
  all   - every sentence
  noai  - sentences mentioning AI removed, plus one sentence either side (the primary variant)
They are cached in results/_cache/counts.parquet, keyed by the corpus file's size and mtime.
"""
import bisect, itertools, json, re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / 'data' / 'corpus.parquet'
RESULTS = ROOT / 'results'
CACHE = RESULTS / '_cache' / 'counts.parquet'
SEED = 20221130

SENT = re.compile(r'(?<=[.!?])\s+')   # same sentence split as the cleaning step
# AI mentions. "AI" must be a whole word (the pipeline's ai_topic regex also matched "air", "aim", ...).
AI_RE = re.compile(r"\b(?:a\.?i\.?|artificial intelligence|chat ?gpt|gpt(?:-?\d+o?)?|llms?|openai|anthropic|"
                   r"large language models?|language models?|machine learning|deep learning|neural (?:net|network)s?|"
                   r"chat ?bots?|generative|copilot)(?![\w.])", re.I)
MAIN_TEMPLATES = ['tpl_not_x_its_y', 'tpl_heres_the_thing']


def lexicon():
    return json.loads(pq.read_schema(CORPUS).metadata[b'lexicon'])


def _ai_mask(sents):
    hit = np.array([bool(AI_RE.search(s)) for s in sents])
    m = hit.copy()
    m[1:] |= hit[:-1]; m[:-1] |= hit[1:]
    return m, int(hit.sum())


def _count(nlp, docs_texts, lex):
    T, Bs = set(lex['targets']), set(lex['baseline'])
    pats = {k: re.compile(v) for k, v in lex['templates'].items()}
    rows = []
    for doc, (text, sents, starts, mask) in zip(nlp.pipe((t for t, *_ in docs_texts), batch_size=4, n_process=8), docs_texts):
        kept = ' '.join(s for s, m in zip(sents, mask) if not m)
        out = {}
        for var in ['all', 'noai']:
            tk = [t for t in doc if t.is_alpha and (var == 'all' or not mask[bisect.bisect_right(starts, t.idx) - 1])]
            lem = [t.lemma_.lower() for t in tk]
            txt = (text if var == 'all' else kept).lower()
            out[f'{var}_n_words'] = len(tk)
            out[f'{var}_S'] = sum(f'{l}_{t.pos_}' in Bs for l, t in zip(lem, tk))
            for w in sorted(T):
                out[f'{var}_w_{w}'] = lem.count(w)
            out[f'{var}_T'] = sum(out[f'{var}_w_{w}'] for w in T)
            for k, p in pats.items():
                out[f'{var}_tpl_{k}'] = len(p.findall(txt))
        rows.append(out)
    return pd.DataFrame(rows)


def load():
    """One row per episode: corpus metadata + counts for both variants (columns 'all_*' and 'noai_*')."""
    meta_cols = ['corpus', 'episode_id', 'show', 'exposure', 'genre', 'date', 'year', 'quarter', 'window', 'title', 'n_words']
    corpus = pd.read_parquet(CORPUS)
    key = f'{CORPUS.stat().st_size}-{CORPUS.stat().st_mtime_ns}'
    if CACHE.exists() and pq.read_schema(CACHE).metadata.get(b'key', b'').decode() == key:
        counts = pd.read_parquet(CACHE)
    else:
        import spacy
        nlp = spacy.load('en_core_web_sm', disable=['ner', 'parser']); nlp.max_length = 5_000_000
        items, n_ai = [], []
        for text in corpus.text:
            sents, starts, pos = [], [], 0
            for m in SENT.finditer(text):
                sents.append(text[pos:m.start()]); starts.append(pos); pos = m.end()
            sents.append(text[pos:]); starts.append(pos)
            mask, n = _ai_mask(sents)
            items.append((text, sents, starts, mask)); n_ai.append(n)
        counts = _count(nlp, items, lexicon())
        counts.insert(0, 'episode_id', corpus.episode_id.values)
        counts['ai_sentences'] = n_ai
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tbl = __import__('pyarrow').Table.from_pandas(counts, preserve_index=False)
        pq.write_table(tbl.replace_schema_metadata({**tbl.schema.metadata, b'key': key.encode()}), CACHE)
    df = corpus[meta_cols].merge(counts, on='episode_id', validate='1:1')
    # sanity: the 'all' variant must reproduce the features stored in the corpus
    assert (df.all_n_words == df.n_words).all() and (df.all_T == corpus.set_index('episode_id').loc[df.episode_id, 'ai_words'].values).all()
    df['ai_title'] = df.title.fillna('').str.contains(AI_RE)
    return df


def window_counts(df, var, target_cols, unit=('corpus', 'show')):
    """Per unit (show x corpus): target and synonym counts in pre and post, and the effect d.
    Units without episodes in both windows are dropped."""
    unit = list(unit)
    x = df[df.window.isin(['pre', 'post'])].copy()
    x['T'] = x[[f'{var}_{c}' for c in target_cols]].sum(axis=1)
    x['S'] = x[f'{var}_S']
    x['W'] = x[f'{var}_n_words']
    g = x.groupby(unit + ['window'])[['T', 'S', 'W']].sum().unstack('window')
    g.columns = [f'{a}_{b}' for a, b in g.columns]
    g = g.dropna().reset_index()
    g['d'] = np.log((g.T_post + .5) / (g.S_post + .5)) - np.log((g.T_pre + .5) / (g.S_pre + .5))
    for c in ['T', 'S']:
        g[f'{c}_pre_per10k'] = 1e4 * g[f'{c}_pre'] / g.W_pre
        g[f'{c}_post_per10k'] = 1e4 * g[f'{c}_post'] / g.W_post
    ex = df.drop_duplicates(list(unit)).set_index(list(unit)).exposure
    g['exposure'] = [ex.loc[tuple(r)] for r in g[list(unit)].itertuples(index=False)]
    return g


def signflip(d, n_mc=200_000, seed=SEED):
    """Two-sided sign-flip permutation p for mean(d) = 0. Exact up to 2^22 sign patterns."""
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    if n <= 22:
        signs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
        null = np.abs(signs @ d / n)
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(n_mc, n))
        null = np.abs(signs @ d / n)
    return float(np.mean(null >= obs - 1e-12))


def boot_ci(d, B=10_000, seed=SEED, stat=np.mean):
    d = np.asarray(d, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    return [float(v) for v in np.percentile(stat(d[idx], axis=1), [2.5, 97.5])]


def summarize_d(d):
    """Mean effect, its ratio-of-ratios, bootstrap CI and sign-flip p."""
    m = float(np.mean(d)); lo, hi = boot_ci(d)
    return dict(n_units=len(d), mean_d=m, ratio=float(np.exp(m)), ci_ratio=[float(np.exp(lo)), float(np.exp(hi))],
                p=signflip(d), n_positive=int((np.asarray(d) > 0).sum()))


def label_perm(d, is_high, n_mc=200_000, seed=SEED):
    """Two-sided permutation p for mean d(high) - mean d(low), shuffling exposure labels.
    Exact over all label assignments when there are at most 500k of them."""
    d = np.asarray(d, float); is_high = np.asarray(is_high, bool); n, k = len(d), int(is_high.sum())
    obs = d[is_high].mean() - d[~is_high].mean()
    from math import comb
    if comb(n, k) <= 500_000:
        combos = np.array(list(itertools.combinations(range(n), k)))
        hi_sum = d[combos].sum(axis=1)
    else:
        rng = np.random.default_rng(seed)
        combos = np.argsort(rng.random((n_mc, n)), axis=1)[:, :k]
        hi_sum = d[combos].sum(axis=1)
    null = hi_sum / k - (d.sum() - hi_sum) / (n - k)
    return float(obs), float(np.mean(np.abs(null) >= abs(obs) - 1e-12))


def poisson_check(df, var, target_cols, B=500, seed=SEED, unit=('corpus', 'show')):
    """Poisson model on episode counts, stacked target/synonym rows:
    count ~ unit x type fixed effects + post x type, offset log(words). Returns exp(post x target) and a
    bootstrap-over-units CI. Fitted by alternating closed-form updates (no optimizer needed)."""
    unit = list(unit)
    x = df[df.window.isin(['pre', 'post'])].copy()
    x['T'] = x[[f'{var}_{c}' for c in target_cols]].sum(axis=1); x['S'] = x[f'{var}_S']; x['W'] = x[f'{var}_n_words']
    x['u'] = x[unit].astype(str).agg('|'.join, axis=1)
    both = x.groupby('u').window.nunique() == 2
    x = x[x.u.isin(both[both].index)]
    agg = x.groupby(['u', 'window'])[['T', 'S', 'W']].sum()

    def fit(a):
        # With unit x type and window x type effects, the MLE of the type-specific post effect has no closed form
        # across units, so iterate: given the post effects, unit effects are closed form, and vice versa.
        out = {}
        for c in ['T', 'S']:
            y = a[c].unstack('window'); w = a['W'].unstack('window')
            beta = 0.0
            for _ in range(200):
                alpha = (y.pre + y.post) / (w.pre + w.post * np.exp(beta))
                nb = np.log(y.post.sum() / (alpha * w.post).sum())
                if abs(nb - beta) < 1e-10: break
                beta = nb
            out[c] = beta
        return out['T'] - out['S']

    est = fit(agg)
    units = agg.index.get_level_values('u').unique().values
    rng = np.random.default_rng(seed); boots = []
    for _ in range(B):
        pick = rng.choice(units, len(units))
        a = pd.concat([agg.loc[[u]].rename(index={u: f'{u}#{i}'}, level='u') for i, u in enumerate(pick)])
        boots.append(fit(a))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(ratio=float(np.exp(est)), ci_ratio=[float(np.exp(lo)), float(np.exp(hi))])


def power(df, var, target_cols, multipliers=(1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0), sims=400, flips=4000, seed=SEED):
    """Power of the sign-flip test (alpha .05) to detect a target-word rise by a given ratio-of-ratios.
    Null data: within each show, episodes are reassigned to pre/post at random (keeps real overdispersion);
    then post episodes get Poisson((m - 1) * T) extra target hits."""
    rng = np.random.default_rng(seed)
    x = df[df.window.isin(['pre', 'post'])].copy()
    x['T'] = x[[f'{var}_{c}' for c in target_cols]].sum(axis=1); x['S'] = x[f'{var}_S']
    groups = [(g['T'].values, g['S'].values, int((g.window == 'post').sum()))
              for _, g in x.groupby(['corpus', 'show']) if g.window.nunique() == 2]
    signs = rng.choice([-1, 1], size=(flips, len(groups)))
    rows = []
    for m in multipliers:
        hits = 0
        for _ in range(sims):
            d = np.empty(len(groups))
            for j, (t, s, n_post) in enumerate(groups):
                post = np.zeros(len(t), bool); post[rng.choice(len(t), n_post, replace=False)] = True
                tp = t[post].sum() + rng.poisson((m - 1) * t[post].sum()); sp = s[post].sum()
                d[j] = np.log((tp + .5) / (sp + .5)) - np.log((t[~post].sum() + .5) / (s[~post].sum() + .5))
            p = np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12)
            hits += p < .05
        rows.append(dict(ratio=m, power=hits / sims))
    return pd.DataFrame(rows)


def out_dir(name):
    p = RESULTS / name; p.mkdir(parents=True, exist_ok=True); return p


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))


def dot_plot(g, path, title, label_col='show'):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    g = g.sort_values('d')
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(g) + 1.2))
    colors = g.exposure.map({'high': '#2a6fdb', 'low': '#e07b39', 'unassigned': '#999999'})
    ax.scatter(np.exp(g.d), range(len(g)), c=colors, zorder=3)
    ax.axvline(1, color='k', lw=.8); ax.set_xscale('log')
    ax.set_yticks(range(len(g))); ax.set_yticklabels(g[label_col], fontsize=8)
    ax.set_xlabel('ratio-of-ratios, post vs pre (log scale)'); ax.set_title(title, fontsize=10)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=c, label=l) for l, c in
                       [('high exposure', '#2a6fdb'), ('low exposure', '#e07b39')]], fontsize=8, loc='lower right')
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def forest(rows, path, title):
    """rows: DataFrame with label, ratio, lo, hi."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    ax.errorbar(rows.ratio, y, xerr=[rows.ratio - rows.lo, rows.hi - rows.ratio], fmt='o', color='#2a6fdb', capsize=2)
    ax.axvline(1, color='k', lw=.8); ax.set_xscale('log')
    ax.set_yticks(y); ax.set_yticklabels(rows.label, fontsize=8)
    ax.set_xlabel('ratio-of-ratios, post vs pre (log scale), 95% bootstrap CI'); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
