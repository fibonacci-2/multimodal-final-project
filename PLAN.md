# The Modern Silk Road: LLM Influence on Unscripted Spoken English
 
## Research Question
Since ChatGPT's release (Nov 2022), has unscripted spoken English shifted toward LLM-associated vocabulary and discourse patterns within the same speakers?
 
## Data
One English file, `data/corpus.parquet` (built by `data_pipeline.ipynb`), one row per episode, labelled by `corpus`:
- **Corpus A (ours):** 20 podcasts via RSS, full episodes, faster-whisper large-v3.
  - 10 high-exposure (tech/science) from Anderson et al. Appendix C: https://github.com/fsu-nlp/ai-traces-ssl
  - 10 low-exposure (sports/comedy/cooking), feeds via Podcast Index: https://api.podcastindex.org
  - 10 episodes per show per window.
- **Corpus B (Aarifa's):** 20 YouTube creators, 2 episodes per quarter 2019–2026, minutes 5–15 only, CrisperWhisper (verbatim). Exposure labels: 3 high, 11 low, 6 unassigned (politics/business/self-improvement).
- **Windows:** Pre = 2020–21, Post = 2024–25 (skip 2022–23). Corpus B also keeps the other years.
- **Cleaning (both corpora):** Whisper loops, ad reads, content repeated across episodes, duplicate episodes and placeholder audio removed.
- **Curation differs between corpora** (episode vs. 10-minute window, ASR model, verbatim fillers, show selection). Compare pre/post within a show, and add a corpus term when pooling.
 
## Features (counts per episode, from `corpus.parquet`)
- **AI words:** Anderson et al. target list (19 lemmas).
- **Synonyms:** Their baseline synonym list (lemma + POS), the control.
- **Discourse templates:** 5 regex patterns. Only `not_x_its_y` and `heres_the_thing` are frequent enough to test; the other three are descriptive only.
- **AI-talk filter:** sentences that mention AI (AI, ChatGPT, GPT, LLM, OpenAI, machine learning, neural net, chatbot, …), plus one sentence either side, are removed before counting. This guards against topic drift.

## Analysis (pre-registered before any results were seen)
**Effect per show:** d = log[(T_post + ½) / (S_post + ½)] − log[(T_pre + ½) / (S_pre + ½)], where T = target count and S = synonym count in a window. d = 0 means no change relative to the synonyms; exp(mean d) is the ratio-of-ratios.

| # | Question | Primary test (corpus A, AI-talk filter on) |
|---|---|---|
| E1 | Did AI words rise relative to synonyms? | Sign-flip permutation test of mean d across shows (exact), bootstrap CI over shows |
| E2 | Did discourse templates rise relative to synonyms? | Same as E1, T = the two main templates |
| E3 | Is the E1 rise larger in high-exposure shows? | Permutation of exposure labels, statistic = mean d(high) − mean d(low) |

- **Unit:** the show. A show needs episodes in both windows (The Lowe Post has no pre window, so A has 19 shows).
- **Multiple testing:** Holm correction across the three primary p-values. Everything else is secondary.
- **Model check:** Poisson model on episode counts (show × word-type fixed effects, offset log words), coefficient post × target, CI by bootstrap over shows.
- **Robustness (secondary):** (1) no AI-talk filter; (2) episodes with AI-themed titles dropped; (3) leave one target word out, and per-word estimates; (4) corpus A + B pooled, B limited to the pre/post windows; (5) for E2, each template alone and a 50-hit precision check.
- **Power:** smallest ratio-of-ratios E1 detects with 80% power (α = .05), simulated by resampling episodes and injecting extra target hits.
- **E4 (secondary, later):** corpus B event study in half-years around 2022 H2, with a placebo launch in 2020 Q4.
- **Code:** `analysis/e1_ai_words.py`, `e2_templates.py`, `e3_exposure.py` (+ shared `common.py`, `summarize.py`). Each writes to `results/<experiment>/`.

## Limitations
ASR normalization, possible AI-written scripts, topic drift (handled by the AI-talk filter and AI-themed titles), small sample, guests not separated from hosts.
