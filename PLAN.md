# The Modern Silk Road: LLM Influence on Unscripted Spoken English
 
## Research Question
Since ChatGPT's release (Nov 2022), has unscripted spoken English shifted toward LLM-associated vocabulary and discourse patterns within the same speakers?
 
## Data
- **Shows:** 20 English podcasts active 2020–2025, unscripted conversation.
  - 10 high-exposure (tech/science) from Anderson et al. Appendix C: https://github.com/fsu-nlp/ai-traces-ssl
  - 10 low-exposure (sports/comedy/cooking), feeds via Podcast Index: https://api.podcastindex.org
- **Windows:** Pre = 2020–21, Post = 2024–25 (skip 2022–23).
- **Sample:** 10 episodes per show per window → 400 episodes.
- **Transcription:** One fixed Whisper version for all episodes.
 
## Features (rate per 10k words)
- **AI words:** Anderson et al. target list.
- **Synonyms:** Their baseline synonym list (control).
- **Discourse templates:** ~5 regex patterns (e.g., "it's not X, it's Y", "let's break it down", "here's the thing").
 
## Experiments
| # | Experiment | Test |
|---|---|---|
| E1 | AI-word shift | Pre vs. post, paired by show; AI words vs. synonyms |
| E2 | Discourse-template shift | Same as E1, on templates |
| E3 | Exposure effect | Difference-in-differences: high- vs. low-exposure shows |
 
## Limitations
ASR normalization, possible AI-written scripts, topic drift (report with AI-themed episodes excluded), small sample.
 
