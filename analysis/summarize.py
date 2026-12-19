"""Collect the three primary results, apply Holm correction, write results/summary.md."""
import json
import common as c

S = {e: json.loads((c.RESULTS / d / 'summary.json').read_text())
     for e, d in [('E1', 'e1_ai_words'), ('E2', 'e2_templates'), ('E3', 'e3_exposure')]}
order = sorted(S, key=lambda e: S[e]['primary']['p'])
holm, running = {}, 0.0
for i, e in enumerate(order):
    running = max(running, min(1.0, (len(order) - i) * S[e]['primary']['p'])); holm[e] = running

lines = ['# Primary results (corpus A, AI-talk filter on)', '',
         '| Exp | Question | Effect | 95% CI | p | Holm p |', '|---|---|---|---|---|---|']
for e in ['E1', 'E2', 'E3']:
    p = S[e]['primary']
    eff = p.get('ratio', p.get('ratio_of_ratios_high_vs_low'))
    ci = p.get('ci_ratio', p.get('ci'))
    lines.append(f"| {e} | {S[e]['question']} | {eff:.2f} | {ci[0]:.2f}–{ci[1]:.2f} | {p['p']:.3f} | {holm[e]:.3f} |")
lines += ['', 'Effect: ratio-of-ratios (post/pre of target rate ÷ post/pre of synonym rate); for E3, high-exposure effect ÷ low-exposure effect. 1 = no change.']
for e, k in [('E1', 'mde_80pct_power'), ('E2', 'mde_80pct_power')]:
    lines.append(f"- {e} smallest ratio detectable with 80% power: {S[e].get(k)}")
(c.RESULTS / 'summary.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
