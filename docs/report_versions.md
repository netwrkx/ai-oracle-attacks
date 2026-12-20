# Why the attack-success figures differ between course reports

All figures are for the LSTM oracle on returns, a 2% liquidation margin, the 5% filter threshold and ε = 2%.

| Report | How results were summarised | Adaptive attacker | No filter | Filter, attacker unaware | Filter, attacker aware |
|---|---|---|---|---|---|
| Stage 4, first version | main seed (42) only | penalised PGD only | 99.11% | 16.26% | 75.75% |
| Stage 4, revised | mean of 10 seeds | best of penalised PGD and a line search | 99.7% | 10.3% | 85.9% |
| Stage 4 v4, paper v6, final paper | mean of 10 seeds (equal to pooled counts) | best of penalised PGD, line search and the analytic bound | 99.7% (14,602/14,640) | 10.3% (1,506/14,640) | 89.4% (13,088/14,640) |

* The no-filter and unaware-attacker results for seed 42 are the same in every version (99.11% and 16.26%,
  `results/v4/asr_all.csv`). The change in those columns comes only from summarising 10 seeds instead of one.
* The aware-attacker column changed for two reasons: the summary over 10 seeds, and a stronger attacker.
  On seed 42 alone the attacker reaches 74.80% with penalised PGD only (the first report gave 75.75%; the
  attack was revised and fully specified when the 10 seeds were run), 88.25% with the line search added and
  90.03% with the analytic bound added.
* The runs themselves were not repeated for the final paper. Every count is read from saved outputs by
  `src/main_comparison.py`.
