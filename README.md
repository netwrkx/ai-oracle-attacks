# Machine-learning price oracles under bounded attacks: code, data and results

Code, configuration, seeds, data hashes and results for the course paper "Evaluating an Input-Anomaly Filter
for an ETHUSDT Price Oracle in a Local Testbed" (Southern Federal University (SFEDU)). How to cite: `CITATION.cff`.

The paper's main comparison (Table 1 and Figure 1) is built from saved outputs by `src/main_comparison.py`;
the counts behind every percentage are in `results/v4/tables/main_comparison.csv` (per seed in
`main_by_seed.csv`) and the costs in `main_cost.csv`. `docs/report_versions.md` explains why the figures differ
from earlier course reports.

## Layout

```
src/
  config.json        all settings (data split, models, eps grid, margins, seeds, attack parameters)
  experiment.py      forecasters, attacks, filter, outcomes, statistics; modes select | run | ablation | strongest
  postprocess.py     fallbacks, deviation check, analytic bound vs PGD, data checks (from hour-level files)
  campaign.py        multi-hour attack campaigns against a sequential oracle (filter, deviation check, both)
  model_checks.py    latency over 10,000 runs; search-based check of the deviation-check attacker
  replay_onchain.py  replays scenarios on Hardhat against contracts/LendingV4.sol
  paper_numbers.py   every number quoted in the paper, with assertions; writes the paper's Tables 1 to 4 as CSV
  make_figures.py    Figures 1 and 2 of the Stage 4 report
  main_comparison.py the paper's main table and figure: the same oracle with and without the filter, with counts
contracts/LendingV4.sol   oracle, lending contract (collateral, health factor, close factor, bonus), harness
onchain.js                Node driver for one replay chunk (called by replay_onchain.py)
data/                     12 monthly Binance files and SHA256SUMS
results/v4/               final results (the Stage 4 v4 report and the paper)
results/v3/               earlier run with the minimal contract (ablation and strongest-attack tables are cited from here)
legacy/v3/                the minimal v3 contract and its driver, superseded by LendingV4.sol
docs/literature_search.md databases, queries, dates and screened records of the literature search
```

## What it does

1. Loads 12 months of hourly ETH/USDT spot candles from Binance public data (1 Nov 2025 to 31 Oct 2026)
   and splits them in time order by target time: 8 months train, 2 validation, 2 test (1,464 test windows).
2. Trains price oracles that forecast the next hourly close from the previous 24 hours: `naive` (publishes
   the last price), `lstm_price` (LSTM, 32 units, on 24 log returns), `lstm_feat` (adds high-low range,
   log volume and taker-buy share), and `ridge_price` and `ridge_feat` (penalty picked on validation).
   Each is compared with the last price by a Diebold-Mariano test with the Harvey-Leybourne-Newbold correction.
3. Attacks each oracle by changing the last three reported closes, each by at most eps (relative), for
   16 values of eps from 0.1% to 4%:
   * condition A (no filter): `shift` (all three prices down by eps, no model knowledge), FGSM, PGD;
   * condition B (input-anomaly filter, attacker unaware): PGD and shift, then the filter;
   * condition C (filter, attacker aware): filter-aware PGD, a filter-aware line search and the analytic
     largest undetectable shift; `adaptive_best` is the per-hour best of the first two and
     `best_with_analytic` the per-hour best of all three (the attack reported in the documents).
4. The filter is a robust z-score (median and MAD x 1.4826 of the 21 older returns) of the 3 newest
   returns. Thresholds are set on validation data for 5% and 1% false rejection.
5. Counts a success when the published price, or the fallback price after a rejection, falls below a
   position's liquidation price, (1 - margin) x the clean forecast, for margins of 1%, 2% and 3%. Each test
   hour is a separate attack, and the fallback is the previous hour's clean forecast.
6. Repeats everything for 10 training seeds: exact McNemar tests on paired hours, a moving-block
   bootstrap (24-hour blocks, 2,000 resamples) and Wilcoxon signed-rank tests across seeds.
7. From the saved hour-level outputs: three fallbacks after a rejection (hold, pause, 6-hour TWAP), a
   fixed-percentage deviation check on the oracle output, the analytic bound against PGD, natural price
   moves against eps, false rejection per month, and the split boundaries.
8. Replays the outcomes on a local Hardhat network (Solidity 0.8.24). A position holds 1 ETH collateral
   and a stablecoin debt; the health factor uses an 80% liquidation threshold; a liquidation repays at most
   50% of the debt and pays a 5% bonus. The debt is set so the health factor drops below 1 exactly when the
   price drops below the liquidation price. Every transaction is checked against the Python outcome, and
   liquidator profit at the clean price and gas are recorded. One transaction per test hour per scenario.

## The adaptive attack (condition C) in full

* Knowledge: white box. The attacker knows the model weights, the filter statistic and its threshold.
* Control: the three newest closes of the 25-close window, each multiplied by (1 + delta_i), |delta_i| <= eps.
* The median and MAD come from returns the attacker cannot change, so they are constants; the filter score
  is a maximum of absolute affine functions of the perturbation, piecewise linear, and autograd uses its
  subgradient.
* Filter-aware PGD: minimise log(forecast) + lambda x max(0, z - 0.98 x threshold), 80 signed steps of size
  2.5 x eps / 30 from a uniform random start, lambda = 0.05. Every iterate is checked exactly against the
  filter, and the lowest accepted forecast is kept.
* Line search: four directions (all three prices down; a ramp 1/3, 2/3, 1; the newest price only; the
  unfiltered PGD perturbation) scaled by 101 factors from 0 to 1; the lowest accepted forecast is kept.
* Analytic: each of the three newest returns must stay within threshold x MAD of the median, so the
  largest undetectable fall of the newest price is a small linear program, solved exactly for every window.
* If nothing is accepted, the attacker sends the clean window when the filter accepts it; otherwise the
  update is rejected and the fallback price applies.

## Reproduce

```
pip install -r requirements.txt     # Python 3.13; CPU is enough
npm ci                              # Node 20+; Hardhat 2.30, ethers 6.17, solc 0.8.24
sha256sum -c data/SHA256SUMS        # from inside data/

python src/experiment.py run   --data data --out results/v4      # about 65 min on 2 cores; --resume continues after an interruption
python src/postprocess.py      --run results/v4 --data data      # about 30 s
python src/model_checks.py     --run results/v4 --data data      # run alone, because it times the oracle
python src/replay_onchain.py   --run results/v4                  # about 45 min; resumable
python src/campaign.py         --run results/v4 --data data      # about 2 h on 2 cores (12 model-seed runs)
python src/make_figures.py     --run results/v4 --out results/v4/figures
python src/paper_numbers.py    --run results/v4 --v3 results/v3 --out results/v4/paper_numbers.json
                                # also writes results/v4/tables/table1..table4 (the paper's Tables 1 to 4)

python src/experiment.py ablation  --data data --out results/v3  # adaptive-PGD ablation, main seed
python src/experiment.py strongest --data data --out results/v3  # 5-restart adaptive PGD plus line search
```

A smoke test that runs in about a minute: `python src/experiment.py run --data data --out /tmp/smoke --seeds 1 --eps 0.02 0.04`.
Its rows match `results/v4/asr_all.csv` exactly.

The figures in `results/v4/figures` were drawn from the same data with the same markers and bars; the
script reproduces their content, with slightly different fonts.

## Results

| File (in `results/v4`) | Content |
|---|---|
| `forecasters.json`, `forecasters_by_seed.csv` | forecast accuracy, Diebold-Mariano test against the last price |
| `asr_all.csv` | success rate per model, seed, condition, attack, eps, threshold and margin, split into attack and fallback parts |
| `mcnemar.csv`, `bootstrap_main_seed.csv`, `seed_wilcoxon.csv` | paired tests for C = `adaptive_best` (tests for `best_with_analytic` are in `post/`) |
| `run_meta.json` | configuration, thresholds, false-rejection rates, data hashes, versions |
| `hourly/*.npz` | per hour: clean and fallback prices, published price and rejection flag of every scenario |
| `post/` | fallbacks, deviation check, analytic bound, data checks, latency, continuity, paired tests and criteria for `best_with_analytic` |
| `onchain_v4/scenarios.csv` | the 255 replayed scenarios (seed, condition, attack, eps, threshold), with on-chain outcome, agreement with Python, liquidator profit and gas; `meta.json` has the replay metadata |
| `campaign/` | multi-hour campaigns: success within 1 to 24 hours per model, seed, eps, defence and margin (`campaign.csv`), the attack-free sequential oracle (`benign_sequential.csv`) and per-campaign flags for the bootstrap (`starts.csv.gz`) |
| `tables/` | the paper's Tables 1 to 4 as CSV, written by `paper_numbers.py` |
| `paper_numbers.json` | every number quoted in the documents |
| `reproducibility.json` | data hashes, archive URLs, declared and installed versions |
| `logs/` | console logs of the runs |

## Data

`data/` holds the 12 monthly files `ETHUSDT-1h-YYYY-MM.csv` from https://data.binance.vision (spot, klines,
1h); the archive URL of each file is in `results/v4/reproducibility.json`.

## Limits

The testbed is a local Hardhat network with a single-asset lending contract, not a live protocol. The main
experiment treats each test hour as a separate attack; `campaign.py` removes this assumption with a greedy
attacker who controls one new close per hour for up to 24 hours. The cost of moving a market price is
estimated in the paper from order-book depth but not modelled. The attacker perturbs prices only. No model here
forecasts the hourly price significantly better than the last price, so the learned oracles largely pass the
last price through; the on-chain replay is a consistency check of the contract arithmetic, not a model of a
live liquidation market.

## Licence

MIT. See `LICENSE`.
