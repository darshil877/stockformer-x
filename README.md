# Stockformer-X

A leak-free, zero-cost re-test of the [Stockformer](https://arxiv.org/abs/2401.06139) stock-selection model
(wavelet transform + multi-task self-attention) on 105 Indian (NSE) stocks.

**Live dashboard:** https://stockformer-x.webcraftstudio.workers.dev/

## Main findings

- A real but small **short-term reversal** signal exists: stocks that fell during the day tend to bounce over
  the next 1 to 2 days. The best single factor (`CLOSE1`) has a daily RankIC of 0.016 (t = 4.7).
- A composite of factors chosen on **training days only** reaches RankIC 0.011 (t = 3.2). This is the best honest model.
- The Stockformer-X network scores about 0.003 RankIC averaged over 3 seeds, statistically indistinguishable
  from LightGBM (0.006). The paper's claim that the architecture beats tree models did not replicate here.
- The same model moves by about 0.007 RankIC from the random seed alone, which is larger than every
  ablation gap. No individual component showed a measurable effect.
- After 0.15% cost per side, no strategy clearly beats simply holding all 105 stocks equally.

## What is different from the paper

| Paper | Here |
|---|---|
| Wavelet applied to the full return series (can leak future data) | Causal, learnable wavelet layer |
| Factors filtered with IC measured on the test period | Factors selected on training days only |
| Output head (return vs trend) chosen per window after the backtest | Blend weight chosen on validation days |
| 14 windows, CSI 300, costs only on the strategy | 28 walk-forward windows, NSE, costs swept 0 to 0.15%, multiple trading rules |
| Single run per variant | Three seeds, so noise is visible |

## Reproduce

Requires Python 3.11+. Training uses a free Kaggle GPU (about 20 minutes for 28 windows).

```bash
python -m venv venv
venv\Scripts\activate                       # Mac/Linux: source venv/bin/activate
pip install yfinance pandas numpy pyarrow lightgbm scikit-learn torch PyWavelets

python src/download_data.py                 # prices -> data/prices.parquet
python src/build_features.py                # 360 factors + labels -> data/dataset.npz
python src/baseline_lgbm.py                 # LightGBM baseline
python src/baseline_ridge.py                # Ridge baseline
python src/baseline_icfilter.py             # factor-selection composite
python src/train.py --k 20 --tag sx_k20     # Stockformer-X (use a GPU)
python src/significance.py                  # paired tests
python src/backtest2.py                     # cost-aware backtest
python src/export_results.py                # -> web/data/results.json

cd web
python -m http.server 8000                  # open http://localhost:8000
```

Ablation flags for `train.py`: `--no_wavelet`, `--fixed_wavelet`, `--no_temporal`, `--no_graph`,
`--no_fusion`, `--loss reg|cla`, `--seed N`.

## Limitations

- Survivorship bias: the stock list is today's large and mid caps, which flatters every number.
- Yahoo Finance has no VWAP, so a typical-price proxy is used. Industry and market-cap neutralisation was not applied.
- Flat per-side costs, with no market impact, and fills at the next close.
- Several trading rules were tested, so the best row is optimistic. `CLOSE1` was chosen with hindsight.
- Ablation variants are single runs. Data comes from Yahoo Finance for research use. Not investment advice.

## Cost

Free data (yfinance), a free Kaggle GPU, open-source libraries. No paid APIs and no LLMs.