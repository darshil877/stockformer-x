# Stockformer-X: A Leak-Free Re-evaluation of Wavelet and Self-Attention Stock Selection on Indian Equities

Darshil Singh

## Abstract

Stockformer (Ma et al., 2024) reports that a wavelet-decomposed, multi-task self-attention network outperforms ten baselines on Chinese A-shares. We re-evaluate the approach on 105 Indian (NSE) stocks from 2015 to 2026 using only free data and free compute, under a stricter protocol: a causal learnable wavelet layer, factor selection on training days only, output selection on validation days, 28 walk-forward windows (2,268 out-of-sample days), transaction costs, and multiple random seeds. We find a real but small short-term reversal signal (single-factor daily RankIC 0.016, t = 4.7) and a training-only factor composite that captures part of it (RankIC 0.011, t = 3.2). The Stockformer-X network averages about 0.003 RankIC over three seeds, statistically indistinguishable from LightGBM (0.006), and the seed-to-seed spread (0.007) is larger than every ablation effect. After 0.15% cost per side, no strategy beats an equal-weight portfolio of the same stocks, and six of ten tested strategy-rule combinations trail it significantly. The paper's claims did not replicate in this setting.

## 1. Introduction

Cross-sectional stock selection ranks stocks by predicted next-day return and holds the top of the ranking. Stockformer combines 360 price-volume factors (Alpha360), a discrete wavelet transform that splits returns into low- and high-frequency parts, a dual-frequency spatiotemporal encoder with graph embeddings, and multi-task heads for return and direction. The paper reports a directional accuracy of 57.46%, a mean IC of 0.029, and large backtest returns on CSI 300 stocks.

We ask whether these gains survive a protocol designed to remove look-ahead and selection effects, on a different market, with realistic costs. Our contributions:

1. A zero-cost, fully reproducible pipeline (free data, free GPU, no paid APIs or LLMs).
2. Leak-free upgrades: a causal learnable wavelet, training-window factor selection, validation-based head blending.
3. A walk-forward evaluation with Newey-West significance tests, an ablation study with seed noise, and a cost-aware backtest.
4. An honest negative result: the architecture adds no measurable signal over a simple composite or LightGBM.

## 2. Data

Daily Open, High, Low, Close and Volume for 105 NSE stocks were downloaded from Yahoo Finance via `yfinance`, adjusted for splits and dividends, covering 2015-03-31 to 2026-12-04. Yahoo provides no VWAP, so a typical-price proxy (High + Low + Close) / 3 is used. A stock enters the tradable universe only after 60 days of history, so between 97 and 105 stocks are valid on any day.

**Features.** Following Alpha360, six groups of 60 lagged ratios (close, open, high, low, vwap relative to today's close; volume relative to today's volume) give 360 features. Ratios are clipped to [0, 10], z-scored across stocks each day, and clipped to ±3. Using only same-day cross-sectional statistics avoids look-ahead.

**Target.** The label is the return from the close of day t+1 to the close of day t+2, minus that day's cross-sectional mean. The signal is computed at the close of day t and traded one day later.

## 3. Method

### 3.1 Evaluation protocol

Walk-forward windows of 486 training, 81 validation and 81 test days, with 3-day gaps between segments (labels look 2 to 3 days ahead), advanced by 81 days. This yields 28 windows with test periods from 2017-07-27 to 2026-09-30 (2,268 days). The main metric is the daily RankIC (Spearman correlation across stocks between predicted and realised returns), summarised by its mean and a Newey-West t-statistic (5 lags). Model comparisons use paired daily differences.

### 3.2 Baselines

- **LightGBM:** 500 trees, learning rate 0.03, 31 leaves, early stopping on validation days.
- **Ridge:** regularisation strength chosen from {10^2 ... 10^5} on validation days.
- **IC-filter composite:** for each window, score every factor by its ICIR on training days only, keep the top K by absolute ICIR (K in {1, 5, 10, 20, 50}, chosen on validation days), and combine them with signed ICIR weights.
- **CLOSE1 (hindsight):** one factor, chosen after seeing test results. It is a reference, not a fair competitor.

### 3.3 Stockformer-X

The model takes 20 days of history and predicts two days ahead. A causal learnable wavelet layer (left-padded convolution, initialised from the Daubechies-4 filters) splits the return series into low- and high-frequency streams, with no access to future days. The low stream passes through temporal self-attention and the high stream through dilated causal convolution. In each encoder layer, stocks attend to each other with added embeddings: a Laplacian positional encoding of the stock-correlation graph (16 eigenvectors, built from training-day returns only) and a time-slot embedding. A fusion decoder uses the low stream as the attention query. Four heads predict return and direction for the full and low-frequency streams. The loss is MAE plus lambda times binary cross-entropy (lambda = 2, as in the paper). Settings: 64 dimensions, 4 heads, 2 layers, dropout 0.2, Adam with learning rate 1e-3, batch size 16, early stopping. The model is given the top 20 factors selected on training days, and the final score blends the return and direction heads with a weight chosen on validation days. Training used a free Kaggle GPU (about 20 minutes for 28 windows).

### 3.4 Backtest

TopK-Dropout portfolios (hold K stocks, replace the N lowest-ranked at each rebalance) with four rules: hold 10 / replace 2 / daily; hold 20 / 2 / daily; hold 20 / 6 / every 5 days; hold 30 / 6 / every 5 days. Costs are swept from 0% to 0.15% per side. Benchmarks are an equal-weight buy-and-hold portfolio of all 105 stocks and the Nifty 50 price index. The risk-free rate for the Sharpe ratio is 6.5%.

## 4. Results

### 4.1 Signal quality

| Model | Mean daily RankIC | t-stat | Days positive |
|---|---|---|---|
| CLOSE1 (hindsight) | 0.0162 | 4.7 | 56% |
| IC-filter composite | 0.0107 | 3.2 | 53% |
| LightGBM | 0.0059 | 2.3 | 52% |
| Stockformer-X (k = 20) | 0.0055 | 1.9 | 52% |
| Ridge | 0.0043 | 1.4 | 52% |

Paired daily differences (positive means the first model is better):

| Comparison | Difference | t-stat |
|---|---|---|
| Stockformer-X minus LightGBM | -0.0004 | -0.1 |
| Stockformer-X minus composite | -0.0051 | -1.2 |
| Composite minus LightGBM | +0.0048 | +1.6 |
| Composite minus Ridge | +0.0064 | +1.9 |
| CLOSE1 minus composite | +0.0056 | +1.8 |

No pairwise difference is significant. The most frequently selected training-window factors (OPEN0, LOW0, VWAP0, CLOSE1) describe how far a stock moved during the day relative to its close, which is a short-term reversal effect: stocks that sold off tend to rebound over the next one to two days. The effect fades by about five days (single-factor t-statistics below 2 at horizons of 5 and 10 days). A 30-stock pilot with all 360 features gave the same ordering (window-average RankIC 0.0014 for Stockformer-X and 0.0022 for LightGBM).

### 4.2 Ablation and seed noise

| Variant | RankIC | RankICIR |
|---|---|---|
| Full model, seed 0 | 0.0056 | 0.0400 |
| Full model, seed 1 | -0.0014 | -0.0093 |
| Full model, seed 2 | 0.0059 | 0.0402 |
| w/o wavelet | 0.0022 | 0.0133 |
| fixed (non-learnable) wavelet | 0.0040 | 0.0271 |
| w/o temporal modules | 0.0062 | 0.0437 |
| w/o graph and time-slot embeddings | 0.0032 | 0.0205 |
| w/o fusion attention | 0.0058 | 0.0373 |
| return head only | 0.0046 | 0.0338 |
| direction head only | 0.0054 | 0.0350 |

Values are 28-window averages of the per-window RankIC, one training run each. The identical full model ranges from -0.0014 to 0.0059 across seeds (mean 0.0034, spread 0.0073). Every variant lies inside this range, so no component shows a measurable effect. The paper's ablation (its Table 6) reports that removing any component lowers IC; we could not reproduce this, and a single run per variant cannot detect effects smaller than the seed spread.

### 4.3 Backtest

Annualised return (%) after 0.15% cost per side:

| Model | Hold 10 / 2 / daily | Hold 20 / 2 / daily | Hold 20 / 6 / 5d | Hold 30 / 6 / 5d |
|---|---|---|---|---|
| IC-filter composite | 4.0 | 11.0 | 10.2 | 12.9 |
| LightGBM | 7.7 | 11.9 | 13.0 | 14.8 |
| Ridge | 6.0 | 13.8 | 16.9 | 18.5 |
| Stockformer-X | 1.6 | 11.0 | 12.4 | 12.9 |
| CLOSE1 (hindsight) | 4.6 | 10.2 | 17.4 | 16.9 |

Benchmarks: equal-weight 105 stocks 18.5% per year (volatility 17.4%, Sharpe 0.69, maximum drawdown 38.0%); Nifty 50 price index 9.4% (Sharpe 0.24, maximum drawdown 38.4%). Before costs, strategies earned 15% to 25% a year. Holding 10 stocks and trading daily turns over about 40% of the portfolio each day, so costs consume most of the gross edge. Cheaper rules (larger portfolios, five-day rebalancing) cut turnover to about 8% per day.

Paired tests of daily net returns against equal-weight holding (Newey-West):

| Model | Rule | Excess (% per year) | t-stat |
|---|---|---|---|
| IC-filter composite | hold 20 / 2 / daily | -6.3 | -2.4 |
| IC-filter composite | hold 30 / 6 / 5d | -4.7 | -2.5 |
| LightGBM | hold 20 / 2 / daily | -5.3 | -2.3 |
| LightGBM | hold 30 / 6 / 5d | -2.5 | -1.5 |
| Ridge | hold 20 / 2 / daily | -3.3 | -1.3 |
| Ridge | hold 30 / 6 / 5d | +0.3 | +0.2 |
| Stockformer-X | hold 20 / 2 / daily | -6.8 | -3.1 |
| Stockformer-X | hold 30 / 6 / 5d | -4.9 | -2.6 |
| CLOSE1 (hindsight) | hold 20 / 2 / daily | -6.7 | -3.0 |
| CLOSE1 (hindsight) | hold 30 / 6 / 5d | -0.7 | -0.4 |

No strategy is significantly ahead of equal-weight, and six of ten are significantly behind. A reversal signal of this size does not survive realistic Indian trading costs at daily turnover.

## 5. Discussion

**Why the paper's gains did not replicate.** We cannot attribute the difference to a single cause without the authors' full experimental pipeline, but several factors differ. (i) The paper applies the wavelet transform to return matrices and filters factors with IC computed on periods that overlap the test windows; we removed both and cannot confirm they affected the paper's numbers. (ii) The Chinese A-share market has a large retail share and may carry more short-horizon predictability than liquid Indian stocks. (iii) Per-window training data is small (about 50,000 stock-days), which favours simple models. (iv) The paper does not report seed-to-seed variation, which we found to exceed every architectural effect. (v) The paper's headline backtest returns come from three-month windows with five stocks, which are highly variable.

**What does work.** The one robust finding is the short-term reversal effect. A composite that selects factors on training days only captures part of it (t = 3.2) with no hindsight, and is the best honest model here.

## 6. Limitations

- **Survivorship bias:** the stock list is today's large and mid caps, which flatters every number, including the benchmark.
- **Proxy and omitted inputs:** VWAP is a typical-price proxy, and the paper's industry and market-cap neutralisation was not applied.
- **Execution model:** flat per-side costs, no market impact, fills at the next close, and no exact tax slabs.
- **Selection effects:** several trading rules were tried, so the best row is optimistic. CLOSE1 was chosen with hindsight and is shown only as a reference.
- **Ablation power:** one run per variant, three seeds for the full model only. Hyperparameters (k = 20, 64 dimensions) were not tuned.
- **Benchmarks:** the Nifty 50 series is price-only (no dividends), and the equal-weight benchmark is buy-and-hold with no rebalancing costs.
- **Horizon:** only next-day prediction was tested.

## 7. Future work

Longer horizons (5 to 10 days), where costs matter less; point-in-time index constituents to remove survivorship bias; a larger universe (Nifty 500) to increase the cross-section; industry and size neutralisation; more seeds and hyperparameter search; and intraday data.

## 8. Reproducibility

Code, results and the interactive dashboard are available at https://github.com/darshil877/stockformer-x and https://stockformer-x.webcraftstudio.workers.dev/. Every number in this report comes from the scripts in `src/` (run order in the README). The stack is free: yfinance, PyTorch, LightGBM, scikit-learn, PyWavelets and a free Kaggle GPU.

## References

- Ma, B., Xue, Y., Lu, Y., & Chen, J. (2024). Stockformer: A price-volume factor stock selection model based on wavelet transform and multi-task self-attention networks. arXiv:2401.06139.
- Jegadeesh, N. (1990). Evidence of predictable behavior of security returns. Journal of Finance, 45(3), 881-898.
- Lehmann, B. N. (1990). Fads, martingales, and market efficiency. Quarterly Journal of Economics, 105(1), 1-28.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica, 55(3), 703-708.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30.
- Vaswani, A., et al. (2017). Attention is all you need. Advances in Neural Information Processing Systems, 30.