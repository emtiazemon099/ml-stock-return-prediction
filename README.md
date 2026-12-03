# Machine Learning for Stock Return Prediction (US Tech Stocks, 2018–2024)

An end-to-end Python pipeline that predicts next-day stock returns for 12 large US technology stocks, compares four machine learning models, and tests whether the predictions can be turned into a profitable long-only trading strategy against the S&P 500.

The project is built to be honest about how hard return prediction is. It uses a chronological train/test split, time-series cross-validation and a zero-return baseline, and it reports where the strategy did **not** beat the benchmark.

## Pipeline

1. **Data:** daily prices and volumes from Yahoo Finance (`yfinance`) for AAPL, MSFT, GOOGL, AMZN, NVDA, META, TSLA, NFLX, AMD, INTC, QCOM and ADBE, plus the S&P 500 as a benchmark.
2. **Unsupervised exploration:** PCA and K-Means to see how the stocks group by return behaviour (a large-cap cluster, a semiconductor/growth cluster and an outlier).
3. **Portfolio analysis:** Monte Carlo simulation of 10,000 portfolios to find the minimum-variance and maximum-Sharpe portfolios.
4. **Cleaning:** forward-fill short gaps, align calendars, and flag extreme days with an Isolation Forest (kept in the data, since they carry real risk information).
5. **Features (14):** momentum (10 and 21 days), RSI, MACD and histogram, realised volatility, 20 and 50-day moving average ratios, skewness, 60-day rolling market beta, 1 and 5-day returns, Bollinger %B and volume ratio.
6. **Models:** Ridge, Random Forest, LightGBM and XGBoost, each tuned with `RandomizedSearchCV` and `TimeSeriesSplit` (5 folds).
7. **Evaluation:** MSE, MAE, out-of-sample R², directional accuracy and a zero-return baseline.
8. **Backtest:** each day, hold the top 4 stocks with a positive predicted return (equal weight), with a 10 bps cost per unit of turnover, against the S&P 500.

**Leakage controls:** the 80/20 split is by date (no shuffling), the scaler is fitted on the training data only, and the target is the *next* day's return.

## Results

Test period: roughly the last 20% of the sample (about 2023–2024).

**Cross-validation vs test set**

| Model | CV MSE | Test MSE | Test R² | Directional accuracy | Beats zero baseline |
|---|---|---|---|---|---|
| Ridge | 0.000777444 | 0.000580364 | −0.0057 | 51.96% | No |
| Random Forest | 0.000777470 | 0.000576340 | 0.0013 | 53.82% | Yes |
| LightGBM | 0.000778372 | 0.000577601 | −0.0009 | 53.26% | Yes |
| XGBoost | 0.000780312 | 0.000577091 | −0.0000 | 52.83% | Yes |

**Backtest (starting capital $100,000)**

| Strategy | Total return | Sharpe | Max drawdown | Final value |
|---|---|---|---|---|
| Random Forest | 60.70% | 1.317 | −16.44% | $160,697 |
| XGBoost | 36.97% | 0.878 | −18.31% | $136,971 |
| LightGBM | 23.01% | 0.561 | −21.49% | $123,012 |
| Ridge | 21.50% | 0.531 | −15.74% | $121,505 |
| S&P 500 | 34.54% | 1.477 | −8.82% | $134,543 |

**What the results show**
- Ridge had the lowest CV error, but the margin over Random Forest was tiny and did not carry into the test period. Differences this small should not be read as real superiority.
- Random Forest was the best forecaster out of sample, with the lowest error, the highest directional accuracy and the only positive R² (0.0013). That R² is very small, which is normal for daily returns, where the signal-to-noise ratio is low.
- The Random Forest strategy earned the highest total return, but the **S&P 500 had a better Sharpe ratio (1.477 vs 1.317) and a smaller drawdown**. The model improved absolute return, not risk-adjusted return.
- The most important Random Forest features were `ret_1d`, `momentum_21`, `sma20_ratio`, `momentum_10` and `volume_ratio`.

*These numbers come from the run documented in my MSc coursework report. Yahoo Finance data is revised, so a fresh run can differ. The script applies a 10 bps cost, and the report's text was unsure whether its screenshots included costs, so check the cost treatment in your own run's `outputs/backtest_summary.csv`.*

## Limitations

- **Model selection on the test set:** the Random Forest was chosen as the strategy model after seeing test results, so the backtest is optimistic. A fairer design would fix the model beforehand or use walk-forward retraining.
- **Survivorship bias:** the universe is today's large surviving tech firms.
- **Narrow universe:** one sector theme, so conclusions may not transfer to other markets.
- **Simple costs:** a flat 10 bps ignores spreads, slippage and market impact, and daily rebalancing trades a lot (see `Avg daily turnover` in the output).
- **Regime risk:** relationships between features and returns change over time.
- **Education only:** not investment advice.

## How to run

```bash
git clone https://github.com/emtiazemon099/ml-stock-return-prediction.git
cd ml-stock-return-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python stock_return_prediction.py
```

The full run tunes four models with 30 search iterations each and can take several minutes. For a fast check that everything works, run `QUICK=1 python stock_return_prediction.py` (Windows PowerShell: `$env:QUICK=1; python stock_return_prediction.py`).

Outputs are written to `outputs/`:

- `model_comparison.csv`: CV and test metrics for all four models
- `backtest_summary.csv`: strategy and benchmark performance
- `equity_curve.png`, `diagnostics_random_forest.png`, `pca_kmeans_clusters.png`, `efficient_frontier.png`, `correlation_matrix.png`

To backtest a different model, change `STRATEGY_MODEL` at the top of the script.

## Files

| File | Purpose |
|---|---|
| `stock_return_prediction.py` | Full pipeline: data, clustering, Monte Carlo, features, models, evaluation, backtest |
| `requirements.txt` | Python dependencies |

## References

- Gu, S., Kelly, B. and Xiu, D. (2020) "Empirical asset pricing via machine learning", *Review of Financial Studies*, 33(5), pp. 2223–2273.
- Jegadeesh, N. and Titman, S. (1993) "Returns to buying winners and selling losers", *Journal of Finance*, 48(1), pp. 65–91.

## Author

Emtiaz Emon, MSc Fintech and Trading (Merit), University of Sunderland in London. https://www.linkedin.com/in/emtiaz-emon-131a5233a
