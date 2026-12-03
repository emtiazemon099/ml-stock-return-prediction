"""
Machine learning pipeline for US large-cap tech stocks (2018-2024).

Steps
  1. Download daily prices (yfinance) for 12 stocks and the S&P 500
  2. Explore the universe with PCA + K-Means
  3. Monte Carlo portfolio simulation (minimum-variance and max-Sharpe portfolios)
  4. Clean data and engineer 14 features
  5. Chronological train/test split, time-series cross-validation
  6. Compare Ridge, Random Forest, LightGBM and XGBoost
  7. Evaluate on the unseen test period (MSE, MAE, R2, directional accuracy)
  8. Backtest a long-only top-k strategy against the S&P 500

Outputs go to ./outputs (tables as CSV, figures as PNG).
Set the environment variable QUICK=1 for a fast smoke test with fewer search iterations.
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META",
           "TSLA", "NFLX", "AMD", "INTC", "QCOM", "ADBE"]
BENCHMARK = "^GSPC"
START_DATE, END_DATE = "2018-01-01", "2024-12-31"

RISK_FREE = 0.04            # annual, used for Sharpe ratios
N_PORTFOLIOS = 10_000       # Monte Carlo portfolios
TRAIN_FRACTION = 0.8        # chronological split
N_ITER = 3 if os.environ.get("QUICK") == "1" else 30
STRATEGY_MODEL = "Random Forest"   # model used for the backtest (see README note)
TOP_K = 4                   # stocks held each day
TX_COST = 0.001             # 10 bps per unit of turnover
CAPITAL = 100_000
SEED = 42

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
np.random.seed(SEED)

# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
raw = yf.download(TICKERS + [BENCHMARK], start=START_DATE, end=END_DATE,
                  auto_adjust=True, progress=False)
close = raw["Close"].copy()
volume = raw["Volume"].copy()
print(f"Source: Yahoo Finance | {close.index.min().date()} to {close.index.max().date()} "
      f"| {len(close)} trading days | {close.shape[1]} tickers")
print("Missing values per ticker:\n", close.isna().sum().to_string(), "\n")

# ----------------------------------------------------------------------------
# 2. Unsupervised exploration: PCA + K-Means
# ----------------------------------------------------------------------------
returns_all = close[TICKERS].pct_change().dropna()
stock_scaled = StandardScaler().fit_transform(returns_all.T)
pca = PCA(n_components=2, random_state=SEED)
coords = pca.fit_transform(stock_scaled)
clusters = KMeans(n_clusters=3, random_state=SEED, n_init=10).fit_predict(stock_scaled)

fig, ax = plt.subplots(figsize=(9, 6))
sc = ax.scatter(coords[:, 0], coords[:, 1], c=clusters, cmap="Set1", s=120, edgecolors="black")
for i, t in enumerate(TICKERS):
    ax.annotate(t, (coords[i, 0] + 0.3, coords[i, 1] + 0.3), fontsize=9)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
ax.set_title("Stock universe: PCA with K-Means clusters")
ax.legend(*sc.legend_elements(), title="Cluster")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/pca_kmeans_clusters.png", dpi=150)
plt.close()
for k in sorted(set(clusters)):
    print(f"Cluster {k}: {[t for t, c in zip(TICKERS, clusters) if c == k]}")

# ----------------------------------------------------------------------------
# 3. Risk-return profile and Monte Carlo portfolios
# ----------------------------------------------------------------------------
returns = close[TICKERS].pct_change().dropna()
ann_ret, ann_vol = returns.mean() * 252, returns.std() * np.sqrt(252)
print("\nAnnualised return and volatility:\n",
      pd.DataFrame({"Return": ann_ret, "Volatility": ann_vol}).round(4).to_string())

plt.figure(figsize=(9, 7))
sns.heatmap(returns.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation matrix of daily returns")
plt.tight_layout()
plt.savefig(f"{OUT}/correlation_matrix.png", dpi=150)
plt.close()

cov_matrix = returns.cov() * 252
p_ret, p_risk, p_sharpe = (np.zeros(N_PORTFOLIOS) for _ in range(3))
p_weights = np.zeros((N_PORTFOLIOS, len(TICKERS)))
for i in range(N_PORTFOLIOS):
    w = np.random.dirichlet(np.ones(len(TICKERS)))
    p_ret[i] = w @ ann_ret.values
    p_risk[i] = np.sqrt(w @ cov_matrix.values @ w)
    p_sharpe[i] = (p_ret[i] - RISK_FREE) / p_risk[i]
    p_weights[i] = w
i_min, i_max = np.argmin(p_risk), np.argmax(p_sharpe)

fig, ax = plt.subplots(figsize=(11, 7))
sc = ax.scatter(p_risk, p_ret, c=p_sharpe, cmap="viridis", s=5, alpha=0.4)
plt.colorbar(sc, label="Sharpe ratio")
ax.scatter(p_risk[i_min], p_ret[i_min], color="red", marker="*", s=250, label="Minimum variance")
ax.scatter(p_risk[i_max], p_ret[i_max], color="gold", marker="*", s=250, label="Maximum Sharpe")
ax.set_xlabel("Annualised volatility")
ax.set_ylabel("Annualised return")
ax.set_title(f"Efficient frontier ({N_PORTFOLIOS:,} random portfolios)")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/efficient_frontier.png", dpi=150)
plt.close()

for label, i in [("Minimum variance", i_min), ("Maximum Sharpe", i_max)]:
    print(f"\n{label}: return {p_ret[i]:.4f} | risk {p_risk[i]:.4f} | Sharpe {p_sharpe[i]:.4f}")
    print(pd.Series(p_weights[i], index=TICKERS).sort_values(ascending=False).round(3).head(5).to_string())

# ----------------------------------------------------------------------------
# 4. Cleaning and feature engineering
# ----------------------------------------------------------------------------
price_data = close[TICKERS].ffill().dropna()
volume_data = volume[TICKERS].reindex(price_data.index).ffill()
benchmark_price = close[BENCHMARK].reindex(price_data.index).ffill()

asset_returns = price_data.pct_change().dropna()
market_returns = benchmark_price.pct_change().dropna()
flags = IsolationForest(contamination=0.01, random_state=SEED).fit_predict(asset_returns)
print(f"\nClean dataset: {asset_returns.shape[0]} days x {asset_returns.shape[1]} assets | "
      f"{(flags == -1).sum()} extreme-return days flagged (kept: they carry real risk information)")


def build_features(price, vol, market_ret):
    """14 predictors for one stock, plus the next-day return as the target."""
    df = pd.DataFrame(index=price.index)
    ret = price.pct_change()

    df["momentum_10"] = price.pct_change(10)
    df["momentum_21"] = price.pct_change(21)

    delta = price.diff()
    gains = delta.clip(lower=0).rolling(14, min_periods=7).mean()
    losses = (-delta.clip(upper=0)).rolling(14, min_periods=7).mean()
    df["rsi_14"] = 100 - 100 / (1 + gains / losses)

    macd_line = price.ewm(span=12, adjust=False).mean() - price.ewm(span=26, adjust=False).mean()
    df["macd"] = macd_line
    df["macd_hist"] = macd_line - macd_line.ewm(span=9, adjust=False).mean()

    df["realised_vol_20"] = ret.rolling(20, min_periods=10).std() * np.sqrt(252)
    df["sma20_ratio"] = price / price.rolling(20, min_periods=10).mean()
    df["sma50_ratio"] = price / price.rolling(50, min_periods=20).mean()
    df["skew_20"] = ret.rolling(20, min_periods=10).skew()

    mkt = market_ret.reindex(ret.index)
    df["beta_60"] = ret.rolling(60, min_periods=30).cov(mkt) / mkt.rolling(60, min_periods=30).var()

    df["ret_1d"] = ret
    df["ret_5d"] = price.pct_change(5)

    mid, spread = price.rolling(20, min_periods=10).mean(), price.rolling(20, min_periods=10).std()
    df["bb_percent"] = (price - (mid - 2 * spread)) / (4 * spread)

    v = vol.astype(float)
    df["volume_ratio"] = v / v.rolling(20, min_periods=10).mean()

    df["target"] = ret.shift(-1)       # next-day return (what we predict)
    return df


frames = []
for stock in TICKERS:
    f = build_features(price_data[stock], volume_data[stock], market_returns)
    f["ticker"] = stock
    frames.append(f)
panel = pd.concat(frames).dropna().sort_index()
FEATURES = [c for c in panel.columns if c not in ("target", "ticker")]
print(f"Panel dataset: {panel.shape[0]:,} rows x {len(FEATURES)} features")

# ----------------------------------------------------------------------------
# 5. Chronological split (no shuffling) and scaling fitted on training data only
# ----------------------------------------------------------------------------
dates = panel.index.unique().sort_values()
split_date = dates[int(len(dates) * TRAIN_FRACTION)]
train, test = panel[panel.index <= split_date], panel[panel.index > split_date]
scaler = StandardScaler()
X_train = scaler.fit_transform(train[FEATURES].values)
X_test = scaler.transform(test[FEATURES].values)
y_train, y_test = train["target"].values, test["target"].values
print(f"Train: {len(train):,} rows (to {split_date.date()}) | Test: {len(test):,} rows")

# ----------------------------------------------------------------------------
# 6. Model comparison with time-series cross-validation
# ----------------------------------------------------------------------------
MODELS = {
    "Ridge": (Ridge(), {"alpha": np.logspace(-3, 3, 50)}),
    "Random Forest": (RandomForestRegressor(random_state=SEED, n_jobs=-1), {
        "n_estimators": [200, 400, 600, 800], "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 5],
        "max_features": ["sqrt", "log2"]}),
    "LightGBM": (LGBMRegressor(random_state=SEED, n_jobs=-1, verbosity=-1), {
        "n_estimators": [200, 400, 600], "max_depth": [3, 5, 7, -1],
        "learning_rate": [0.01, 0.05, 0.1], "subsample": [0.7, 0.8, 1.0]}),
    "XGBoost": (XGBRegressor(objective="reg:squarederror", random_state=SEED,
                             n_jobs=-1, verbosity=0), {
        "n_estimators": [200, 400, 600, 800], "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1], "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0]}),
}

tscv = TimeSeriesSplit(n_splits=5)
mse_zero = mean_squared_error(y_test, np.zeros_like(y_test))   # "predict no move" baseline
fitted, rows = {}, []
for name, (model, grid) in MODELS.items():
    search = RandomizedSearchCV(model, grid, n_iter=N_ITER, cv=tscv,
                                scoring="neg_mean_squared_error", n_jobs=-1,
                                random_state=SEED)
    search.fit(X_train, y_train)
    pred = search.best_estimator_.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    rows.append({"Model": name,
                 "CV MSE": -search.best_score_,
                 "Test MSE": mse,
                 "Test MAE": mean_absolute_error(y_test, pred),
                 "Test R2": r2_score(y_test, pred),
                 "Directional accuracy": (np.sign(pred) == np.sign(y_test)).mean(),
                 "Beats zero baseline": mse < mse_zero})
    fitted[name] = (search.best_estimator_, pred)
    print(f"{name}: best params {search.best_params_}")

comparison = pd.DataFrame(rows).set_index("Model")
print("\n===== MODEL COMPARISON (test period) =====")
print(comparison.to_string(float_format=lambda x: f"{x:.8f}"))
comparison.to_csv(f"{OUT}/model_comparison.csv")

# Diagnostics for the model used in the backtest
best_model, y_pred = fitted[STRATEGY_MODEL]
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].hist(y_test - y_pred, bins=50, color="steelblue", edgecolor="black")
axes[0].axvline(0, color="red", linestyle="--")
axes[0].set_title("Residual distribution")
axes[1].scatter(y_pred, y_test, alpha=0.05, s=2)
axes[1].plot([-0.1, 0.1], [-0.1, 0.1], "r--")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
axes[1].set_title("Predicted vs actual")
if hasattr(best_model, "feature_importances_"):
    pd.Series(best_model.feature_importances_, index=FEATURES).sort_values().tail(10) \
        .plot(kind="barh", ax=axes[2], color="steelblue")
    axes[2].set_title("Top 10 feature importances")
for a in axes:
    a.grid(True, alpha=0.3)
plt.suptitle(f"Diagnostics: {STRATEGY_MODEL}")
plt.tight_layout()
plt.savefig(f"{OUT}/diagnostics_{STRATEGY_MODEL.replace(' ', '_').lower()}.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------------
# 7. Backtest: long-only top-k strategy from predicted next-day returns
# ----------------------------------------------------------------------------
def backtest(pred):
    t = test.copy()
    t["Pred"] = pred
    pred_pivot = t.pivot_table(values="Pred", index=t.index, columns="ticker")
    actual_pivot = t.pivot_table(values="target", index=t.index, columns="ticker")
    weights = pd.DataFrame(0.0, index=pred_pivot.index, columns=pred_pivot.columns)
    for d in pred_pivot.index:
        p = pred_pivot.loc[d].dropna()
        longs = p[p > 0].nlargest(TOP_K)
        if len(longs) > 0:
            weights.loc[d, longs.index] = 1.0 / len(longs)
    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights.iloc[0].abs().sum()
    gross = (weights * actual_pivot).sum(axis=1)
    return gross - turnover * TX_COST, turnover


def metrics(ret):
    rf_daily = RISK_FREE / 252
    cum = (1 + ret).cumprod()
    excess = ret - rf_daily
    down = ret[ret < 0].std()
    dd = (cum - cum.cummax()) / cum.cummax()
    var95 = np.percentile(ret, 5)
    return {"Total return": cum.iloc[-1] - 1,
            "Sharpe": excess.mean() / ret.std() * np.sqrt(252),
            "Sortino": excess.mean() / down * np.sqrt(252),
            "Max drawdown": dd.min(),
            "VaR 95% (daily)": var95,
            "CVaR 95% (daily)": ret[ret <= var95].mean(),
            "Final value ($)": CAPITAL * cum.iloc[-1]}


bench_ret = close[BENCHMARK].pct_change().dropna()
summary, curves = {}, {}
for name, (_, pred) in fitted.items():
    ret, turnover = backtest(pred)
    ret = ret.dropna()
    summary[f"{name} strategy"] = metrics(ret)
    summary[f"{name} strategy"]["Avg daily turnover"] = turnover.mean()
    curves[name] = ret
bench_test = bench_ret.reindex(curves[STRATEGY_MODEL].index).fillna(0)
summary["S&P 500 benchmark"] = metrics(bench_test)

results = pd.DataFrame(summary).T
print(f"\n===== BACKTEST (test period, {TX_COST:.2%} cost per unit turnover) =====")
print(results.to_string(float_format=lambda x: f"{x:,.4f}"))
results.to_csv(f"{OUT}/backtest_summary.csv")

cum_s = (1 + curves[STRATEGY_MODEL]).cumprod() * CAPITAL
cum_b = (1 + bench_test).cumprod() * CAPITAL
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [3, 1]})
ax1.plot(cum_s, label=f"ML strategy ({STRATEGY_MODEL})", linewidth=2)
ax1.plot(cum_b, label="S&P 500", linewidth=1.5, linestyle="--", color="gray")
ax1.set_ylabel("Portfolio value ($)")
ax1.set_title("Equity curve (test period)")
ax1.legend()
ax1.grid(True, alpha=0.3)
dd = (cum_s - cum_s.cummax()) / cum_s.cummax()
ax2.fill_between(dd.index, dd.values, 0, alpha=0.5, color="blue")
ax2.set_ylabel("Drawdown")
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/equity_curve.png", dpi=150)
plt.close()
print(f"\nSaved tables and figures to ./{OUT}/")
