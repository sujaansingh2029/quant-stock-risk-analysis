import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("images", exist_ok=True)

# Stocks
tickers = ["AAPL", "MSFT", "NVDA", "JPM", "GS", "V", "MA", "AMD", "SPY", "QQQ"]

# Download data
data = yf.download(tickers, start="2023-01-01", end="2024-12-31")["Close"]

# Clean data
data = data.dropna()

# Save raw data
data.to_csv("data/stock_data.csv")

# Returns
returns = data.pct_change().dropna()

# Risk-free rate
risk_free_rate = 0.04

# Summary table
summary = pd.DataFrame()
summary["Average Daily Return"] = returns.mean()
summary["Annualized Return"] = returns.mean() * 252
summary["Annualized Volatility"] = returns.std() * np.sqrt(252)
summary["Sharpe Ratio"] = (summary["Annualized Return"] - risk_free_rate) / summary["Annualized Volatility"]
summary["Total Return"] = (data.iloc[-1] / data.iloc[0]) - 1

# Sort
summary = summary.sort_values("Sharpe Ratio", ascending=False)

# Save summary
summary.to_csv("data/summary_metrics.csv")

# Correlation matrix
corr_matrix = returns.corr()
corr_matrix.to_csv("data/correlation_matrix.csv")

# Cumulative returns
cumulative_returns = (1 + returns).cumprod()
cumulative_returns.to_csv("data/cumulative_returns.csv")

# Print summary
print("\nSummary Metrics:\n")
print(summary)

# ------------------- PLOTS -------------------

# 1. Cumulative returns plot
plt.figure(figsize=(12, 6))
for col in cumulative_returns.columns:
    plt.plot(cumulative_returns.index, cumulative_returns[col], label=col)

plt.title("Cumulative Returns of Selected Stocks")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.legend()
plt.tight_layout()
plt.savefig("images/cumulative_returns.png")

# 2. Volatility chart
plt.figure(figsize=(10, 5))
summary["Annualized Volatility"].sort_values().plot(kind="bar")
plt.title("Annualized Volatility by Stock")
plt.ylabel("Volatility")
plt.tight_layout()
plt.savefig("images/volatility_comparison.png")

# 3. Sharpe ratio chart
plt.figure(figsize=(10, 5))
summary["Sharpe Ratio"].sort_values().plot(kind="bar")
plt.title("Sharpe Ratio by Stock")
plt.ylabel("Sharpe Ratio")
plt.tight_layout()
plt.savefig("images/sharpe_ratio_comparison.png")

print("\nDone. Check your data and images folders.")
# 4. Portfolio simulation (equal weight)

weights = [1/len(cumulative_returns.columns)] * len(cumulative_returns.columns)

portfolio_returns = cumulative_returns.pct_change().dropna().dot(weights)
portfolio_cumulative = (1 + portfolio_returns).cumprod()

plt.figure(figsize=(10,5))
plt.plot(portfolio_cumulative)
plt.title("Portfolio Growth (Equal Weight Strategy)")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.tight_layout()
plt.savefig("images/portfolio_growth.png")
portfolio_return = portfolio_returns.mean() * 252
portfolio_volatility = portfolio_returns.std() * (252 ** 0.5)
portfolio_sharpe = portfolio_return / portfolio_volatility

print("\nPortfolio Metrics:")
print("Return:", portfolio_return)
print("Volatility:", portfolio_volatility)
print("Sharpe:", portfolio_sharpe)