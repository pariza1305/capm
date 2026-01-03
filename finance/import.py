import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Choose stock and market index
stock_ticker = input("Enter stock ticker (e.g. AAPL): ")
market_ticker = input("Enter market index ticker (e.g. ^GSPC): ")


# Download recent 2 years of data
stock = yf.download(stock_ticker, period="2y")
market = yf.download(market_ticker, period="2y")

print("Stock data:")
print(stock.head())

print("\nMarket data:")
print(market.head())

# Compute daily returns
stock_returns = stock['Close'].pct_change().dropna()
market_returns = market['Close'].pct_change().dropna()

print("\nStock returns:")
print(stock_returns.head())

print("\nMarket returns:")
print(market_returns.head())

# Combine returns into one DataFrame
data = pd.concat([stock_returns, market_returns], axis=1)
data.columns = ['Stock', 'Market']
data.dropna(inplace=True)

print("\nCombined data:")
print(data.head())

# Run linear regression: Stock = alpha + beta * Market
beta, alpha = np.polyfit(data['Market'], data['Stock'], 1)

print("\nCAPM Results:")
print("Beta:", beta)
print("\nInterpretation:")
if beta > 1:
    print("The stock is more volatile than the market (beta > 1).")
elif beta < 1:
    print("The stock is less volatile than the market (beta < 1).")
else:
    print("The stock moves roughly in line with the market (beta ≈ 1).")

print("Alpha:", alpha)

# Plot CAPM regression
plt.figure(figsize=(8, 6))
plt.scatter(data['Market'], data['Stock'], alpha=0.5, label='Daily Returns')
plt.plot(
    data['Market'],
    beta * data['Market'] + alpha,
    color='red',
    label='CAPM Regression Line'
)

plt.xlabel("Market Returns")
plt.ylabel("Stock Returns")
plt.title("CAPM: Stock Returns vs Market Returns")
plt.legend()
plt.grid(True)
plt.show()
