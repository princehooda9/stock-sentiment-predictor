import nltk
nltk.download('vader_lexicon', quiet=True)

import yfinance as yf
import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

plt.style.use("seaborn-v0_8")

HEADERS = {"User-Agent": "Mozilla/5.0"}

TICKERS = [
    "TSLA", "AAPL", "MSFT", "GOOGL", "AMZN",
    "NVDA", "META", "NFLX", "IBM", "ORCL"
]

sia = SentimentIntensityAnalyzer()


def scrape_news_finviz(ticker):
    """Scrape recent news headlines for a ticker from Finviz."""
    url = f"https://finviz.com/quote.ashx?t={ticker}"
    r = requests.get(url, headers=HEADERS)
    if r.status_code != 200:
        return pd.DataFrame(columns=["Date", "Time", "Headline"])

    soup = BeautifulSoup(r.text, "html.parser")
    news_table = soup.find(id="news-table")
    if news_table is None:
        return pd.DataFrame(columns=["Date", "Time", "Headline"])

    news_list = []
    for row in news_table.find_all("tr"):
        a, td = row.find("a"), row.find("td")
        if a is None or td is None:
            continue
        headline = a.get_text(strip=True)
        timestamp = td.get_text(strip=True)
        parts = timestamp.split()
        if len(parts) == 2:
            date, time_ = parts
        else:
            date = datetime.now().strftime("%Y-%m-%d")
            time_ = timestamp
        news_list.append([date, time_, headline])

    df = pd.DataFrame(news_list, columns=["Date", "Time", "Headline"])
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df.dropna(subset=["Date"])


def get_sentiment(headline):
    """Return VADER compound sentiment score for a headline."""
    try:
        return sia.polarity_scores(headline)["compound"]
    except Exception:
        return 0


def run_pipeline(ticker):
    """Run the full sentiment + price prediction pipeline for one ticker."""
    print(f"\n{'='*40}\nProcessing: {ticker}\n{'='*40}")

    # Sentiment
    news_df = scrape_news_finviz(ticker)
    news_df["Sentiment"] = news_df["Headline"].apply(get_sentiment)
    news_daily = news_df.groupby("Date")["Sentiment"].mean().reset_index()

    # Price data
    price_df = yf.download(ticker, start="2015-01-01").reset_index()
    price_df.columns = [col if isinstance(col, str) else col[0] for col in price_df.columns]

    # Feature engineering
    merged = price_df.merge(news_daily, on="Date", how="left")
    merged["Sentiment"] = merged["Sentiment"].fillna(0)
    merged["Return"] = merged["Close"].pct_change()
    merged["MA5"] = merged["Close"].rolling(5).mean()
    merged["MA10"] = merged["Close"].rolling(10).mean()
    merged["Volatility10"] = merged["Return"].rolling(10).std()
    merged["Target"] = merged["Close"].shift(-1)
    merged = merged.dropna().reset_index(drop=True)

    feature_cols = ["Open", "High", "Low", "Close", "Volume",
                    "MA5", "MA10", "Volatility10", "Sentiment"]

    X, y = merged[feature_cols], merged["Target"]
    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # Model
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    mse = mean_squared_error(y_test, pred)
    print(f"MSE: {mse:.4f}")

    # Plot
    plt.figure(figsize=(12, 5))
    plt.plot(y_test.values, linewidth=2, label="Actual")
    plt.plot(pred, linewidth=2, label="Predicted")
    plt.title(f"{ticker} — Next-Day Price Prediction with Sentiment")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"results/{ticker}_prediction.png", dpi=150)
    plt.show()

    return mse


if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)

    mse_list = {}
    for ticker in TICKERS:
        mse_list[ticker] = run_pipeline(ticker)

    print("\n========== FINAL RESULTS ==========")
    for t, m in mse_list.items():
        print(f"{t} → MSE: {m:.4f}")
    print(f"\nAverage MSE: {np.mean(list(mse_list.values())):.4f}")
