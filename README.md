# Stock Sentiment Predictor

> Next-day stock price prediction combining NLP-based news sentiment with technical indicators using Random Forest Regression.

## Overview

Scrapes financial news headlines from Finviz for 10 major tickers, computes daily sentiment scores using VADER, merges with historical price data from yfinance, and trains a Random Forest model to predict next-day closing prices.

## Tickers Covered

`TSLA` · `AAPL` · `MSFT` · `GOOGL` · `AMZN` · `NVDA` · `META` · `NFLX` · `IBM` · `ORCL`

## Features Used

| Feature | Description |
|---|---|
| Open, High, Low, Close, Volume | Raw OHLCV price data |
| MA5, MA10 | 5 and 10-day moving averages |
| Volatility10 | 10-day rolling return std dev |
| Sentiment | Daily avg VADER compound score from news |

## Pipeline

```
Finviz News Scraper → VADER Sentiment → yfinance Price Data
        ↓
   Feature Engineering (MA, Volatility, Sentiment)
        ↓
   Random Forest Regressor (80/20 train-test split)
        ↓
   Next-Day Price Prediction + MSE Evaluation
```

## Tech Stack

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![NLTK](https://img.shields.io/badge/NLTK-3776AB?style=flat)](https://www.nltk.org)

`yfinance` · `BeautifulSoup` · `VADER` · `scikit-learn` · `pandas` · `matplotlib`

## Repository Structure

```
stock-sentiment-predictor/
├── stock_sentiment_predictor.ipynb   # full pipeline + visualizations
├── stock_sentiment_predictor.py # full pipeline + visualizations
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/princehooda9/stock-sentiment-predictor
cd stock-sentiment-predictor
pip install -r requirements.txt
jupyter notebook stock_sentiment_predictor.ipynb
```

> Note: Finviz scraping may be rate-limited. Run during off-peak hours or add delays between requests if needed.

## Licence

© 2026 Prince. All rights reserved.  
Publicly visible for portfolio and academic review only.
