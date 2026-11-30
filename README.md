# AI Stock Screener

Describe the stocks you want in plain English, for example *"Find me 10 travel stocks with strong momentum"*, and the screener turns your request into a set of scoring rules. It then ranks stocks from the S&P 500, NASDAQ-100 and Russell 2000 against those rules.

## How it works

1. **Universe:** gathers the S&P 500, NASDAQ-100 and Russell 2000 tickers and downloads price and fundamental data with [yfinance](https://github.com/ranaroussi/yfinance).
2. **Request parsing:** a local LLM running in [Ollama](https://ollama.com) (`qwen2.5:7b` by default) reads your request and picks variables, weights, filters, sectors and a trading style. If Ollama isn't running, a built-in keyword parser takes over.
3. **Screening:** stocks are filtered, each chosen variable is normalized, and a weighted score is computed. If too few stocks pass every rule, the filters are loosened step by step until the list is full. The **Match** column shows how each stock qualified.

The variables cover momentum (returns over 1 day to 12 months), technicals (RSI, SMAs, ATR, Bollinger position), volume (spikes and trend) and fundamentals (ROE, margins, valuation ratios, growth and more).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional, for better request parsing: install [Ollama](https://ollama.com) and pull the model:

```bash
ollama pull qwen2.5:7b
```

## Usage

**Web app (Streamlit):**

```bash
streamlit run app.py
```

Type a request, choose how many results you want and a scoring style (or leave it on Auto), then click **Scan stocks**. You can download the results as a CSV.

**Command line:** runs the default pipeline with the `swing_trading` style and writes `top20.csv`:

```bash
python run.py
```

### Example requests

- Show me 15 undervalued growth stocks
- Give me 8 high volatility stocks for day trading
- Find 20 stocks that have pulled back and are due for a bounce
- I want quality stocks with high ROE and good momentum
- Show me 10 oversold stocks with volume spikes

### Scoring styles

`swing_trading`, `short_term_momentum`, `growth_breakout`, `value_swing`, `volatility_play`, `mean_reversion`, `institutional_interest`

## Configuration

These optional environment variables can go in a `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Address of the Ollama server |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Model used to parse requests |
| `OLLAMA_TIMEOUT` | `60` | Request timeout in seconds |

## Project layout

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `run.py` | Command-line pipeline |
| `universe.py` | Gathers index tickers and market data |
| `screening.py` | Variable pool, trading styles, filtering and scoring |
| `ai_parser.py` | Ollama and keyword request parsers |
| `ai_screener.py` | Connects parsing and screening, including the loosened-filter fallback |
| `test_key.py`, `list_models.py`, `test_vertex.py` | Old scripts for testing Gemini and Vertex AI (not used by the app) |

## Disclaimer

This is a personal project for learning and research. It is not financial advice.
