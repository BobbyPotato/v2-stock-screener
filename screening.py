import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import time

import logging
logging.getLogger('yfinance').setLevel(logging.ERROR)


# ============================================================================
# AI VARIABLE POOL & TRADING STYLES
# ============================================================================

VARIABLE_POOL = {
    # ----- MOMENTUM VARIABLES -----
    "ret_1d": {"category": "momentum", "description": "1-day return", "default_weight": 0.05},
    "ret_5d": {"category": "momentum", "description": "5-day return", "default_weight": 0.10},
    "ret_10d": {"category": "momentum", "description": "10-day return", "default_weight": 0.10},
    "ret_20d": {"category": "momentum", "description": "20-day return", "default_weight": 0.10},
    "ret_3m": {"category": "momentum", "description": "3-month return", "default_weight": 0.15},
    "ret_6m": {"category": "momentum", "description": "6-month return", "default_weight": 0.05},
    "ret_12m": {"category": "momentum", "description": "12-month return", "default_weight": 0.05},
    
    # ----- TECHNICAL VARIABLES -----
    "rsi_14": {"category": "technical", "description": "14-day RSI", "default_weight": 0.10},
    "sma_20": {"category": "technical", "description": "20-day SMA", "default_weight": 0.05},
    "sma_50": {"category": "technical", "description": "50-day SMA", "default_weight": 0.05},
    "atr_pct": {"category": "technical", "description": "ATR as % of price", "default_weight": 0.10},
    "daily_range": {"category": "technical", "description": "Daily high-low range %", "default_weight": 0.05},
    "bollinger_position": {"category": "technical", "description": "Bollinger Band position", "default_weight": 0.05},
    
    # ----- VOLUME VARIABLES -----
    "volume_spike": {"category": "volume", "description": "Volume spike ratio", "default_weight": 0.05},
    "volume_trend": {"category": "volume", "description": "Volume trend (5d vs 20d)", "default_weight": 0.03},
    
    # ----- FUNDAMENTAL VARIABLES -----
    "roe": {"category": "fundamental", "description": "Return on equity", "default_weight": 0.03},
    "roa": {"category": "fundamental", "description": "Return on assets", "default_weight": 0.02},
    "profit_margin": {"category": "fundamental", "description": "Profit margin", "default_weight": 0.02},
    "gross_margin": {"category": "fundamental", "description": "Gross margin", "default_weight": 0.02},
    "revenue_growth": {"category": "fundamental", "description": "Revenue growth", "default_weight": 0.05},
    "earnings_growth": {"category": "fundamental", "description": "Earnings growth", "default_weight": 0.05},
    "pe_ratio": {"category": "fundamental", "description": "P/E ratio", "default_weight": 0.02},
    "price_to_book": {"category": "fundamental", "description": "P/B ratio", "default_weight": 0.02},
    
    # ----- VOLATILITY VARIABLES -----
    "beta": {"category": "volatility", "description": "Beta", "default_weight": 0.05},
    "volatility_20d": {"category": "volatility", "description": "20-day volatility", "default_weight": 0.05},
    
    # ----- SENTIMENT VARIABLES -----
    "short_interest": {"category": "sentiment", "description": "Short interest %", "default_weight": 0.03},
    "analyst_rating": {"category": "sentiment", "description": "Analyst rating (buy/hold/sell)", "default_weight": 0.03},
}

# Trading style presets for AI
TRADING_STYLES = {
    "short_term_momentum": {
        "description": "Stocks with strong recent momentum for short-term trading",
        "variables": ["ret_5d", "ret_10d", "ret_3m", "rsi_14", "volume_spike", "atr_pct"],
        "weights": [0.25, 0.20, 0.20, 0.15, 0.10, 0.10],
        "filters": {"rsi_14": (30, 75), "avg_volume": 500000}
    },
    "swing_trading": {
        "description": "Stocks with pullbacks and good entry signals for swing trading",
        "variables": ["ret_5d", "ret_10d", "rsi_14", "atr_pct", "volume_spike"],
        "weights": [0.25, 0.20, 0.20, 0.20, 0.15],
        "filters": {"rsi_14": (30, 70), "avg_volume": 750000}
    },
    "growth_breakout": {
        "description": "Growth stocks with strong momentum and fundamentals",
        "variables": ["ret_3m", "ret_6m", "revenue_growth", "earnings_growth", "roe", "volume_spike"],
        "weights": [0.25, 0.15, 0.20, 0.15, 0.10, 0.15],
        "filters": {"revenue_growth": (0, None), "roe": (0, None)}
    },
    "value_swing": {
        "description": "Value stocks with swing trading setups",
        "variables": ["ret_5d", "rsi_14", "atr_pct", "pe_ratio", "price_to_book", "volume_spike"],
        "weights": [0.20, 0.20, 0.15, 0.15, 0.15, 0.15],
        "filters": {"pe_ratio": (0, 25), "price_to_book": (0, 3)}
    },
    "volatility_play": {
        "description": "High-volatility stocks for aggressive short-term trading",
        "variables": ["beta", "volatility_20d", "atr_pct", "daily_range", "ret_5d"],
        "weights": [0.25, 0.25, 0.20, 0.15, 0.15],
        "filters": {"beta": (1.2, None), "avg_volume": 500000}
    },
    "mean_reversion": {
        "description": "Stocks that have pulled back and are due for a bounce",
        "variables": ["ret_5d", "ret_10d", "rsi_14", "atr_pct", "volume_spike"],
        "weights": [0.30, 0.20, 0.20, 0.15, 0.15],
        "filters": {"rsi_14": (20, 50), "ret_5d": (-0.10, 0)}
    },
    "institutional_interest": {
        "description": "Stocks with high institutional buying interest",
        "variables": ["volume_spike", "ret_10d", "ret_3m", "avg_volume"],
        "weights": [0.30, 0.25, 0.25, 0.20],
        "filters": {"avg_volume": 1000000, "volume_spike": (1.5, None)}
    }
}


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def build_dataset(universe):
    """The universe already has all the data we need from yfinance"""
    print(f"Dataset size: {len(universe)}")
    return universe


def safe_history(symbol, period="1y"):
    """Stable yfinance fetcher"""
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, auto_adjust=True, actions=False, threads=False)
        if df is None or df.empty:
            return None
        return df
    except Exception:
        return None


# ============================================================================
# SCREEN 1: TECHNICAL FILTERS
# ============================================================================

def screen_1(df, level="strict"):
    """
    Screen 1: SWING TRADING FILTERS
    Focus on liquidity, volatility, and technical setup

    level="strict": the full swing-trading filters
    level="loose":  only basic tradability (price > $1, volume > 100K, market cap > $100M);
                    technical data is still computed but not used to filter
    """
    
    df = df.copy()
    strict = level == "strict"

    print(f"\n🔍 Starting Screen 1 (Swing Trading Filters, {level})")
    print(f"Initial stocks: {len(df)}")

    # Ensure numeric conversion for key columns
    numeric_cols = [
        "market_cap", "price", "beta", "avg_volume",
        "roe", "profit_margin", "revenue_growth",
        "pe_ratio", "price_to_book", "debt_to_equity"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows missing key data
    required_cols = ["market_cap", "price", "avg_volume"] + (["beta"] if strict else [])
    df = df.dropna(subset=[c for c in required_cols if c in df.columns])
    print(f"After basic cleanup: {len(df)}")

    # -------------------------
    # 1. LIQUIDITY FILTERS
    # -------------------------
    
    if strict:
        df = df[df["avg_volume"] > 500_000]
        print(f"After volume filter (>500K): {len(df)}")

        df = df[df["price"] > 3]
        df = df[df["price"] < 300]
        print(f"After price filter ($3-$300): {len(df)}")

        # -------------------------
        # 2. VOLATILITY FILTERS
        # -------------------------

        df = df[df["beta"] > 0.7]
        df = df[df["beta"] < 4.0]
        print(f"After beta filter (0.7-4.0): {len(df)}")

        # -------------------------
        # 3. SIZE FILTERS
        # -------------------------

        df = df[df["market_cap"] > 200_000_000]
        df = df[df["market_cap"] < 50_000_000_000]
        print(f"After market cap filter ($200M-$50B): {len(df)}")
    else:
        df = df[(df["avg_volume"] > 100_000) & (df["price"] > 1) & (df["market_cap"] > 100_000_000)]
        print(f"After loose tradability filters: {len(df)}")

    if len(df) == 0:
        print("⚠️ No stocks passed basic filters!")
        return df

    # -------------------------
    # 4. TECHNICAL FILTERS
    # -------------------------
    
    print(f"\n📊 Fetching technical data for {len(df)} stocks...")
    
    symbols = df["symbol"].tolist()
    
    try:
        price_data = yf.download(
            tickers=" ".join(symbols),
            period="2y",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False
        )
        print("  ✅ Technical data downloaded!")
    except Exception as e:
        print(f"  ⚠️ Technical data download failed: {e}")
        print("  ⚠️ Skipping technical filters...")
        return df

    technical_rows = []
    
    for i, symbol in enumerate(symbols):
        if (i + 1) % 50 == 0:
            print(f"  Processing {i+1}/{len(symbols)}...")
        
        try:
            df_sym = _get_symbol_history(price_data, symbol)
            if df_sym is None:
                technical_rows.append({
                    "rsi_14": 50, "daily_range": 1.5, "volume_spike": 1.0,
                    "atr_pct": 1.5,
                    "volatility_20d": 10, "bollinger_position": 0.5,
                    "volume_trend": 1.0
                })
                continue

            df_sym = df_sym.copy()
            
            if len(df_sym) < 20:
                technical_rows.append({
                    "rsi_14": 50, "daily_range": 1.5, "volume_spike": 1.0,
                    "atr_pct": 1.5,
                    "volatility_20d": 10, "bollinger_position": 0.5,
                    "volume_trend": 1.0
                })
                continue
            
            close = df_sym["Close"]
            volume = df_sym["Volume"]
            high = df_sym["High"]
            low = df_sym["Low"]
            
            # ----- USE YESTERDAY'S DATA -----
            if len(df_sym) >= 2:
                latest_close = close.iloc[-2]
                latest_volume = volume.iloc[-2]
                latest_high = high.iloc[-2]
                latest_low = low.iloc[-2]
            else:
                latest_close = close.iloc[-1]
                latest_volume = volume.iloc[-1]
                latest_high = high.iloc[-1]
                latest_low = low.iloc[-1]
            
            # ----- RSI (14-day) -----
            delta = close.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            latest_rsi = rsi.iloc[-2] if len(rsi) >= 2 and not pd.isna(rsi.iloc[-2]) else 50
            
            # ----- Daily Range % -----
            daily_range = ((latest_high - latest_low) / latest_close) * 100
            daily_range = max(min(daily_range, 50), 0.1)
            
            # ----- Volume Spike -----
            avg_volume_20 = volume.tail(21).head(20).mean()
            
            if pd.isna(avg_volume_20) or avg_volume_20 == 0:
                volume_spike = 1.0
            else:
                volume_spike = latest_volume / avg_volume_20
            
            volume_spike = max(min(volume_spike, 10), 0.1)
            
            if volume_spike == 0 or pd.isna(volume_spike):
                volume_spike = 1.0
            
            # ----- ATR % -----
            atr = (high - low).rolling(window=14).mean()
            latest_atr = atr.iloc[-2] if len(atr) >= 2 and not pd.isna(atr.iloc[-2]) else 0
            atr_pct = (latest_atr / latest_close) * 100
            atr_pct = max(min(atr_pct, 20), 0.1)
            
            # ----- 20-Day Volatility -----
            vol_20d = close.pct_change().rolling(window=20).std().iloc[-2]
            vol_20d = vol_20d * 100 if not pd.isna(vol_20d) else 10
            vol_20d = max(min(vol_20d, 100), 0.1)
            
            # ----- Bollinger Position -----
            sma_20 = close.tail(21).head(20).mean()
            std_20 = close.tail(21).head(20).std()
            if std_20 > 0:
                bollinger_position = (latest_close - (sma_20 - 2 * std_20)) / (4 * std_20)
                bollinger_position = max(min(bollinger_position, 1), 0)
            else:
                bollinger_position = 0.5
            
            # ----- Volume Trend -----
            vol_5d = volume.tail(6).head(5).mean()
            vol_20d_avg = volume.tail(21).head(20).mean()
            if pd.isna(vol_20d_avg) or vol_20d_avg == 0:
                volume_trend = 1.0
            else:
                volume_trend = vol_5d / vol_20d_avg
            volume_trend = max(min(volume_trend, 5), 0.2)
            
            technical_rows.append({
                "rsi_14": latest_rsi,
                "daily_range": daily_range,
                "volume_spike": volume_spike,
                "atr_pct": atr_pct,
                "volatility_20d": vol_20d,
                "bollinger_position": bollinger_position,
                "volume_trend": volume_trend
            })
            
        except Exception as e:
            technical_rows.append({
                "rsi_14": 50, "daily_range": 1.5, "volume_spike": 1.0,
                "atr_pct": 1.5,
                "volatility_20d": 10, "bollinger_position": 0.5,
                "volume_trend": 1.0
            })
    
    tech_df = pd.DataFrame(technical_rows)
    momentum_df = pd.DataFrame(extract_momentum_from_batch(price_data, symbols))
    df = df.drop(columns=[column for column in df.columns if column.startswith("ret_")])
    df = pd.concat(
        [df.reset_index(drop=True), tech_df, momentum_df],
        axis=1,
    )
    
    # Debug: show volume_spike distribution
    print(f"\n📊 Volume Spike Statistics (using yesterday's complete data):")
    print(f"  Min: {df['volume_spike'].min():.2f}")
    print(f"  Max: {df['volume_spike'].max():.2f}")
    print(f"  Mean: {df['volume_spike'].mean():.2f}")
    print(f"  Median: {df['volume_spike'].median():.2f}")
    print(f"  Zero count: {(df['volume_spike'] == 0).sum()}")

    # -------------------------
    # 5. APPLY TECHNICAL FILTERS
    # -------------------------
    
    if not strict:
        print(f"\n✅ Final Screen 1 result (loose, no technical filters): {len(df)} stocks")
        return df

    print(f"\n📊 Applying swing trading filters...")
    
    # RSI: 20-80
    before = len(df)
    df = df[(df["rsi_14"] > 20) & (df["rsi_14"] < 80)]
    print(f"  RSI between 20-80: {len(df)} (removed {before - len(df)})")
    
    # Daily range > 0.8%
    before = len(df)
    df = df[df["daily_range"] > 0.8]
    print(f"  Daily range >0.8%: {len(df)} (removed {before - len(df)})")
    
    # Volume spike > 0.6x
    before = len(df)
    df = df[df["volume_spike"] > 0.6]
    print(f"  Volume spike >0.6x: {len(df)} (removed {before - len(df)})")
    
    # ATR > 0.8%
    before = len(df)
    df = df[df["atr_pct"] > 0.8]
    print(f"  ATR >0.8%: {len(df)} (removed {before - len(df)})")

    print(f"\n✅ Final Screen 1 result: {len(df)} stocks")

    if len(df) > 0:
        print("\n📊 Sample survivors:")
        print(df[[
            "symbol",
            "price",
            "rsi_14",
            "daily_range",
            "volume_spike",
            "atr_pct"
        ]].head(10))
    else:
        print("⚠️ No stocks survived Screen 1 — loosening filters further...")
        df = df[(df["rsi_14"] > 15) & (df["rsi_14"] < 85)]
        df = df[df["daily_range"] > 0.5]
        df = df[df["volume_spike"] > 0.4]
        df = df[df["atr_pct"] > 0.5]
        print(f"  After looser filters: {len(df)} stocks")

    return df


# ============================================================================
# SCREEN 2: MOMENTUM & SCORING
# ============================================================================

def extract_momentum_from_batch(price_data, symbols):
    """Extract 1D, 5D, 10D, 20D, 3M, 6M, 12M returns from batch price data"""
    momentum_rows = []
    
    for i, symbol in enumerate(symbols):
        if (i + 1) % 50 == 0:
            print(f"  Processing {i+1}/{len(symbols)}...")
        
        try:
            df_sym = _get_symbol_history(price_data, symbol)
            if df_sym is None or "Close" not in df_sym:
                momentum_rows.append({
                    "ret_1d": 0, "ret_5d": 0, "ret_10d": 0, "ret_20d": 0,
                    "ret_3m": 0, "ret_6m": 0, "ret_12m": 0
                })
                continue
            
            df_sym = df_sym["Close"].dropna()
            
            if len(df_sym) < 20:
                momentum_rows.append({
                    "ret_1d": 0, "ret_5d": 0, "ret_10d": 0, "ret_20d": 0,
                    "ret_3m": 0, "ret_6m": 0, "ret_12m": 0
                })
                continue
            
            latest = df_sym.iloc[-1]
            
            def safe_return(days):
                if len(df_sym) <= days:
                    return 0
                past_price = df_sym.iloc[-days]
                if past_price == 0:
                    return 0
                return (latest / past_price) - 1
            
            momentum_rows.append({
                "ret_1d": safe_return(1),
                "ret_5d": safe_return(5),
                "ret_10d": safe_return(10),
                "ret_20d": safe_return(20),
                "ret_3m": safe_return(63),
                "ret_6m": safe_return(126),
                "ret_12m": safe_return(252)
            })
            
        except Exception:
            momentum_rows.append({
                "ret_1d": 0, "ret_5d": 0, "ret_10d": 0, "ret_20d": 0,
                "ret_3m": 0, "ret_6m": 0, "ret_12m": 0
            })
    
    return momentum_rows


def _get_symbol_history(price_data, symbol):
    """Return one symbol's OHLCV history from either yfinance column layout."""
    if isinstance(price_data.columns, pd.MultiIndex):
        if symbol not in price_data.columns.get_level_values(0):
            return None
        return price_data[symbol]
    return price_data if "Close" in price_data.columns else None


def screen_2(df, style="swing_trading", custom_weights=None, custom_filters=None, top_n=20):
    """
    Screen 2: AI-Ready Scoring System
    
    Args:
        df: DataFrame from Screen 1
        style: Trading style from TRADING_STYLES
        custom_weights: Dict of {variable: weight} for custom scoring
        custom_filters: Dict of {variable: (min, max)} for custom filters
    """
    
    print(f"\n🔍 Starting Screen 2 (AI-Ready Scoring)")
    print(f"Stocks entering: {len(df)}")
    print(f"Style: {style}")

    if len(df) == 0:
        print("⚠️ No stocks passed Screen 1!")
        return pd.DataFrame()
    
    if df.empty:
        print("⚠️ DataFrame is empty!")
        return pd.DataFrame()

    df = df.copy()
    symbols = df["symbol"].tolist()

    momentum_columns = {
        "ret_1d",
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "ret_3m",
        "ret_6m",
        "ret_12m",
    }
    if momentum_columns.issubset(df.columns):
        print("Reusing momentum data from Screen 1.")
        return apply_ai_scoring(df, symbols, style, custom_weights, custom_filters, top_n)
    
    # -------------------------
    # STEP 1: BATCH DOWNLOAD PRICE DATA (2 YEARS)
    # -------------------------
    
    print(f"\n📈 Downloading 2 years of price data for {len(symbols)} stocks...")
    
    try:
        if len(symbols) > 500:
            print("  ⚠️ Large universe - processing in batches...")
            all_momentum_rows = []
            batch_size = 300
            
            for batch_start in range(0, len(symbols), batch_size):
                batch_symbols = symbols[batch_start:batch_start + batch_size]
                print(f"  Batch {batch_start//batch_size + 1}/{(len(symbols)-1)//batch_size + 1}...")
                
                batch_data = yf.download(
                    tickers=" ".join(batch_symbols),
                    period="2y",
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    threads=True,
                    progress=False
                )
                
                batch_momentum = extract_momentum_from_batch(batch_data, batch_symbols)
                all_momentum_rows.extend(batch_momentum)
            
            mom_df = pd.DataFrame(all_momentum_rows)
            
            # ----- FIX: Drop existing momentum columns before concat -----
            cols_to_drop = [col for col in df.columns if col.startswith('ret_')]
            df = df.drop(columns=cols_to_drop, errors='ignore')
            
            df = pd.concat([df.reset_index(drop=True), mom_df], axis=1)
            
        else:
            price_data = yf.download(
                tickers=" ".join(symbols),
                period="2y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=True
            )
            print("  ✅ Price data downloaded!")
            
            momentum_rows = extract_momentum_from_batch(price_data, symbols)
            mom_df = pd.DataFrame(momentum_rows)
            
            # ----- FIX: Drop existing momentum columns before concat -----
            cols_to_drop = [col for col in df.columns if col.startswith('ret_')]
            df = df.drop(columns=cols_to_drop, errors='ignore')
            
            df = pd.concat([df.reset_index(drop=True), mom_df], axis=1)
        
    except Exception as e:
        print(f"  ❌ Batch download failed: {e}")
        print("  ⚠️ Falling back to individual downloads...")
        
        momentum_rows = []
        for i, symbol in enumerate(symbols):
            print(f"  {i+1}/{len(symbols)} {symbol}")
            mom = compute_momentum_for_symbol(symbol)
            momentum_rows.append(mom)
            time.sleep(0.05)
        
        mom_df = pd.DataFrame(momentum_rows)
        
        # ----- FIX: Drop existing momentum columns before concat -----
        cols_to_drop = [col for col in df.columns if col.startswith('ret_')]
        df = df.drop(columns=cols_to_drop, errors='ignore')
        
        df = pd.concat([df.reset_index(drop=True), mom_df], axis=1)

    # -------------------------
    # STEP 2: APPLY AI SCORING
    # -------------------------
    
    return apply_ai_scoring(df, symbols, style, custom_weights, custom_filters, top_n)


def compute_momentum_for_symbol(symbol):
    """Fallback: Compute momentum for a single symbol"""
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="2y")
        
        if hist.empty or len(hist) < 20:
            return {"ret_1d": 0, "ret_5d": 0, "ret_10d": 0, "ret_20d": 0,
                    "ret_3m": 0, "ret_6m": 0, "ret_12m": 0}
        
        prices = hist["Close"]
        latest = prices.iloc[-1]
        
        def safe_return(days):
            if len(prices) < days:
                return 0
            return (latest / prices.iloc[-days]) - 1
        
        return {
            "ret_1d": safe_return(1),
            "ret_5d": safe_return(5),
            "ret_10d": safe_return(10),
            "ret_20d": safe_return(20),
            "ret_3m": safe_return(63),
            "ret_6m": safe_return(126),
            "ret_12m": safe_return(252)
        }
    except:
        return {"ret_1d": 0, "ret_5d": 0, "ret_10d": 0, "ret_20d": 0,
                "ret_3m": 0, "ret_6m": 0, "ret_12m": 0}


def apply_ai_scoring(df, _symbols, style, custom_weights=None, custom_filters=None, top_n=20):
    """
    Apply AI-powered scoring with variable selection and dynamic weights
    """
    
    print("\n📊 Applying AI Scoring...")
    
    # Get the preset or use custom
    if style in TRADING_STYLES:
        preset = TRADING_STYLES[style]
        variables = list(preset["variables"])
        weights = list(preset["weights"])
    else:
        # Default to swing trading
        preset = TRADING_STYLES["swing_trading"]
        variables = list(preset["variables"])
        weights = list(preset["weights"])
    
    # Override with custom weights if provided
    if custom_weights:
        for var, weight in custom_weights.items():
            if var in variables:
                idx = variables.index(var)
                weights[idx] = weight
            else:
                variables.append(var)
                weights.append(weight)
    
    # Apply custom filters if provided
    if custom_filters:
        for var, (min_val, max_val) in custom_filters.items():
            if var in df.columns:
                if min_val is not None:
                    df = df[df[var] >= min_val]
                if max_val is not None:
                    df = df[df[var] <= max_val]
                print(f"  Applied filter {var}: ({min_val}, {max_val}) -> {len(df)} stocks")
    
    # Ensure all required columns exist
    all_factor_cols = variables + [
        "beta", "roe", "revenue_growth", "earnings_growth",
        "profit_margin", "gross_margin", "pe_ratio", "price_to_book"
    ]
    
    # Check if columns exist before converting
    for col in all_factor_cols:
        if col not in df.columns:
            df[col] = 0
        else:
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
            except:
                df[col] = 0
    
    # Cap extreme values
    for col in df.columns:
        if "ret_" in col:
            df[col] = df[col].clip(-0.5, 0.5)
        elif col == "rsi_14":
            df[col] = df[col].clip(0, 100)
        elif col == "atr_pct":
            df[col] = df[col].clip(0, 20)
        elif col == "volume_spike":
            df[col] = df[col].clip(0, 10)
        elif col == "beta":
            df[col] = df[col].clip(0, 5)
        elif col in ["roe", "profit_margin", "gross_margin"]:
            df[col] = df[col].clip(-1, 1)
        elif col in ["revenue_growth", "earnings_growth"]:
            df[col] = df[col].clip(-1, 2)
    
    # Check if we have any data left
    if len(df) == 0:
        print("⚠️ No stocks left after applying filters!")
        return pd.DataFrame()
    
    # ----- FIX: Remove duplicate columns -----
    df = df.loc[:, ~df.columns.duplicated()]
    
    # Only use variables that actually exist in df
    available_vars = [var for var in variables if var in df.columns]
    
    if len(available_vars) == 0:
        print("⚠️ No available variables for scoring!")
        return df
    
    # Normalize
    scaler = MinMaxScaler()
    
    try:
        scaled = scaler.fit_transform(df[available_vars])
        scaled_df = pd.DataFrame(scaled, columns=available_vars, index=df.index)
    except Exception as e:
        print(f"⚠️ Scaling error: {e}")
        # Use simple normalization instead
        scaled_df = df[available_vars].copy()
        for col in available_vars:
            if scaled_df[col].std() > 0:
                scaled_df[col] = (scaled_df[col] - scaled_df[col].min()) / (scaled_df[col].max() - scaled_df[col].min())
            else:
                scaled_df[col] = 0.5
    
    # Calculate score using available variables
    df["score"] = 0
    total_weight = 0
    
    for var, weight in zip(variables, weights):
        if var in scaled_df.columns:
            if weight < 0:
                # Negative weight = lower values are better (e.g. P/E, beta, oversold RSI)
                df["score"] += -weight * (1 - scaled_df[var])
            else:
                df["score"] += weight * scaled_df[var]
            total_weight += abs(weight)
    
    # Normalize score if weights didn't sum to 1
    if total_weight > 0 and total_weight != 1:
        df["score"] = df["score"] / total_weight
    
    # If style is mean_reversion, we want lower RSI to be better
    if style == "mean_reversion" and "rsi_14" in scaled_df.columns:
        df["score"] = df["score"] + 0.20 * (1 - scaled_df["rsi_14"])
    
    # Rank
    df = df.sort_values("score", ascending=False)
    top20 = df.head(top_n) if top_n else df
    
    print(f"\n🏆 TOP 5 ({style.upper()}):")
    display_cols = ["symbol", "score"]
    for var in available_vars[:4]:
        if var in df.columns:
            display_cols.append(var)
    print(top20[display_cols].head(5))
    
    return top20


def score_and_rank_swing(df, symbols):
    """Legacy: Keep for backward compatibility"""
    return apply_ai_scoring(df, symbols, "swing_trading")