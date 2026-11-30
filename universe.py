import yfinance as yf
import pandas as pd
import time
import requests
from io import StringIO
import numpy as np

def get_universe():
    print("Fetching S&P 500, NASDAQ-100, and Russell 2000 stocks...")
    
    # Get all three indexes
    sp500_symbols = get_sp500()
    nasdaq_symbols = get_nasdaq100()
    russell_symbols = get_russell2000()
    
    # Combine and remove duplicates
    all_symbols = list(set(sp500_symbols + nasdaq_symbols + russell_symbols))
    
    print(f"\n📊 Universe Summary:")
    print(f"  S&P 500: {len(sp500_symbols)} stocks")
    print(f"  NASDAQ-100: {len(nasdaq_symbols)} stocks")
    print(f"  Russell 2000: {len(russell_symbols)} stocks")
    print(f"  Combined (after removing duplicates): {len(all_symbols)} stocks")
    
    # -------------------------
    # BATCH DOWNLOAD - FAST!
    # -------------------------
    print(f"\n📈 Downloading data for {len(all_symbols)} stocks in batch...")
    print("  (This may take 60-120 seconds)")
    
    try:
        tickers = yf.Tickers(" ".join(all_symbols))
        print("  ✅ Data downloaded successfully!")
    except Exception as e:
        print(f"  ❌ Batch download failed: {e}")
        print("  ⚠️ Falling back to individual downloads...")
        return get_universe_individual(all_symbols)
    
    # -------------------------
    # EXTRACT ALL DATA FROM BATCH
    # -------------------------
    rows = []
    failed = 0
    missing_data = 0
    
    for i, symbol in enumerate(all_symbols):
        if (i + 1) % 50 == 0:
            print(f"  Processing {i+1}/{len(all_symbols)}...")
        
        try:
            info = tickers.tickers[symbol].info
            
            # ----- PRICE DATA -----
            price = info.get("currentPrice", info.get("regularMarketPrice", 0))
            previous_close = info.get("previousClose", price)
            day_high = info.get("dayHigh", 0)
            day_low = info.get("dayLow", 0)
            open_price = info.get("open", 0)
            
            # ----- VOLUME DATA -----
            avg_volume = info.get("averageVolume", 0)
            avg_volume_10d = info.get("averageVolume10days", avg_volume)
            volume = info.get("volume", 0)
            
            # ----- MOMENTUM & RETURNS -----
            # These will be calculated later with historical data
            # For now, we store what we can from info
            beta = info.get("beta", 0)
            
            # ----- VALUATION -----
            market_cap = info.get("marketCap", 0)
            pe_ratio = info.get("trailingPE", None)
            forward_pe = info.get("forwardPE", None)
            peg_ratio = info.get("pegRatio", None)
            price_to_book = info.get("priceToBook", None)
            price_to_sales = info.get("priceToSalesTrailing12Months", None)
            price_to_fcf = info.get("priceToFreeCashFlow", None)
            dividend_yield = info.get("dividendYield", 0)
            
            # ----- GROWTH -----
            revenue_growth = info.get("revenueGrowth", None)
            earnings_growth = info.get("earningsGrowth", None)
            quarterly_revenue_growth = info.get("revenueQuarterlyGrowth", None)
            quarterly_earnings_growth = info.get("earningsQuarterlyGrowth", None)
            
            # ----- PROFITABILITY -----
            roe = info.get("returnOnEquity", None)
            roa = info.get("returnOnAssets", None)
            roic = info.get("returnOnInvestedCapital", None)
            profit_margin = info.get("profitMargins", None)
            gross_margin = info.get("grossMargins", None)
            operating_margin = info.get("operatingMargins", None)
            
            # ----- FINANCIAL HEALTH -----
            debt_to_equity = info.get("debtToEquity", None)
            current_ratio = info.get("currentRatio", None)
            quick_ratio = info.get("quickRatio", None)
            free_cash_flow = info.get("freeCashflow", 0)
            operating_cash_flow = info.get("operatingCashflow", 0)
            
            # ----- SENTIMENT & OTHER -----
            short_interest = info.get("shortPercentOfFloat", None)
            short_ratio = info.get("shortRatio", None)
            analyst_rating = info.get("recommendationKey", None)  # buy, hold, sell
            target_price = info.get("targetMeanPrice", None)
            sector = info.get("sector", "Unknown")
            industry = info.get("industry", "Unknown")
            
            # ----- VOLATILITY -----
            # Will be calculated from historical data
            
            # Check if we got valid data
            if market_cap == 0 or price == 0:
                missing_data += 1
                continue
            
            rows.append({
                # ----- IDENTIFIERS -----
                "symbol": symbol,
                "sector": sector,
                "industry": industry,
                
                # ----- PRICE DATA -----
                "price": price,
                "previous_close": previous_close,
                "day_high": day_high,
                "day_low": day_low,
                "open_price": open_price,
                
                # ----- VOLUME DATA -----
                "avg_volume": avg_volume,
                "avg_volume_10d": avg_volume_10d,
                "volume": volume,
                
                # ----- VALUATION -----
                "market_cap": market_cap,
                "pe_ratio": pe_ratio,
                "forward_pe": forward_pe,
                "peg_ratio": peg_ratio,
                "price_to_book": price_to_book,
                "price_to_sales": price_to_sales,
                "price_to_fcf": price_to_fcf,
                "dividend_yield": dividend_yield,
                
                # ----- GROWTH -----
                "revenue_growth": revenue_growth,
                "earnings_growth": earnings_growth,
                "quarterly_revenue_growth": quarterly_revenue_growth,
                "quarterly_earnings_growth": quarterly_earnings_growth,
                
                # ----- PROFITABILITY -----
                "roe": roe,
                "roa": roa,
                "roic": roic,
                "profit_margin": profit_margin,
                "gross_margin": gross_margin,
                "operating_margin": operating_margin,
                
                # ----- FINANCIAL HEALTH -----
                "debt_to_equity": debt_to_equity,
                "current_ratio": current_ratio,
                "quick_ratio": quick_ratio,
                "free_cash_flow": free_cash_flow,
                "operating_cash_flow": operating_cash_flow,
                
                # ----- SENTIMENT -----
                "short_interest": short_interest,
                "short_ratio": short_ratio,
                "analyst_rating": analyst_rating,
                "target_price": target_price,
                
                # ----- VOLATILITY -----
                "beta": beta,
            })
                
        except Exception as e:
            failed += 1
            continue
    
    df = pd.DataFrame(rows)
    
    print(f"\n📊 Data Quality Report:")
    print(f"  ✅ Successful: {len(df)} stocks")
    print(f"  ❌ Failed: {failed}")
    print(f"  ⚠️ Missing data: {missing_data}")
    
    # Show sample of data
    if not df.empty:
        print(f"\n📋 Sample Data (first 5 rows):")
        print(df[[
            "symbol",
            "price",
            "market_cap",
            "avg_volume",
            "beta",
            "pe_ratio"
        ]].head())
        
        print(f"\n📊 Summary Statistics:")
        print(df[[
            "price",
            "market_cap",
            "avg_volume",
            "beta"
        ]].describe())
    
    return df


def get_universe_individual(all_symbols):
    """
    Fallback: Fetch data individually if batch fails
    """
    print("\n📈 Fetching data individually (slower)...")
    
    rows = []
    failed = 0
    missing_data = 0
    
    for i, symbol in enumerate(all_symbols):
        if (i + 1) % 50 == 0:
            print(f"  Processing {i+1}/{len(all_symbols)}...")
        
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            # ----- PRICE DATA -----
            price = info.get("currentPrice", info.get("regularMarketPrice", 0))
            previous_close = info.get("previousClose", price)
            day_high = info.get("dayHigh", 0)
            day_low = info.get("dayLow", 0)
            open_price = info.get("open", 0)
            
            # ----- VOLUME DATA -----
            avg_volume = info.get("averageVolume", 0)
            avg_volume_10d = info.get("averageVolume10days", avg_volume)
            volume = info.get("volume", 0)
            
            # ----- VALUATION -----
            market_cap = info.get("marketCap", 0)
            pe_ratio = info.get("trailingPE", None)
            forward_pe = info.get("forwardPE", None)
            peg_ratio = info.get("pegRatio", None)
            price_to_book = info.get("priceToBook", None)
            price_to_sales = info.get("priceToSalesTrailing12Months", None)
            price_to_fcf = info.get("priceToFreeCashFlow", None)
            dividend_yield = info.get("dividendYield", 0)
            
            # ----- GROWTH -----
            revenue_growth = info.get("revenueGrowth", None)
            earnings_growth = info.get("earningsGrowth", None)
            quarterly_revenue_growth = info.get("revenueQuarterlyGrowth", None)
            quarterly_earnings_growth = info.get("earningsQuarterlyGrowth", None)
            
            # ----- PROFITABILITY -----
            roe = info.get("returnOnEquity", None)
            roa = info.get("returnOnAssets", None)
            roic = info.get("returnOnInvestedCapital", None)
            profit_margin = info.get("profitMargins", None)
            gross_margin = info.get("grossMargins", None)
            operating_margin = info.get("operatingMargins", None)
            
            # ----- FINANCIAL HEALTH -----
            debt_to_equity = info.get("debtToEquity", None)
            current_ratio = info.get("currentRatio", None)
            quick_ratio = info.get("quickRatio", None)
            free_cash_flow = info.get("freeCashflow", 0)
            operating_cash_flow = info.get("operatingCashflow", 0)
            
            # ----- SENTIMENT -----
            short_interest = info.get("shortPercentOfFloat", None)
            short_ratio = info.get("shortRatio", None)
            analyst_rating = info.get("recommendationKey", None)
            target_price = info.get("targetMeanPrice", None)
            sector = info.get("sector", "Unknown")
            industry = info.get("industry", "Unknown")
            
            # ----- VOLATILITY -----
            beta = info.get("beta", 0)

            if market_cap == 0 or price == 0:
                missing_data += 1
                continue
            
            rows.append({
                # ----- IDENTIFIERS -----
                "symbol": symbol,
                "sector": sector,
                "industry": industry,
                
                # ----- PRICE DATA -----
                "price": price,
                "previous_close": previous_close,
                "day_high": day_high,
                "day_low": day_low,
                "open_price": open_price,
                
                # ----- VOLUME DATA -----
                "avg_volume": avg_volume,
                "avg_volume_10d": avg_volume_10d,
                "volume": volume,
                
                # ----- VALUATION -----
                "market_cap": market_cap,
                "pe_ratio": pe_ratio,
                "forward_pe": forward_pe,
                "peg_ratio": peg_ratio,
                "price_to_book": price_to_book,
                "price_to_sales": price_to_sales,
                "price_to_fcf": price_to_fcf,
                "dividend_yield": dividend_yield,
                
                # ----- GROWTH -----
                "revenue_growth": revenue_growth,
                "earnings_growth": earnings_growth,
                "quarterly_revenue_growth": quarterly_revenue_growth,
                "quarterly_earnings_growth": quarterly_earnings_growth,
                
                # ----- PROFITABILITY -----
                "roe": roe,
                "roa": roa,
                "roic": roic,
                "profit_margin": profit_margin,
                "gross_margin": gross_margin,
                "operating_margin": operating_margin,
                
                # ----- FINANCIAL HEALTH -----
                "debt_to_equity": debt_to_equity,
                "current_ratio": current_ratio,
                "quick_ratio": quick_ratio,
                "free_cash_flow": free_cash_flow,
                "operating_cash_flow": operating_cash_flow,
                
                # ----- SENTIMENT -----
                "short_interest": short_interest,
                "short_ratio": short_ratio,
                "analyst_rating": analyst_rating,
                "target_price": target_price,
                
                # ----- VOLATILITY -----
                "beta": beta,
            })
                
        except Exception as e:
            failed += 1
            continue
        
        time.sleep(0.05)
    
    df = pd.DataFrame(rows)
    
    print(f"\n📊 Data Quality Report:")
    print(f"  ✅ Successful: {len(df)} stocks")
    print(f"  ❌ Failed: {failed}")
    print(f"  ⚠️ Missing data: {missing_data}")
    
    return df


def get_sp500():
    """Fetch S&P 500 stocks from Wikipedia"""
    print("  Fetching S&P 500...")
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
    }
    
    url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        sp500 = pd.read_html(StringIO(response.text))[0]
        symbols = sp500['Symbol'].tolist()
        print(f"  ✅ Got {len(symbols)} S&P 500 stocks")
        return symbols
    except Exception as e:
        print(f"  ⚠️ Error fetching S&P 500: {e}")
        return ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM", "V", "PG"]


def get_nasdaq100():
    """Fetch NASDAQ-100 stocks from Wikipedia"""
    print("  Fetching NASDAQ-100...")
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
    }
    
    url = 'https://en.wikipedia.org/wiki/Nasdaq-100'
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        tables = pd.read_html(StringIO(response.text))
        
        for table in tables:
            if 'Ticker' in table.columns or 'Symbol' in table.columns:
                col = 'Ticker' if 'Ticker' in table.columns else 'Symbol'
                symbols = table[col].tolist()
                symbols = [s for s in symbols if not s.startswith('^')]
                print(f"  ✅ Got {len(symbols)} NASDAQ-100 stocks")
                return symbols
        
        print("  ⚠️ Could not find NASDAQ-100 table, using fallback list")
        return get_nasdaq100_fallback()
        
    except Exception as e:
        print(f"  ⚠️ Error fetching NASDAQ-100: {e}")
        return get_nasdaq100_fallback()


def get_nasdaq100_fallback():
    """Fallback list of major NASDAQ-100 stocks"""
    return [
        "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "NFLX", 
        "ADBE", "PEP", "COST", "AVGO", "TXN", "QCOM", "AMD", "INTU", 
        "AMAT", "LRCX", "KLAC", "MCHP", "SWKS", "GILD", "VRTX", "REGN",
        "ISRG", "BKNG", "CMCSA", "CSCO", "INTC", "SBUX", "TMUS", "MDLZ",
        "FISV", "SNPS", "CDNS", "ADI", "MU", "ASML", "TEAM", "PANW",
        "CRWD", "ZS", "OKTA", "DDOG", "MDB", "ROKU", "ZM", "DOCU"
    ]


def get_russell2000():
    """
    Fetch Russell 2000 stocks from a reliable source
    """
    print("  Fetching Russell 2000...")
    
    urls = [
        "https://raw.githubusercontent.com/ShuaiWen/russell2000/main/russell_2000.csv",
        "https://raw.githubusercontent.com/datasets/russell-2000/main/data/russell-2000.csv",
        "https://raw.githubusercontent.com/jbencina/russell-2000/master/russell_2000.csv"
    ]
    
    for url in urls:
        try:
            print(f"    Trying: {url.split('/')[-2]}...")
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                import io
                df = pd.read_csv(io.StringIO(response.text))
                
                symbol_col = None
                for col in ['Symbol', 'Ticker', 'symbol', 'ticker', 'Ticker Symbol']:
                    if col in df.columns:
                        symbol_col = col
                        break
                
                if symbol_col:
                    symbols = df[symbol_col].tolist()
                    symbols = [str(s).strip().replace('"', '') for s in symbols]
                    symbols = [s for s in symbols if isinstance(s, str) and s and not s.startswith('^')]
                    print(f"  ✅ Got {len(symbols)} Russell 2000 stocks from CSV")
                    return symbols
                    
        except Exception as e:
            print(f"    ⚠️ Error: {str(e)[:50]}")
            continue
    
    print("  ⚠️ Using fallback list of small-cap stocks (~200 stocks)")
    return get_russell2000_fallback()


def get_russell2000_fallback():
    """Curated list of actively traded small-cap stocks"""
    return [
        # High-growth small caps
        "GME", "AMC", "MSTR", "RIOT", "MARA", "CLOV", "SNDL", "TLRY",
        "NIO", "XPEV", "LI", "FSR", "RIDE", "WKHS", "NKLA", "QS",
        "PLTR", "SOFI", "HOOD", "COIN", "RBLX", "SNAP", "PINS",
        
        # Tech small caps
        "APPS", "AI", "AMBA", "AMD", "AVGO", "CRUS", "CREE", "CY",
        "DIOD", "ENTG", "FORM", "IPGP", "LRCX", "MCHP", "MPWR", "MU",
        "NXPI", "ON", "POWI", "QLYS", "RMBS", "SLAB", "TER", "TXN",
        
        # Biotech small caps
        "ACAD", "ALNY", "AMRN", "AMGN", "BIIB", "BLUE", "CPRX", "CRSP",
        "EDIT", "EXAS", "GILD", "ILMN", "INCY", "IONS", "MRNA", "NBIX",
        "NKTR", "REGN", "SRPT", "UTHR", "VRTX", "ZGNX",
        
        # Consumer small caps
        "AAN", "ACCO", "ARKO", "BGFV", "BIG", "CABO", "CHGG", "CLEAN",
        "CNK", "COTY", "CWH", "DKS", "EYE", "GES", "GME", "GPS", "HBI",
        "JWN", "KSS", "M", "MGM", "PENN", "PLCE", "RL", "ROST", "SKS",
        "SQ", "TGTX", "TJX", "TLRY", "TOMS", "TPR", "URBN",
        
        # Energy small caps
        "APA", "CHK", "CLR", "COP", "CRK", "CXO", "DVN", "EOG", "FANG",
        "MRO", "OXY", "PBF", "PSX", "VLO", "WLL", "XOM",
        
        # Financial small caps
        "BAC", "CFG", "COF", "FITB", "HBAN", "JPM", "KEY", "MTB", "PNC",
        "RF", "SCHW", "STT", "TFC", "USB", "WFC"
    ]