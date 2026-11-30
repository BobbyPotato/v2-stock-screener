"""
AI Screener: Orchestrates the full AI-powered screening pipeline
"""

import pandas as pd
from ai_parser import AIRequestParser, filter_by_theme
from screening import screen_1, screen_2

class AIScreener:
    """
    AI-powered stock screener that understands natural language
    """
    
    def __init__(self, model=None):
        self.parser = AIRequestParser(model=model)
    
    def screen(self, request_text, universe_df, verbose=True):
        """
        Process a natural language request and return matching stocks
        
        Args:
            request_text: Natural language request
            universe_df: DataFrame from get_universe()
            verbose: Print detailed output
        
        Returns:
            DataFrame with top matching stocks
        """
        
        if verbose:
            print(f"\n🎯 Request: {request_text}")
        
        # Step 1: Parse the request (Ollama, falling back to keywords)
        if verbose:
            print("📝 Parsing request...")
        
        params = self.parser.parse(request_text)
        return self.screen_parsed(params, universe_df, verbose=verbose)

    # Each pass relaxes one more constraint; later passes only fill remaining slots
    MATCH_EXACT = "Exact"
    MATCH_RELAXED_TECH = "Relaxed technicals"
    MATCH_RELAXED_FILTERS = "Relaxed filters"
    MATCH_OUTSIDE_SECTOR = "Outside sector"
    SCREEN1_CACHE_SECONDS = 3600

    def screen_parsed(self, params, universe_df, verbose=True):
        """Run screening with parameters that have already been parsed.

        Always tries to return n_stocks rows: if the strict screen finds too few,
        it progressively relaxes technical filters, then request filters, then the
        sector/industry restriction. The "match" column says how each row qualified.
        """
        n_stocks = max(1, int(params.get("n_stocks", 10)))
        if verbose:
            print(f"📊 Variables: {dict(zip(params['variables'], params['weights']))}")
            print(f"🔧 Filters: {params.get('filters')}")
            print(f"📈 Style: {params['style']}")

        # Negative weight = lower value scores higher
        lower = set(params.get("lower_is_better", []))
        custom_weights = {
            var: -weight if var in lower else weight
            for var, weight in zip(params["variables"], params["weights"])
        }
        request_filters = {var: tuple(bounds) for var, bounds in params.get("filters", {}).items()}

        def with_guards(filters):
            # Yahoo reports P/E or P/B of 0 when unavailable (e.g. unprofitable
            # companies); those must not count as "cheapest"
            filters = dict(filters)
            for var in ("pe_ratio", "price_to_book"):
                if var in lower or var in filters:
                    lo, hi = filters.get(var, (None, None))
                    filters[var] = (max(lo or 0, 0.01), hi)
            return filters

        sectors, industries = params.get("sectors"), params.get("industries")
        themed = bool(sectors or industries)
        themed_universe = filter_by_theme(universe_df, sectors, industries) if themed else universe_df
        if themed and verbose:
            print(f"🏷️ Themes {params.get('themes')}: {len(themed_universe)} stocks in universe")

        passes = [(self.MATCH_EXACT, "strict", request_filters, themed_universe),
                  (self.MATCH_RELAXED_TECH, "loose", request_filters, themed_universe)]
        if request_filters:
            passes.append((self.MATCH_RELAXED_FILTERS, "loose", {}, themed_universe))
        if themed:
            passes.append((self.MATCH_OUTSIDE_SECTOR, "loose", {}, universe_df))

        collected = []
        have = set()
        for label, level, filters, universe in passes:
            if len(have) >= n_stocks:
                break
            if universe is None or len(universe) == 0:
                continue
            if verbose:
                print(f"\n🔁 Pass '{label}': need {n_stocks - len(have)} more")
            df1 = self._screen_1_cached(universe, level)
            df1 = df1[~df1["symbol"].isin(have)] if len(df1) else df1
            if len(df1) == 0:
                continue
            ranked = screen_2(
                df1.copy(),
                style=params.get("style", "swing_trading"),
                custom_weights=custom_weights,
                custom_filters=with_guards(filters),
                top_n=None,
            )
            if ranked is None or len(ranked) == 0 or "score" not in ranked.columns:
                continue
            ranked = ranked.head(n_stocks - len(have)).copy()
            ranked["match"] = label
            collected.append(ranked)
            have.update(ranked["symbol"])

        if not collected:
            print("⚠️ No stocks found even after relaxing filters")
            return pd.DataFrame()

        top_stocks = pd.concat(collected, ignore_index=True)
        cols = ["symbol", "match"] + [c for c in top_stocks.columns if c not in ("symbol", "match")]
        top_stocks = top_stocks[cols]

        if verbose:
            print(f"\n✅ Returning {len(top_stocks)} stocks: {top_stocks['match'].value_counts().to_dict()}")
        return top_stocks

    def _screen_1_cached(self, universe, level):
        """screen_1 downloads price history, so reuse results for an hour."""
        import time
        cache = self.__dict__.setdefault("_screen1_cache", {})
        key = (level, tuple(sorted(universe["symbol"].astype(str))))
        hit = cache.get(key)
        if hit and time.time() - hit[0] < self.SCREEN1_CACHE_SECONDS:
            return hit[1].copy()
        result = screen_1(universe, level=level)
        cache[key] = (time.time(), result)
        return result.copy()

    def screen_with_explanation(self, request_text, universe_df):
        """
        Same as screen() but returns explanation along with results
        """
        params = self.parser.parse(request_text)
        results = self.screen_parsed(params, universe_df, verbose=False)
        
        explanation = {
            "request": request_text,
            "variables": params["variables"],
            "weights": params["weights"],
            "filters": params["filters"],
            "lower_is_better": params.get("lower_is_better", []),
            "themes": params.get("themes", []),
            "source": params.get("source"),
            "style": params["style"],
            "n_stocks": params["n_stocks"],
            "results": results
        }
        
        return explanation

# Test function
if __name__ == "__main__":
    from universe import get_universe
    import time
    
    print("🚀 Testing AI Screener...")
    print("\n📡 Fetching universe...")
    universe = get_universe()
    
    screener = AIScreener()
    
    test_request = "Find me 10 travel stocks with strong momentum"
    
    start_time = time.time()
    results = screener.screen(test_request, universe)
    elapsed = time.time() - start_time
    
    print(f"\n⏱️ Completed in {elapsed:.2f} seconds")
    print(f"\n📊 Top Results:")
    print(results[["symbol", "score", "ret_5d", "ret_10d"]].head())