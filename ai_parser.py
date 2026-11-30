"""
AI Parser: converts a natural-language request into screening parameters.

Order of attempts:
  1. A local LLM served by Ollama (free, offline, no API key)
  2. A rule-based keyword parser (always available)

Both produce the same dict:
  {
    "variables": [...], "weights": [...],   # weights sum to 1
    "lower_is_better": [...],              # variables where a LOW value scores higher
    "filters": {var: (min, max)},          # hard numeric filters
    "themes": [...], "sectors": [...], "industries": [...],
    "n_stocks": int, "style": str,
    "source": "ollama" | "keywords",
  }
"""

import json
import os
import re

import requests
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "60"))

DEFAULT_N_STOCKS = 10
MAX_N_STOCKS = 50
MAX_VARIABLES = 6


# ============================================================================
# VOCABULARY
# ============================================================================

# Scoring variables the screener actually computes
VARIABLES = {
    "ret_1d": "1-day return",
    "ret_5d": "5-day return (short-term momentum)",
    "ret_10d": "10-day return (short-term momentum)",
    "ret_20d": "20-day / 1-month return",
    "ret_3m": "3-month return (medium-term momentum)",
    "ret_6m": "6-month return",
    "ret_12m": "12-month return (long-term momentum)",
    "rsi_14": "14-day RSI (low = oversold, high = overbought)",
    "atr_pct": "Average True Range as % of price (volatility)",
    "daily_range": "Daily high-low range %",
    "bollinger_position": "Position within Bollinger Bands (0 = lower band, 1 = upper)",
    "volatility_20d": "20-day volatility",
    "beta": "Beta vs. the market",
    "volume_spike": "Today's volume vs. average (unusual volume)",
    "volume_trend": "5-day vs. 20-day volume trend",
    "roe": "Return on equity",
    "roa": "Return on assets",
    "profit_margin": "Profit margin",
    "gross_margin": "Gross margin",
    "revenue_growth": "Revenue growth",
    "earnings_growth": "Earnings growth",
    "pe_ratio": "P/E ratio (valuation; lower = cheaper)",
    "price_to_book": "Price-to-book ratio (valuation; lower = cheaper)",
    "short_interest": "Short interest as % of float",
}

STYLES = {
    "swing_trading": "General swing trading setups",
    "short_term_momentum": "Strong recent momentum",
    "growth_breakout": "Growth companies breaking out",
    "value_swing": "Cheap/undervalued stocks",
    "volatility_play": "High volatility, big moves",
    "mean_reversion": "Pullbacks / oversold bounces",
    "institutional_interest": "Unusual volume / accumulation",
}

# Sector & industry themes, using Yahoo Finance's sector/industry names.
# Industry patterns match as case-insensitive substrings.
THEMES = {
    "travel": {
        "keywords": ["travel", "tourism", "vacation", "leisure", "hospitality", "cruise", "cruises",
                     "hotel", "hotels", "lodging", "resort", "resorts"],
        "industries": ["Travel Services", "Airlines", "Lodging", "Resorts & Casinos",
                       "REIT - Hotel & Motel", "Leisure"],
    },
    "airlines": {"keywords": ["airline", "airlines", "air travel", "aviation"], "industries": ["Airlines"]},
    "technology": {"keywords": ["tech", "technology"], "sectors": ["Technology"]},
    "semiconductors": {
        "keywords": ["semiconductor", "semiconductors", "chip", "chips", "chipmaker", "chipmakers"],
        "industries": ["Semiconductor"],
    },
    "software": {"keywords": ["software", "saas", "cloud"], "industries": ["Software"]},
    "artificial_intelligence": {
        "keywords": ["ai", "artificial intelligence", "machine learning"],
        "industries": ["Semiconductor", "Software - Infrastructure", "Software - Application",
                       "Information Technology Services", "Computer Hardware"],
    },
    "energy": {"keywords": ["energy", "oil", "gas", "petroleum", "drilling"], "sectors": ["Energy"]},
    "clean_energy": {
        "keywords": ["clean energy", "renewable", "renewables", "solar", "green energy", "wind"],
        "industries": ["Solar", "Utilities - Renewable"],
    },
    "healthcare": {"keywords": ["healthcare", "health care", "health", "medical"], "sectors": ["Healthcare"]},
    "biotech": {
        "keywords": ["biotech", "biotechnology", "pharma", "pharmaceutical", "pharmaceuticals", "drug", "drugs"],
        "industries": ["Biotechnology", "Drug Manufacturers"],
    },
    "banks": {"keywords": ["bank", "banks", "banking"], "industries": ["Banks"]},
    "financials": {"keywords": ["financial", "financials", "finance"], "sectors": ["Financial Services"]},
    "insurance": {"keywords": ["insurance", "insurer", "insurers"], "industries": ["Insurance"]},
    "real_estate": {"keywords": ["real estate", "reit", "reits", "property"], "sectors": ["Real Estate"]},
    "retail": {"keywords": ["retail", "retailer", "retailers", "shopping", "e-commerce", "ecommerce"],
               "industries": ["Retail"]},
    "restaurants": {"keywords": ["restaurant", "restaurants", "fast food", "dining"], "industries": ["Restaurants"]},
    "consumer": {"keywords": ["consumer"], "sectors": ["Consumer Cyclical", "Consumer Defensive"]},
    "automotive": {"keywords": ["auto", "autos", "automotive", "car", "cars", "ev", "evs", "electric vehicle",
                                "electric vehicles"],
                   "industries": ["Auto Manufacturers", "Auto Parts", "Auto & Truck Dealerships"]},
    "industrials": {"keywords": ["industrial", "industrials", "manufacturing"], "sectors": ["Industrials"]},
    "defense": {"keywords": ["defense", "defence", "aerospace", "military"], "industries": ["Aerospace & Defense"]},
    "utilities": {"keywords": ["utility", "utilities"], "sectors": ["Utilities"]},
    "materials": {"keywords": ["materials", "chemicals", "chemical"], "sectors": ["Basic Materials"]},
    "mining": {"keywords": ["mining", "miners", "gold", "silver", "copper", "metals"],
               "industries": ["Gold", "Silver", "Copper", "Mining", "Steel", "Aluminum"]},
    "communication": {"keywords": ["media", "telecom", "telecommunications", "communication", "communications"],
                      "sectors": ["Communication Services"]},
    "gaming": {"keywords": ["video game", "video games", "gaming", "esports"],
               "industries": ["Electronic Gaming & Multimedia"]},
    "casinos": {"keywords": ["casino", "casinos", "gambling", "betting"], "industries": ["Resorts & Casinos", "Gambling"]},
    "entertainment": {"keywords": ["entertainment", "streaming", "movies"], "industries": ["Entertainment"]},
    "homebuilders": {"keywords": ["homebuilder", "homebuilders", "housing", "construction"],
                     "industries": ["Residential Construction", "Building Products", "Engineering & Construction"]},
    "transportation": {"keywords": ["shipping", "transport", "transportation", "logistics", "trucking", "railroad",
                                    "railroads", "freight"],
                       "industries": ["Marine Shipping", "Trucking", "Railroads", "Integrated Freight & Logistics"]},
    "cybersecurity": {"keywords": ["cybersecurity", "cyber security", "security software"],
                      "industries": ["Software - Infrastructure"]},
}

# Investing concepts for the keyword parser. Each one contributes weighted
# variables; lower_is_better marks variables where small values are good.
CONCEPTS = {
    "momentum": {
        "keywords": ["momentum", "trending", "uptrend", "strength", "strong", "rallying", "rally", "winners",
                     "leaders", "hot", "running", "outperforming", "relative strength", "moving up", "going up"],
        "variables": {"ret_5d": 0.30, "ret_10d": 0.30, "ret_3m": 0.40},
        "style": "short_term_momentum",
    },
    "breakout": {
        "keywords": ["breakout", "breakouts", "breaking out", "new highs", "52 week high", "all time high"],
        "variables": {"ret_20d": 0.30, "ret_3m": 0.30, "bollinger_position": 0.20, "volume_spike": 0.20},
        "style": "growth_breakout",
    },
    "growth": {
        "keywords": ["growth", "growing", "fast growing", "high growth", "revenue growth", "earnings growth",
                     "expanding", "growers"],
        "variables": {"revenue_growth": 0.40, "earnings_growth": 0.35, "ret_3m": 0.25},
        "style": "growth_breakout",
    },
    "value": {
        "keywords": ["value", "undervalued", "cheap", "bargain", "bargains", "discount", "discounted",
                     "low pe", "low p/e", "low valuation", "inexpensive", "underpriced"],
        "variables": {"pe_ratio": 0.35, "price_to_book": 0.35, "profit_margin": 0.30},
        "lower_is_better": ["pe_ratio", "price_to_book"],
        "filters": {"pe_ratio": (0, 30)},
        "style": "value_swing",
    },
    "quality": {
        "keywords": ["quality", "profitable", "profitability", "high roe", "strong fundamentals",
                     "good fundamentals", "solid fundamentals", "fundamentals", "high margin", "high margins",
                     "margins", "moat", "efficient"],
        "variables": {"roe": 0.40, "profit_margin": 0.30, "gross_margin": 0.30},
        "style": "growth_breakout",
    },
    "low_volatility": {
        "keywords": ["low volatility", "low vol", "stable", "steady", "safe", "safer", "defensive",
                     "conservative", "low risk", "low beta", "less volatile", "not volatile"],
        "variables": {"beta": 0.40, "volatility_20d": 0.35, "atr_pct": 0.25},
        "lower_is_better": ["beta", "volatility_20d", "atr_pct"],
        "style": "swing_trading",
    },
    "volatility": {
        "keywords": ["volatile", "volatility", "high volatility", "day trading", "day trade", "daytrading",
                     "big moves", "big movers", "movers", "wild", "aggressive", "risky", "high risk",
                     "high beta", "explosive"],
        "variables": {"beta": 0.25, "volatility_20d": 0.25, "atr_pct": 0.30, "daily_range": 0.20},
        "style": "volatility_play",
    },
    "mean_reversion": {
        "keywords": ["pullback", "pullbacks", "pulled back", "pulling back", "dip", "dips", "buy the dip",
                     "bounce", "rebound", "oversold", "beaten down", "beat up", "sold off", "selloff",
                     "reversal", "mean reversion", "losers", "down bad", "fallen"],
        "variables": {"ret_5d": 0.35, "rsi_14": 0.35, "volume_spike": 0.30},
        "lower_is_better": ["ret_5d", "rsi_14"],
        "style": "mean_reversion",
    },
    "overbought": {
        "keywords": ["overbought", "overextended", "extended", "stretched"],
        "variables": {"rsi_14": 0.50, "bollinger_position": 0.30, "ret_10d": 0.20},
        "style": "short_term_momentum",
    },
    "volume": {
        "keywords": ["volume spike", "volume spikes", "unusual volume", "heavy volume", "high volume",
                     "volume surge", "volume", "institutional", "institutions", "accumulation", "smart money",
                     "big money", "liquid", "liquidity"],
        "variables": {"volume_spike": 0.45, "volume_trend": 0.30, "ret_10d": 0.25},
        "style": "institutional_interest",
    },
    "short_squeeze": {
        "keywords": ["short squeeze", "squeeze", "heavily shorted", "high short interest", "short interest",
                     "shorted"],
        "variables": {"short_interest": 0.45, "volume_spike": 0.30, "ret_5d": 0.25},
        "style": "volatility_play",
    },
    "swing": {
        "keywords": ["swing", "swing trade", "swing trading", "swings", "setup", "setups", "entry"],
        "variables": {"ret_5d": 0.25, "ret_10d": 0.20, "rsi_14": 0.20, "atr_pct": 0.20, "volume_spike": 0.15},
        "style": "swing_trading",
    },
}

# Time-frame words that swap the generic momentum returns for a specific one
TIMEFRAMES = [
    (r"\b(today|daily|1 day|one day)\b", "ret_1d"),
    (r"\b(this week|past week|last week|1 week|one week|weekly|5 day|five day)\b", "ret_5d"),
    (r"\b(two weeks|2 weeks|10 day|ten day)\b", "ret_10d"),
    (r"\b(this month|past month|last month|1 month|one month|monthly|20 day|30 day)\b", "ret_20d"),
    (r"\b(3 months?|three months?|quarter|quarterly|90 day)\b", "ret_3m"),
    (r"\b(6 months?|six months?|half year)\b", "ret_6m"),
    (r"\b(this year|past year|last year|12 months?|twelve months|1 year|one year|annual|ytd|long term)\b",
     "ret_12m"),
]

# Explicit numeric conditions, e.g. "RSI below 30", "P/E under 15", "ROE above 20%"
FILTER_ALIASES = [
    (r"rsi(?: ?14)?", "rsi_14", False),
    (r"p ?/ ?e(?: ratio)?|pe(?: ratio)?|price to earnings", "pe_ratio", False),
    (r"p ?/ ?b(?: ratio)?|pb(?: ratio)?|price to book", "price_to_book", False),
    (r"beta", "beta", False),
    (r"roe|return on equity", "roe", True),
    (r"roa|return on assets", "roa", True),
    (r"gross margins?", "gross_margin", True),
    (r"profit margins?|net margins?|margins?", "profit_margin", True),
    (r"revenue growth|sales growth", "revenue_growth", True),
    (r"earnings growth|eps growth", "earnings_growth", True),
    (r"short interest", "short_interest", True),
    (r"price", "price", False),
]
BELOW = r"(?:below|under|less than|lower than|at most|max(?:imum)?|<=?|beneath)"
ABOVE = r"(?:above|over|more than|greater than|higher than|at least|min(?:imum)?|>=?|exceeding)"
BETWEEN = r"(?:between|from)"

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "twenty five": 25,
    "thirty": 30, "forty": 40, "fifty": 50, "a dozen": 12, "dozen": 12, "a few": 5, "a couple": 3,
    "a couple of": 3, "a handful": 5, "a handful of": 5,
}
STOCK_NOUNS = r"(?:stocks?|names|picks|companies|tickers|equities|ideas|plays|shares)"


def _phrase_regex(phrase):
    """Whole-word, case-insensitive match that tolerates hyphens and repeated spaces."""
    parts = [re.escape(p) for p in re.split(r"[\s\-]+", phrase.strip())]
    return re.compile(r"(?<![a-z0-9])" + r"[\s\-]+".join(parts) + r"(?![a-z0-9])", re.IGNORECASE)


_CONCEPT_PATTERNS = sorted(
    ((len(kw), name, _phrase_regex(kw)) for name, c in CONCEPTS.items() for kw in c["keywords"]),
    key=lambda item: -item[0],  # longest phrases first so "low volatility" beats "volatility"
)
_THEME_PATTERNS = sorted(
    ((len(kw), name, _phrase_regex(kw)) for name, t in THEMES.items() for kw in t["keywords"]),
    key=lambda item: -item[0],
)
_NEGATION = re.compile(r"\b(?:no|not|non|without|avoid|avoiding|exclude|excluding|except|less)\s+(?:\w+\s+)?$",
                       re.IGNORECASE)


# ============================================================================
# PARSER
# ============================================================================

class AIRequestParser:
    def __init__(self, model=None, host=None, use_llm=True):
        self.model_name = model or OLLAMA_MODEL
        self.host = (host or OLLAMA_HOST).rstrip("/")
        self.use_llm = use_llm
        self.last_error = None
        if use_llm:
            status = "ready" if self.llm_available() else "not reachable (keyword parser will be used)"
            print(f"🧠 Ollama model {self.model_name} at {self.host}: {status}")

    # ------------------------------------------------------------------ public
    def parse(self, request_text):
        print(f"\n🔍 Parsing: {request_text}")
        keyword_result = self.keyword_parse(request_text)

        if self.use_llm:
            llm_result = self._ollama_parse(request_text)
            if llm_result:
                merged = self._merge(llm_result, keyword_result)
                print(f"✅ Ollama parsed: {dict(zip(merged['variables'], merged['weights']))}")
                return merged

        print(f"🔧 Keyword parser: {dict(zip(keyword_result['variables'], keyword_result['weights']))}")
        return keyword_result

    def llm_available(self):
        """True if the Ollama server is running and has the configured model."""
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=2)
            resp.raise_for_status()
            names = {m.get("name", "") for m in resp.json().get("models", [])}
            wanted = self.model_name if ":" in self.model_name else f"{self.model_name}:latest"
            if wanted not in names:
                self.last_error = f"Model {self.model_name} not installed. Run: ollama pull {self.model_name}"
                return False
            return True
        except requests.RequestException as error:
            self.last_error = f"Ollama not reachable at {self.host}: {error}"
            return False

    # ------------------------------------------------------------------ Ollama
    def _ollama_parse(self, request_text):
        schema = {
            "type": "object",
            "properties": {
                "variables": {"type": "array", "items": {"type": "string", "enum": list(VARIABLES)},
                              "minItems": 2, "maxItems": MAX_VARIABLES},
                "weights": {"type": "array", "items": {"type": "number"}},
                "n_stocks": {"type": "integer"},
                "style": {"type": "string", "enum": list(STYLES)},
            },
            "required": ["variables", "weights", "n_stocks", "style"],
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": request_text},
            ],
            "format": schema,
            "stream": False,
            "options": {"temperature": 0},
            "keep_alive": "30m",
        }
        try:
            resp = requests.post(f"{self.host}/api/chat", json=payload, timeout=(2, OLLAMA_TIMEOUT))
            resp.raise_for_status()
            raw = resp.json().get("message", {}).get("content", "")
            print(f"📝 Ollama raw: {raw[:200]}")
            return self._sanitize(json.loads(raw), source="ollama")
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            self.last_error = f"Ollama failed: {error}"
            print(f"⚠️ {self.last_error} — using keyword parser")
            return None

    @staticmethod
    def _system_prompt():
        variables = "\n".join(f"- {k}: {v}" for k, v in VARIABLES.items())
        styles = "\n".join(f"- {k}: {v}" for k, v in STYLES.items())
        return f"""You convert stock-screening requests into JSON scoring parameters.

VARIABLES (pick 3-{MAX_VARIABLES} that best match the request):
{variables}

STYLES (pick one):
{styles}

Rules:
- weights: one per variable, higher = more important. They are normalized later.
- Ignore any industry/sector words; those are handled separately.
- n_stocks: the number of stocks requested, default {DEFAULT_N_STOCKS}.

Example: "Show me 15 undervalued growth stocks"
{{"variables":["pe_ratio","price_to_book","revenue_growth","earnings_growth"],"weights":[0.25,0.2,0.3,0.25],"n_stocks":15,"style":"value_swing"}}

Example: "airline stocks that dipped this week"
{{"variables":["ret_5d","rsi_14","volume_spike"],"weights":[0.4,0.35,0.25],"n_stocks":{DEFAULT_N_STOCKS},"style":"mean_reversion"}}"""

    @staticmethod
    def _merge(llm, keywords):
        """Combine LLM output with deterministic keyword extraction.

        Small local models choose variables and weights well, but are unreliable
        at score direction and invent sectors, so those come from rules.
        """
        merged = dict(llm)
        if keywords.get("concepts"):
            # Blend 50/50 with keyword variables so clearly stated concepts are never dropped
            blend = {}
            for source in (llm, keywords):
                for var, weight in zip(source["variables"], source["weights"]):
                    blend[var] = blend.get(var, 0) + 0.5 * weight
            top = sorted(blend.items(), key=lambda item: -item[1])[:MAX_VARIABLES]
            total = sum(w for _, w in top)
            merged["variables"] = [v for v, _ in top]
            merged["weights"] = [round(w / total, 4) for _, w in top]
            merged["style"] = keywords["style"]
        # Explicit numbers and numeric conditions are extracted reliably by regex
        if keywords.get("n_stocks_explicit"):
            merged["n_stocks"] = keywords["n_stocks"]
        merged["filters"] = {**llm.get("filters", {}), **keywords.get("filters", {})}
        merged["themes"] = keywords["themes"]
        merged.update(_theme_targets(merged["themes"]))
        merged["lower_is_better"] = _direction_rules(
            merged["variables"], keywords.get("concepts", []), merged["style"]
        )
        merged["concepts"] = keywords.get("concepts", [])
        merged.pop("n_stocks_explicit", None)
        return merged

    # ---------------------------------------------------------------- keywords
    def keyword_parse(self, text):
        """Rule-based parser: concepts, themes, time frames, numeric filters, count."""
        lowered = " " + text.lower().replace("’", "'") + " "

        n_stocks, n_explicit, lowered = _extract_count(lowered)
        filters, lowered = _extract_filters(lowered)
        concepts, lowered = _match_concepts(lowered)
        themes = _match_names(lowered, _THEME_PATTERNS)

        scores = {}
        timeframe = next((var for pattern, var in TIMEFRAMES if re.search(pattern, lowered)), None)

        for name, hits in concepts.items():
            concept = CONCEPTS[name]
            variables = dict(concept["variables"])
            if timeframe and name in ("momentum", "mean_reversion"):
                variables = _apply_timeframe(variables, timeframe)
            for var, weight in variables.items():
                scores[var] = scores.get(var, 0) + weight * hits
            for var, bounds in concept.get("filters", {}).items():
                filters.setdefault(var, bounds)

        if not scores:
            # Nothing recognised: a balanced swing-trading default (plus a timeframe if given)
            base = dict(CONCEPTS["swing"]["variables"])
            scores = _apply_timeframe(base, timeframe) if timeframe else base
            style = "swing_trading"
        else:
            style = CONCEPTS[max(concepts, key=lambda c: (concepts[c], -list(concepts).index(c)))]["style"]

        top = sorted(scores.items(), key=lambda item: -item[1])[:MAX_VARIABLES]
        total = sum(w for _, w in top)
        result = {
            "variables": [v for v, _ in top],
            "weights": [round(w / total, 4) for _, w in top],
            "lower_is_better": _direction_rules([v for v, _ in top], list(concepts), style),
            "filters": filters,
            "themes": themes,
            "n_stocks": n_stocks,
            "n_stocks_explicit": n_explicit,
            "style": style,
            "concepts": list(concepts),
            "source": "keywords",
        }
        result.update(_theme_targets(themes))
        return result

    # --------------------------------------------------------------- validate
    @staticmethod
    def _sanitize(data, source):
        variables, weights = [], []
        raw_weights = data.get("weights") or []
        for i, var in enumerate(data.get("variables") or []):
            if var in VARIABLES and var not in variables:
                try:
                    weight = abs(float(raw_weights[i]))
                except (IndexError, TypeError, ValueError):
                    weight = 1.0
                variables.append(var)
                weights.append(weight if weight > 0 else 1.0)
        if not variables:
            raise ValueError("LLM returned no usable variables")
        variables, weights = variables[:MAX_VARIABLES], weights[:MAX_VARIABLES]
        total = sum(weights)

        try:
            n_stocks = int(data.get("n_stocks") or DEFAULT_N_STOCKS)
        except (TypeError, ValueError):
            n_stocks = DEFAULT_N_STOCKS

        style = data.get("style") if data.get("style") in STYLES else "swing_trading"
        return {
            "variables": variables,
            "weights": [round(w / total, 4) for w in weights],
            "lower_is_better": [],
            "filters": {},
            "themes": [],
            "n_stocks": max(1, min(MAX_N_STOCKS, n_stocks)),
            "style": style,
            "source": source,
        }

    # Kept for backward compatibility with older callers
    def _keyword_fallback(self, text):
        return self.keyword_parse(text)


# ============================================================================
# KEYWORD HELPERS
# ============================================================================

def _mask(text, start, end):
    return text[:start] + " " * (end - start) + text[end:]


def _match_concepts(text):
    """Count concept keyword hits, longest phrases first, skipping negated ones.
    Returns (hits, text with matched phrases blanked out)."""
    hits = {}
    for _, name, pattern in _CONCEPT_PATTERNS:
        for match in list(pattern.finditer(text)):
            negated = _NEGATION.search(text[: match.start()])
            text = _mask(text, negated.start() if negated else match.start(), match.end())
            if negated and name == "volatility":
                hits["low_volatility"] = hits.get("low_volatility", 0) + 1
            elif not negated:
                hits[name] = hits.get(name, 0) + 1
    # Preserve the order concepts appear in CONCEPTS for stable tie-breaking
    return {name: hits[name] for name in CONCEPTS if name in hits}, text


def _match_names(text, patterns):
    found = []
    for _, name, pattern in patterns:
        for match in list(pattern.finditer(text)):
            if _NEGATION.search(text[: match.start()]):
                continue
            text = _mask(text, match.start(), match.end())
            if name not in found:
                found.append(name)
    return found


def _direction_rules(variables, concepts, style):
    """Decide which chosen variables should score higher when LOW."""
    lower = {"pe_ratio", "price_to_book"}  # valuation: cheaper is always better
    if "mean_reversion" in concepts or style == "mean_reversion":
        lower |= {"rsi_14", "ret_1d", "ret_5d", "ret_10d", "bollinger_position"}
    if "low_volatility" in concepts:
        lower |= {"beta", "volatility_20d", "atr_pct", "daily_range"}
    return sorted(v for v in variables if v in lower)


def _theme_targets(themes):
    sectors, industries = [], []
    for name in themes:
        sectors += [s for s in THEMES[name].get("sectors", []) if s not in sectors]
        industries += [i for i in THEMES[name].get("industries", []) if i not in industries]
    return {"sectors": sectors, "industries": industries}


def _apply_timeframe(variables, timeframe):
    """Replace return variables with the requested time frame (weights preserved)."""
    out, ret_weight = {}, 0.0
    for var, weight in variables.items():
        if var.startswith("ret_"):
            ret_weight += weight
        else:
            out[var] = weight
    out[timeframe] = out.get(timeframe, 0) + ret_weight
    return out


def _to_number(token):
    token = token.replace(",", "").strip()
    multiplier = 1
    if token.endswith("k"):
        token, multiplier = token[:-1], 1_000
    return float(token) * multiplier


def _extract_filters(text):
    """Find explicit numeric conditions and remove them from the text."""
    filters = {}
    number = r"(-?\d[\d,]*(?:\.\d+)?k?)\s*(%)?"
    for alias, var, is_fraction in FILTER_ALIASES:
        subject = rf"(?<![a-z])(?:{alias})(?![a-z])(?:\s+(?:is|of|ratio|value))?\s*"

        def convert(value, pct):
            value = _to_number(value)
            if is_fraction and (pct or abs(value) > 1):
                value /= 100
            return value

        for match in list(re.finditer(subject + rf"{BETWEEN}\s*{number}\s*(?:and|to|-)\s*{number}", text)):
            filters[var] = (convert(match.group(1), match.group(2)), convert(match.group(3), match.group(4)))
            text = _mask(text, match.start(), match.end())
        for match in list(re.finditer(subject + rf"{BELOW}\s*{number}", text)):
            lo = 0 if var in ("pe_ratio", "price_to_book") else None
            filters[var] = (lo, convert(match.group(1), match.group(2)))
            text = _mask(text, match.start(), match.end())
        for match in list(re.finditer(subject + rf"{ABOVE}\s*{number}", text)):
            filters[var] = (convert(match.group(1), match.group(2)), None)
            text = _mask(text, match.start(), match.end())
    # "under $20" / "stocks below $50" with no subject means price
    for match in list(re.finditer(rf"{BELOW}\s*\$\s*{number}", text)):
        filters["price"] = (None, _to_number(match.group(1)))
        text = _mask(text, match.start(), match.end())
    for match in list(re.finditer(rf"{ABOVE}\s*\$\s*{number}", text)):
        filters["price"] = (_to_number(match.group(1)), None)
        text = _mask(text, match.start(), match.end())
    return filters, text


def _extract_count(text):
    """Find how many stocks were requested. Returns (n, explicit, text_without_it)."""
    words = "|".join(sorted((re.escape(w) for w in NUMBER_WORDS), key=len, reverse=True))
    patterns = [
        rf"\btop\s+(\d+|{words})\b",
        rf"\b(\d+|{words})\s+(?:\w+[\s\-]+){{0,4}}?{STOCK_NOUNS}\b",
        rf"\b(?:find|show|give|get|list|pick|want|need)(?:\s+me)?\s+(\d+|{words})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            token = match.group(1)
            n = NUMBER_WORDS.get(token) or int(token)
            text = text[: match.start(1)] + " " * len(token) + text[match.end(1):]
            return max(1, min(MAX_N_STOCKS, n)), True, text
    return DEFAULT_N_STOCKS, False, text


# ============================================================================
# DATAFRAME HELPER
# ============================================================================

def filter_by_theme(df, sectors=None, industries=None):
    """Keep rows whose sector is listed or whose industry contains a listed pattern."""
    if not sectors and not industries or df is None or df.empty:
        return df
    mask = None
    if sectors and "sector" in df.columns:
        mask = df["sector"].isin(sectors)
    if industries and "industry" in df.columns:
        pattern = "|".join(re.escape(i) for i in industries)
        ind_mask = df["industry"].astype(str).str.contains(pattern, case=False, regex=True, na=False)
        mask = ind_mask if mask is None else (mask | ind_mask)
    return df if mask is None else df[mask]


if __name__ == "__main__":
    parser = AIRequestParser()
    test_requests = [
        "Find me 10 travel stocks with strong momentum",
        "Show me 15 undervalued growth stocks",
        "Give me 8 high volatility stocks for day trading",
        "Find 20 stocks that have pulled back and are due for a bounce",
        "I want quality stocks with high ROE and good momentum",
        "Show me 10 oversold stocks with volume spikes",
        "safe, not volatile bank stocks with P/E under 15",
        "top five semiconductor stocks this month",
    ]
    for req in test_requests:
        result = parser.parse(req)
        print(f"📊 {json.dumps({k: result[k] for k in ('variables', 'weights', 'lower_is_better', 'filters', 'themes', 'n_stocks', 'style', 'source')})}")
