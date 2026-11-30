from universe import get_universe
from screening import build_dataset, screen_1, screen_2

import os

os.environ["PYTHONHTTPSVERIFY"] = "0"
os.environ["NO_PROXY"] = "*"
os.environ["YFINANCE_CACHE"] = "false"

def main():

    print("\nSTEP 1: Universe\n")
    universe = get_universe()

    print("\nSTEP 2: Building dataset\n")
    df = build_dataset(universe)

    print("\nSTEP 3: Screen 1\n")
    df1 = screen_1(df)

    print("\nSTEP 4: Screen 2\n")
    # You can change the style here!
    top20 = screen_2(df1, style="swing_trading")

    print("\nTOP 20:\n")
    print(top20[["symbol", "score"]])

    top20.to_csv("top20.csv", index=False)

if __name__ == "__main__":
    main()