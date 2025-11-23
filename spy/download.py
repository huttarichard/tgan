import yfinance as yf
import pandas as pd


def download_spy():
    print("Downloading SPY data locally...")
    try:
        # Using a wide range to cover all likely KG dates
        df = yf.download("SPY", start="2010-01-01", end=None, auto_adjust=True)

        if df.empty:
            print("Error: Downloaded DataFrame is empty.")
            return

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        output_file = "processed/spy_data.csv"
        df.to_csv(output_file)
        print(f"Success! Saved {output_file} with {len(df)} rows.")
        print("Upload this file to your server in the same directory as learn_spy.py")

    except Exception as e:
        print(f"Error downloading data: {e}")


if __name__ == "__main__":
    download_spy()
