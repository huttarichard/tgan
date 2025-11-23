import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, accuracy_score


def analyze_performance(file_path):
    # Load data
    df = pd.read_csv(file_path)
    # Coerce errors to NaT to handle corrupted dates like '201'
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Coerce numeric columns
    df["Actual_Return"] = pd.to_numeric(df["Actual_Return"], errors="coerce")
    df["Pred_Return"] = pd.to_numeric(df["Pred_Return"], errors="coerce")

    # Clean data (remove any NaNs from date conversion or other columns)
    df = df.dropna()

    print(f"Total Rows: {len(df)}")
    print(f"Date Range: {df['Date'].min().date()} to {df['Date'].max().date()}")

    # Define segments
    # Based on logs, data becomes dense around 2017-2018.
    # Let's look at the variance of predictions to find where they "wake up".
    # Zero embeddings -> Constant prediction (bias).
    # We can detect "dead" zones by low variance in predictions.

    # Let's pick a manual cutoff for now based on the log info: 2018-01-01
    cutoff_date = pd.Timestamp("2022-01-01")

    df_early = df[df["Date"] < cutoff_date]
    df_late = df[df["Date"] >= cutoff_date]

    def evaluate(sub_df, name):
        if len(sub_df) == 0:
            print(f"\n--- {name} (No Data) ---")
            return

        y_true = sub_df["Actual_Return"]
        y_pred = sub_df["Pred_Return"]

        # MSE
        mse = mean_squared_error(y_true, y_pred)

        # Directional Accuracy
        # Note: Using sign(Pred)
        true_dir = (y_true > 0).astype(int)
        pred_dir = (y_pred > 0).astype(int)
        acc = accuracy_score(true_dir, pred_dir)

        # Baseline Accuracy (Always Buy)
        base_acc = true_dir.mean()

        # Strategy Returns (Long/Short)
        # If pred > 0, Buy. If pred < 0, Short.
        # positions = np.where(y_pred > 0, 1, -1)
        # strat_returns = positions * y_true

        # Strategy Returns (Long/Cash)
        # If pred > 0, Buy. If pred <= 0, Cash (0 return).
        positions = np.where(y_pred > 0, 1, 0)
        strat_returns = positions * y_true

        cum_strat = (1 + strat_returns).cumprod()
        cum_hold = (1 + y_true).cumprod()

        total_ret_strat = cum_strat.iloc[-1] - 1
        total_ret_hold = cum_hold.iloc[-1] - 1

        # Max Drawdown
        running_max_strat = cum_strat.cummax()
        drawdown_strat = (cum_strat - running_max_strat) / running_max_strat
        max_dd_strat = drawdown_strat.min()

        running_max_hold = cum_hold.cummax()
        drawdown_hold = (cum_hold - running_max_hold) / running_max_hold
        max_dd_hold = drawdown_hold.min()

        # Sharpe Ratio (assuming daily)
        # annualize by sqrt(252)
        sharpe_strat = (
            (strat_returns.mean() / strat_returns.std()) * np.sqrt(252)
            if strat_returns.std() > 0
            else 0
        )
        sharpe_hold = (y_true.mean() / y_true.std()) * np.sqrt(252)

        print(f"\n--- {name} ({len(sub_df)} days) ---")
        print(f"MSE: {mse:.8f}")
        print(f"Directional Accuracy: {acc:.2%} (Baseline: {base_acc:.2%})")
        print(
            f"Total Return (Long/Cash): {total_ret_strat:.2%} vs Buy&Hold: {total_ret_hold:.2%}"
        )
        print(f"Sharpe Ratio: {sharpe_strat:.2f} vs Buy&Hold: {sharpe_hold:.2f}")
        print(f"Max Drawdown: {max_dd_strat:.2%} vs Buy&Hold: {max_dd_hold:.2%}")
        print(f"Correlation: {y_true.corr(y_pred):.4f}")

        # Random Baseline Comparison (Permutation Test)
        n_permutations = 1000
        random_sharpes = []
        random_accs = []

        for _ in range(n_permutations):
            # Shuffle predictions
            shuffled_pred = np.random.permutation(y_pred)

            # Accuracy
            shuffled_pred_dir = (shuffled_pred > 0).astype(int)
            rand_acc = accuracy_score(true_dir, shuffled_pred_dir)
            random_accs.append(rand_acc)

            # Sharpe / Returns
            # Construct random positions based on shuffled predictions
            rand_positions = np.where(shuffled_pred > 0, 1, 0)
            rand_returns = rand_positions * y_true

            if rand_returns.std() > 0:
                rand_sharpe = (rand_returns.mean() / rand_returns.std()) * np.sqrt(252)
            else:
                rand_sharpe = 0
            random_sharpes.append(rand_sharpe)

        random_sharpes = np.array(random_sharpes)
        random_accs = np.array(random_accs)

        # P-values (One-sided: is Strategy > Random?)
        p_value_sharpe = (np.sum(random_sharpes >= sharpe_strat) + 1) / (
            n_permutations + 1
        )
        p_value_acc = (np.sum(random_accs >= acc) + 1) / (n_permutations + 1)

        print(f"Randomized P-Values (N={n_permutations}):")
        print(f"  Accuracy > Random: p={p_value_acc:.4f}")
        print(f"  Sharpe > Random:   p={p_value_sharpe:.4f}")

    evaluate(df, "Full Period")
    evaluate(df_early, "Early Period (Sparse Data: < 2020)")
    evaluate(df_late, "Late Period (Active Data: >= 2020)")

    # Rolling Accuracy Plot data check
    df["Correct"] = ((df["Actual_Return"] > 0) == (df["Pred_Return"] > 0)).astype(int)
    df["Rolling_Acc"] = df["Correct"].rolling(window=100).mean()

    # Print recent rolling accuracy
    print(f"\nRecent 100-day Accuracy: {df['Rolling_Acc'].iloc[-1]:.2%}")

    # Plotting
    plt.figure(figsize=(12, 6))

    # Calculate cumulative returns for full period for plotting
    y_true = df["Actual_Return"]
    y_pred = df["Pred_Return"]
    positions = np.where(y_pred > 0, 1, 0)
    strat_returns = positions * y_true

    df["Cum_Strat"] = (1 + strat_returns).cumprod()
    df["Cum_Hold"] = (1 + y_true).cumprod()

    plt.plot(df["Date"], df["Cum_Hold"], label="Buy & Hold (SPY)", alpha=0.7)
    plt.plot(
        df["Date"], df["Cum_Strat"], label="TGAN Strategy (Long/Cash)", linewidth=2
    )

    # Mark the active data cutoff
    plt.axvline(
        x=cutoff_date, color="r", linestyle="--", label="Start of Dense Data (2018)"
    )

    plt.title("Cumulative Returns: TGAN Strategy vs Buy & Hold")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return (Growth of $1)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    output_plot = os.path.join(os.path.dirname(file_path), "strategy_comparison.png")
    plt.savefig(output_plot)
    print(f"\nPlot saved to {output_plot}")


if __name__ == "__main__":
    import os

    # Default to looking in the same directory as the script
    default_path = os.path.join(os.path.dirname(__file__), "result.csv")
    analyze_performance(default_path)
