"""
Walk-forward analysis using GNN encoder against SPY.

This script:
1. Loads a pre-trained TGAN model and Knowledge Graph data.
2. Downloads SPY data from Yahoo Finance.
3. Aligns the KG timeframe with SPY trading days.
4. Performs a walk-forward validation:
   - At each step t (trading day):
     - Generates graph embeddings using the TGAN encoder based on recent activity.
     - Trains a simple regressor on (Embeddings[0...t-1] -> Returns[1...t]).
     - Predicts SPY return for t+1.
     - Evaluates performance.
"""

import argparse
import logging
import json
import datetime
import os

import numpy as np
import pandas as pd
import torch

# import yfinance as yf # Unused now that we rely on local file mainly
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.preprocessing import StandardScaler

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from module import TGAN
from graph import NeighborFinder

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger()


def parse_args():
    parser = argparse.ArgumentParser("Walk-forward GNN analysis against SPY")
    parser.add_argument(
        "-d", "--data", type=str, default="kg", help="dataset name (e.g. kg, wikipedia)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="path to trained TGAN model checkpoint",
    )
    parser.add_argument(
        "--n_degree", type=int, default=20, help="number of neighbors to sample"
    )
    parser.add_argument(
        "--n_head", type=int, default=2, help="number of heads used in attention layer"
    )
    parser.add_argument(
        "--n_layer", type=int, default=2, help="number of network layers"
    )
    parser.add_argument(
        "--node_dim", type=int, default=100, help="Dimensions of the node embedding"
    )
    parser.add_argument(
        "--time_dim", type=int, default=100, help="Dimensions of the time embedding"
    )
    parser.add_argument(
        "--agg_method", type=str, choices=["attn", "lstm", "mean"], default="attn"
    )
    parser.add_argument(
        "--attn_mode", type=str, choices=["prod", "map"], default="prod"
    )
    parser.add_argument(
        "--time", type=str, choices=["time", "pos", "empty"], default="time"
    )
    parser.add_argument(
        "--uniform",
        action="store_true",
        help="take uniform sampling from temporal neighbors",
    )

    # SPY specific args
    parser.add_argument(
        "--ticker", type=str, default="SPY", help="Ticker symbol to predict"
    )
    parser.add_argument(
        "--window_size",
        type=int,
        default=100,
        help="Initial window size for training predictor",
    )
    parser.add_argument(
        "--horizon", type=int, default=1, help="Prediction horizon in days"
    )
    parser.add_argument(
        "--embedding_window",
        type=str,
        default="1d",
        help="Lookback window for aggregating node embeddings (e.g. 1d, 7d)",
    )

    return parser.parse_args()


def load_data(data_name):
    """Load KG data and mappings"""
    data_path = f"./processed/ml_{data_name}.csv"
    feat_path = f"./processed/ml_{data_name}.npy"
    node_path = f"./processed/ml_{data_name}_node.npy"
    mapping_path = f"./processed/ml_{data_name}_mapping.json"

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    g_df = pd.read_csv(data_path)
    e_feat = np.load(feat_path)
    n_feat = np.load(node_path)

    logger.info(
        f"Loaded data - DF shape: {g_df.shape}, Edge Feat: {e_feat.shape}, Node Feat: {n_feat.shape}"
    )
    logger.debug(f"Columns: {g_df.columns.tolist()}")

    # Handle feature padding if mismatched
    if n_feat.shape[1] != e_feat.shape[1]:
        if n_feat.shape[1] < e_feat.shape[1]:
            padding = e_feat.shape[1] - n_feat.shape[1]
            n_feat = np.pad(n_feat, ((0, 0), (0, padding)), mode="constant")
        else:
            padding = n_feat.shape[1] - e_feat.shape[1]
            e_feat = np.pad(e_feat, ((0, 0), (0, padding)), mode="constant")

    mapping = None
    if os.path.exists(mapping_path):
        with open(mapping_path, "r") as f:
            mapping = json.load(f)

    return g_df, n_feat, e_feat, mapping


def get_spy_data(ticker, start_date, end_date):
    """Download and prepare SPY data"""

    # Try loading local file first
    local_file = "spy/spy_data.csv"
    if os.path.exists(local_file):
        logger.info(f"Loading SPY data from local file: {local_file}")
        df = pd.read_csv(local_file, index_col=0, parse_dates=True)
        # Filter by date range
        df = df[(df.index >= start_date) & (df.index <= end_date)]
    else:
        raise FileNotFoundError(f"Local SPY data file not found: {local_file}")

    # Calculate returns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["Return"] = df["Close"].pct_change()
    df["Target"] = (df["Return"].shift(-1) > 0).astype(int)  # Next day direction
    df["NextReturn"] = df["Return"].shift(-1)

    df = df.dropna()
    logger.info(f"SPY Data Shape after cleaning: {df.shape}")
    logger.debug(f"SPY Head:\n{df.head()}")
    logger.debug(f"SPY Tail:\n{df.tail()}")
    return df


def get_graph_embedding(tgan, active_nodes, current_time, num_neighbors, device):
    """
    Generate a graph embedding by pooling embeddings of active nodes.

    Args:
        tgan: The TGAN model
        active_nodes: List of node indices active in the lookback window
        current_time: The current timestamp to query the model at
        num_neighbors: Number of neighbors to sample

    Returns:
        numpy array of shape (embedding_dim,)
    """
    if len(active_nodes) == 0:
        return np.zeros(tgan.feat_dim)

    # Limit number of nodes to process to avoid OOM/slowness
    MAX_NODES = 1000
    if len(active_nodes) > MAX_NODES:
        active_nodes = np.random.choice(active_nodes, MAX_NODES, replace=False)

    # Use the temporal convolution part of TGAN to get embeddings
    # We access the internal method 'tem_conv'
    with torch.no_grad():
        # TGAN.tem_conv returns the embeddings
        embeddings = tgan.tem_conv(
            active_nodes,
            np.full(len(active_nodes), current_time),
            tgan.num_layers,
            num_neighbors,
        )

    # logger.debug(f"Active nodes: {len(active_nodes)}, Embeddings shape: {embeddings.shape}")

    # Mean pool the embeddings
    graph_embedding = embeddings.mean(dim=0).cpu().numpy()
    return graph_embedding


def main():
    args = parse_args()

    # 1. Load KG Data
    logger.info("Loading Knowledge Graph data...")
    g_df, n_feat, e_feat, mapping = load_data(args.data)

    # Setup NeighborFinder
    adj_list = [[] for _ in range(max(g_df.u.max(), g_df.i.max()) + 1)]
    for src, dst, eidx, ts in zip(
        g_df.u.values, g_df.i.values, g_df.idx.values, g_df.ts.values
    ):
        adj_list[src].append((dst, eidx, ts))
        adj_list[dst].append((src, eidx, ts))

    ngh_finder = NeighborFinder(adj_list, uniform=args.uniform)

    # 2. Load Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    tgan = TGAN(
        ngh_finder,
        n_feat,
        e_feat,
        num_layers=args.n_layer,
        use_time=args.time,
        agg_method=args.agg_method,
        attn_mode=args.attn_mode,
        seq_len=args.n_degree,
        n_head=args.n_head,
        drop_out=0.1,
        node_dim=args.node_dim,
        time_dim=args.time_dim,
    )

    if args.model_path and os.path.exists(args.model_path):
        logger.info(f"Loading model weights from {args.model_path}")
        tgan.load_state_dict(torch.load(args.model_path, map_location=device))
    else:
        logger.warning(
            "No model path provided or file not found! Using untrained model (random weights)."
        )

    tgan = tgan.to(device)
    tgan.eval()

    # 3. Time Alignment
    # KG timestamps are seconds since first_entity_time
    if mapping and "first_entity_time" in mapping:
        start_ts = mapping["first_entity_time"]
    else:
        # Fallback if mapping missing (e.g. wiki dataset), assume starts at 0 relative to some date or just handle relative
        # For now, let's default to a recent date if using test data, or 2000-01-01
        logger.warning("No time mapping found. Assuming KG starts at 2015-01-01.")
        start_ts = datetime.datetime(2015, 1, 1).timestamp()

    # Convert KG max time to date
    max_kg_time = g_df.ts.max()
    kg_start_dt = datetime.datetime.fromtimestamp(start_ts)
    kg_end_dt = datetime.datetime.fromtimestamp(start_ts + max_kg_time)

    logger.info(f"KG Time Range: {kg_start_dt} to {kg_end_dt}")

    # 4. Load SPY Data
    spy_df = get_spy_data(
        args.ticker, kg_start_dt.strftime("%Y-%m-%d"), kg_end_dt.strftime("%Y-%m-%d")
    )
    logger.info(f"Loaded {len(spy_df)} trading days for {args.ticker}")

    # 5. Walk-Forward Loop
    X = []  # Graph embeddings
    y_reg = []  # Next day return
    y_clf = []  # Next day direction
    dates = []

    # Lookback window for "active nodes" (seconds)
    if args.embedding_window.endswith("d"):
        lookback_sec = int(args.embedding_window[:-1]) * 24 * 3600
    else:
        lookback_sec = 24 * 3600

    logger.info("Starting walk-forward generation...")

    for date, row in spy_df.iterrows():
        # Convert trading day close to KG timestamp
        # date is a Timestamp, we assume close at 16:00 local?
        # Let's just use the timestamp of the index (usually midnight UTC or similar, careful with TZs)
        # To be safe, we use the timestamp of the date + 16 hours (market close)

        market_time_dt = date + datetime.timedelta(hours=16)
        current_kg_time = market_time_dt.timestamp() - start_ts

        if current_kg_time < 0:
            continue

        if current_kg_time > max_kg_time:
            break

        # Find nodes active in [current_kg_time - lookback, current_kg_time]
        window_start = current_kg_time - lookback_sec
        active_mask = (g_df.ts > window_start) & (g_df.ts <= current_kg_time)
        active_edges = g_df[active_mask]

        if len(active_edges) == 0:
            # No activity, use zero vector or skip
            emb = np.zeros(tgan.feat_dim)
        else:
            active_nodes = np.unique(
                np.concatenate([active_edges.u.values, active_edges.i.values])
            )
            emb = get_graph_embedding(
                tgan, active_nodes, current_kg_time, args.n_degree, device
            )

        X.append(emb)
        y_reg.append(row["NextReturn"])
        y_clf.append(row["Target"])
        dates.append(date)

        if len(X) % 1000 == 0:
            logger.info(f"Processed {len(X)} days...")

    X = np.array(X)
    y_reg = np.array(y_reg)
    y_clf = np.array(y_clf)

    # Assertions to ensure data integrity
    assert len(X) > 0, "No embeddings generated! Check date alignment."
    assert len(X) == len(y_reg), f"Mismatch: X={len(X)}, y={len(y_reg)}"
    assert X.shape[1] == tgan.feat_dim, f"Wrong embedding dim: {X.shape[1]}"

    logger.info("=" * 50)
    logger.info(
        f"Walk-forward data prep complete. X shape: {X.shape}, y_reg shape: {y_reg.shape}"
    )

    # Check for zero-vectors (days with no data)
    zero_rows = np.where(~X.any(axis=1))[0]
    logger.info(
        f"Days with ZERO graph embeddings (no KG activity): {len(zero_rows)} / {len(X)}"
    )
    if len(zero_rows) > 0:
        logger.info(
            f"  Example zero-embedding dates: {dates[zero_rows[0]]}, {dates[zero_rows[-1]]}"
        )
    logger.info("=" * 50)

    # 6. Train/Test Split & Evaluation (Walk-Forward)
    start_idx = args.window_size

    preds_reg = []
    actuals_reg = []
    actuals_clf = []

    logger.info(f"Starting predictive modeling (Initial window: {start_idx})...")
    logger.info("Using Ridge Regression only (fast mode)")

    # Simple scaler
    scaler = StandardScaler()

    # Log header for the training loop
    logger.info("Training progress:")

    for i in range(start_idx, len(X)):
        # Train on 0...i-1
        X_train = X[:i]
        y_train_reg = y_reg[:i]

        # Test on i
        X_test = X[i : i + 1]
        y_test_reg = y_reg[i]
        y_test_clf = y_clf[i]

        # DEBUG: Print detailed training stats every 500 days
        if i % 500 == 0:
            train_nonzero = np.count_nonzero(np.any(X_train, axis=1))
            logger.info(
                f"  Day {i} ({dates[i].date()}): Training on {i} samples ({train_nonzero} non-zero)."
            )

        # Scale
        scaler.fit(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Regression
        reg = Ridge(alpha=1.0)
        reg.fit(X_train_scaled, y_train_reg)
        pred_r = reg.predict(X_test_scaled)[0]

        preds_reg.append(pred_r)
        actuals_reg.append(y_test_reg)
        actuals_clf.append(y_test_clf)

    # Metrics
    mse = mean_squared_error(actuals_reg, preds_reg)
    # Directional accuracy
    pred_dirs = [1 if p > 0 else 0 for p in preds_reg]  # Using regression sign
    acc_reg = accuracy_score(actuals_clf, pred_dirs)

    logger.info("=" * 50)
    logger.info(f"RESULTS ({args.ticker})")
    logger.info("=" * 50)
    logger.info(f"Days Evaluated: {len(preds_reg)}")
    logger.info(f"Regression MSE: {mse:.6f}")
    logger.info(f"Directional Accuracy (from Reg): {acc_reg:.4f}")

    # Baseline (Buy and Hold)
    baseline_acc = sum(actuals_clf) / len(actuals_clf)
    logger.info(f"Baseline (Always Buy) Accuracy: {baseline_acc:.4f}")

    # Save results
    res_df = pd.DataFrame(
        {
            "Date": dates[start_idx:],
            "Actual_Return": actuals_reg,
            "Pred_Return": preds_reg,
        }
    )
    res_df.to_csv("spy/results.csv", index=False)
    logger.info("Detailed results saved to spy/results.csv")


if __name__ == "__main__":
    main()
