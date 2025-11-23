"""
Surprise/Anomaly Detector for Knowledge Graph Relationships

Finds relationships that:
1. Actually exist in your KG (real edges)
2. But the model thinks are unlikely (low probability)
→ These are SURPRISES = Trading signals!
"""

import json
import argparse
import numpy as np
import pandas as pd
import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from module import TGAN
from graph import NeighborFinder

parser = argparse.ArgumentParser("Detect surprising relationships in test data")
parser.add_argument("-d", "--data", type=str, default="kg", help="dataset name")
parser.add_argument(
    "--model_path", type=str, required=True, help="path to trained model"
)
parser.add_argument("--n_degree", type=int, default=20, help="number of neighbors")
parser.add_argument("--n_head", type=int, default=2, help="number of attention heads")
parser.add_argument("--n_layer", type=int, default=2, help="number of layers")
parser.add_argument(
    "--agg_method", type=str, default="attn", choices=["attn", "lstm", "mean"]
)
parser.add_argument("--attn_mode", type=str, default="prod", choices=["prod", "map"])
parser.add_argument(
    "--time", type=str, default="time", choices=["time", "pos", "empty"]
)
parser.add_argument("--uniform", action="store_true", help="uniform sampling")
parser.add_argument("--top_k", type=int, default=50, help="number of surprises to show")
parser.add_argument(
    "--batch_size", type=int, default=100, help="batch size for inference"
)
parser.add_argument(
    "--entity_mapping",
    type=str,
    default=None,
    help="path to entity mapping JSON (from mapping.py)",
)

args = parser.parse_args()

print("=" * 80)
print("SURPRISE DETECTOR - Finding Anomalous Relationships")
print("=" * 80)
print()

# Load data
print("Loading data...")
g_df = pd.read_csv(f"./processed/ml_{args.data}.csv")
e_feat = np.load(f"./processed/ml_{args.data}.npy")
n_feat = np.load(f"./processed/ml_{args.data}_node.npy")

# Pad features if needed
if n_feat.shape[1] != e_feat.shape[1]:
    if n_feat.shape[1] < e_feat.shape[1]:
        padding_size = e_feat.shape[1] - n_feat.shape[1]
        n_feat = np.pad(n_feat, ((0, 0), (0, padding_size)), mode="constant")
    else:
        padding_size = n_feat.shape[1] - e_feat.shape[1]
        e_feat = np.pad(e_feat, ((0, 0), (0, padding_size)), mode="constant")

# Load entity mappings
print("Loading entity mappings...")

# Load node_id → hash mapping (from process_kg.py)
with open(f"./processed/ml_{args.data}_mapping.json", "r") as f:
    mapping = json.load(f)
idx_to_hash = {int(k): v for k, v in mapping["idx_to_hash"].items()}

# Load hash → entity info mapping (from mapping.py)
entity_info = {}
with open(args.entity_mapping, "r") as f:
    entity_info = json.load(f)

# Split data (same as learn_edge.py)
src_l = g_df.u.values
dst_l = g_df.i.values
e_idx_l = g_df.idx.values
ts_l = g_df.ts.values
max_idx = max(src_l.max(), dst_l.max())

val_time, test_time = np.quantile(g_df.ts, [0.70, 0.85])

# Get test data
valid_test_flag = ts_l > test_time
test_src_l = src_l[valid_test_flag]
test_dst_l = dst_l[valid_test_flag]
test_ts_l = ts_l[valid_test_flag]

print(f"  Total edges: {len(src_l)}")
print(f"  Test edges: {len(test_src_l)}")
print(f"  Time split - Test: > {test_time:.0f}")

# Build full graph (for neighbor lookup)
print("Building graph structure...")
full_adj_list = [[] for _ in range(max_idx + 1)]
for src, dst, eidx, ts in zip(src_l, dst_l, e_idx_l, ts_l):
    full_adj_list[src].append((dst, eidx, ts))
    full_adj_list[dst].append((src, eidx, ts))
full_ngh_finder = NeighborFinder(full_adj_list, uniform=args.uniform)

# Initialize model
print("Loading trained model...")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"  Device: {device}")

tgan = TGAN(
    full_ngh_finder,
    n_feat,
    e_feat,
    num_layers=args.n_layer,
    use_time=args.time,
    agg_method=args.agg_method,
    attn_mode=args.attn_mode,
    seq_len=args.n_degree,
    n_head=args.n_head,
    drop_out=0.1,
)

tgan.load_state_dict(torch.load(args.model_path, map_location=device))
tgan = tgan.to(device)
tgan.eval()
print(f"  Model loaded from {args.model_path}")

# Run predictions on test data
print()
print("Computing surprise scores for test relationships...")
print("(Lower probability = More surprising)")
print()

surprises = []
num_test = len(test_src_l)
num_batches = (num_test + args.batch_size - 1) // args.batch_size

with torch.no_grad():
    for batch_idx in range(num_batches):
        start_idx = batch_idx * args.batch_size
        end_idx = min(start_idx + args.batch_size, num_test)

        batch_src = test_src_l[start_idx:end_idx]
        batch_dst = test_dst_l[start_idx:end_idx]
        batch_ts = test_ts_l[start_idx:end_idx]

        # Get model predictions
        scores = tgan.forward(batch_src, batch_dst, batch_ts, args.n_degree)
        probs = torch.sigmoid(scores).cpu().numpy()

        # Store results
        for i, (src, dst, ts, prob) in enumerate(
            zip(batch_src, batch_dst, batch_ts, probs)
        ):
            surprises.append(
                {
                    "src": src,
                    "dst": dst,
                    "timestamp": ts,
                    "probability": prob,
                    "surprise_score": 1 - prob,  # Higher score = more surprising
                }
            )

        if (batch_idx + 1) % 10 == 0:
            print(f"  Processed {end_idx}/{num_test} edges...")

# Sort by surprise score (lowest probability first)
surprises.sort(key=lambda x: x["probability"])

print()
print("=" * 80)
print(f"TOP {args.top_k} MOST SURPRISING RELATIONSHIPS (ANOMALIES)")
print("=" * 80)
print()
print("These are REAL relationships that the model thinks are unlikely!")
print("→ In trading: These are your signals (unexpected events)")
print()


def get_entity_name(node_id):
    """Get human-readable entity name"""
    if node_id in idx_to_hash:
        entity_hash = idx_to_hash[node_id]
        if entity_hash in entity_info:
            name = entity_info[entity_hash].get("name", entity_hash[:12])
            kind = entity_info[entity_hash].get("kind", "")
            return f"{name} ({kind})" if kind else name
        else:
            # No entity info, just show hash
            return entity_hash[:12]
    return f"Node_{node_id}"


# Display top surprises
for i, surprise in enumerate(surprises[: args.top_k], 1):
    src_name = get_entity_name(surprise["src"])
    dst_name = get_entity_name(surprise["dst"])
    prob = surprise["probability"]
    surprise_score = surprise["surprise_score"]

    print(f"#{i:2d} | Surprise Score: {surprise_score:.3f} | Probability: {prob:.3f}")
    print(f"     {src_name}")
    print(f"       → {dst_name}")
    print(f"     Timestamp: {surprise['timestamp']:.0f}")
    print()

    if i % 10 == 0 and i < args.top_k:
        print("-" * 80)

# Statistics
print()
print("=" * 80)
print("STATISTICS")
print("=" * 80)
all_probs = [s["probability"] for s in surprises]
print(f"Total test relationships: {len(surprises)}")
print("Probability distribution:")
print(f"  Min:  {min(all_probs):.4f} (most surprising)")
print(f"  Q1:   {np.percentile(all_probs, 25):.4f}")
print(f"  Mean: {np.mean(all_probs):.4f}")
print(f"  Q3:   {np.percentile(all_probs, 75):.4f}")
print(f"  Max:  {max(all_probs):.4f} (most expected)")
print()

# Surprise thresholds for trading
print("TRADING SIGNAL THRESHOLDS:")
print(
    f"  Probability < 0.10: {sum(1 for p in all_probs if p < 0.10)} relationships (VERY surprising)"
)
print(
    f"  Probability < 0.20: {sum(1 for p in all_probs if p < 0.20)} relationships (Surprising)"
)
print(
    f"  Probability < 0.30: {sum(1 for p in all_probs if p < 0.30)} relationships (Somewhat surprising)"
)
print(
    f"  Probability > 0.90: {sum(1 for p in all_probs if p > 0.90)} relationships (Very expected)"
)
print()

# Expected vs surprising distribution
print("OPPORTUNITY BREAKDOWN:")
very_surprising = sum(1 for p in all_probs if p < 0.20)
somewhat_surprising = sum(1 for p in all_probs if 0.20 <= p < 0.50)
normal = sum(1 for p in all_probs if 0.50 <= p < 0.80)
expected = sum(1 for p in all_probs if p >= 0.80)

print(
    f"  Very Surprising (p < 0.20):     {very_surprising:5d} ({100 * very_surprising / len(surprises):5.1f}%) ← TRADE THESE"
)
print(
    f"  Somewhat Surprising (0.20-0.50): {somewhat_surprising:5d} ({100 * somewhat_surprising / len(surprises):5.1f}%)"
)
print(
    f"  Normal (0.50-0.80):              {normal:5d} ({100 * normal / len(surprises):5.1f}%)"
)
print(
    f"  Expected (p > 0.80):             {expected:5d} ({100 * expected / len(surprises):5.1f}%)"
)
print()
