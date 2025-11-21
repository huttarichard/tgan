import json
import numpy as np
import pandas as pd
import kgclient
from kgclient import kg


# No need for manual parsing functions anymore!
# The KGEntity and KGRelationship objects now have:
# - .np_vector property (returns numpy array)
# - .effective_at_tm property (returns unix timestamp)


def build_kg_dataset(output_name="kg", vector=True):
    """
    Build dataset from knowledge graph similar to wiki dataset format

    Args:
        output_name: prefix for output files
        vector: whether to request vector embeddings from API
    """
    print("Connecting to knowledge graph...")
    cli = kgclient.Client()

    # Storage for entities and relationships
    entities = {}  # hash -> KGEntity object
    relationships = []  # list of KGRelationship objects

    print("Streaming entities and relationships...")
    for idx, result in enumerate(kg.stream_all(cli, vector=vector)):
        # for idx, result in enumerate(kg.stream_query(cli, q="apple iphone 15", vector=vector)):
        if idx % 10000 == 0:
            print(f"Processed {idx} items...")

        if isinstance(result, kg.KGEntity):
            entities[result.hash] = result
        if isinstance(result, kg.KGRelationship):
            relationships.append(result)

    print(
        f"\nCollected {len(entities)} entities and {len(relationships)} relationships"
    )

    if len(relationships) == 0:
        print("No relationships found! Cannot build edge dataset.")
        return

    # Create hash to index mapping - ORDERED BY FIRST APPEARANCE TIME
    # Sort entities by first_seen_at (oldest first)
    sorted_hashes = sorted(entities.keys(), key=lambda h: entities[h].first_seen_at_tm)
    hash_to_idx = {h: idx + 1 for idx, h in enumerate(sorted_hashes)}  # Start from 1
    print(f"Created temporal mapping for {len(hash_to_idx)} unique entities")

    # Get the earliest entity appearance time as the epoch (time 0)
    first_entity_time = entities[sorted_hashes[0]].first_seen_at_tm
    print(
        f"Epoch (time 0): {entities[sorted_hashes[0]].first_seen_at} (first entity appearance)"
    )

    # Collect all unique relationship types
    rel_types = sorted(set(rel.relationship for rel in relationships))
    rel_type_to_idx = {rt: idx for idx, rt in enumerate(rel_types)}
    print(f"Found {len(rel_types)} unique relationship types: {rel_types}...")

    # Build edge list
    u_list, i_list, ts_list, idx_list = [], [], [], []
    edge_feat_list = []
    edge_idx = 1  # Start from 1

    print("Building edge list...")
    for rel in relationships:
        head_hash = rel.head_hash
        tail_hash = rel.tail_hash

        # Skip if entities don't exist
        if head_hash not in hash_to_idx or tail_hash not in hash_to_idx:
            continue

        u = hash_to_idx[head_hash]
        i = hash_to_idx[tail_hash]
        # Time relative to first entity appearance (epoch)
        ts = rel.effective_at_tm - first_entity_time

        u_list.append(u)
        i_list.append(i)
        ts_list.append(ts)
        idx_list.append(edge_idx)

        # Get edge embedding vector
        edge_vec = rel.np_vector
        assert edge_vec is not None, f"Edge {edge_idx} has no vector"

        # Create one-hot encoding for relationship type
        rel_type_onehot = np.zeros(len(rel_types), dtype=np.float32)
        rel_type_idx = rel_type_to_idx[rel.relationship]
        rel_type_onehot[rel_type_idx] = 1.0

        # Concatenate one-hot encoding with embedding vector
        edge_feat = np.concatenate([rel_type_onehot, edge_vec])
        edge_feat_list.append(edge_feat)
        edge_idx += 1

    print(f"Built edge list with {len(u_list)} edges")
    print(f"Time range: {min(ts_list):.2f} - {max(ts_list):.2f} seconds")

    # Create DataFrame
    df = pd.DataFrame({"u": u_list, "i": i_list, "ts": ts_list, "idx": idx_list})

    # Sort by timestamp
    df = df.sort_values("ts").reset_index(drop=True)

    # Create edge features array (with one-hot + embedding)
    edge_feat = np.array(edge_feat_list)
    print(f"Edge features shape: {edge_feat.shape}")
    print(
        f"  - Relationship one-hot dim: {len(rel_types)}, Embedding dim: {edge_feat.shape[1] - len(rel_types)}"
    )

    # Add zero vector for null edge (index 0)
    empty_edge = np.zeros((1, edge_feat.shape[1]), dtype=np.float32)
    edge_feat = np.vstack([empty_edge, edge_feat])

    # Create node features array
    num_nodes = len(hash_to_idx) + 1  # +1 for index 0 (null node)
    node_feat_list = []

    # Get node embedding dimension from first entity
    first_entity = entities[sorted_hashes[0]]
    node_embedding_dim = len(first_entity.np_vector)

    # Add zero vector for null node (index 0)
    node_feat_list.append(np.zeros(node_embedding_dim, dtype=np.float32))

    # Add entity vectors in temporal order
    for entity_hash in sorted_hashes:
        entity = entities[entity_hash]
        node_feat = entity.np_vector
        assert node_feat is not None, f"Entity {entity.name} has no vector"
        node_feat_list.append(node_feat)

    node_feat = np.array(node_feat_list)
    print(f"Node features shape: {node_feat.shape}")

    # Save outputs
    OUT_DF = f"./processed/ml_{output_name}.csv"
    OUT_FEAT = f"./processed/ml_{output_name}.npy"
    OUT_NODE_FEAT = f"./processed/ml_{output_name}_node.npy"
    OUT_MAPPING = f"./processed/ml_{output_name}_mapping.json"

    print("\nSaving to:")
    print(f"  DataFrame: {OUT_DF}")
    print(f"  Edge features: {OUT_FEAT}")
    print(f"  Node features: {OUT_NODE_FEAT}")
    print(f"  Node mapping: {OUT_MAPPING}")

    df.to_csv(OUT_DF, index=False)
    np.save(OUT_FEAT, edge_feat)
    np.save(OUT_NODE_FEAT, node_feat)

    # Save hash to index mapping for reference (idx -> hash)
    idx_to_hash = {idx: h for h, idx in hash_to_idx.items()}
    # Also include entity metadata
    mapping_data = {
        "idx_to_hash": idx_to_hash,
        "hash_to_idx": hash_to_idx,
        "first_entity_time": first_entity_time,
    }
    with open(OUT_MAPPING, "w") as f:
        json.dump(mapping_data, f, indent=2)

    print("\nDataset statistics:")
    print(f"  Nodes: {num_nodes}")
    print(f"  Edges: {len(df)}")
    print(f"  Node feature dim: {node_feat.shape[1]}")
    print(f"  Edge feature dim: {edge_feat.shape[1]}")
    print(f"  Time range: {df.ts.min():.2f} - {df.ts.max():.2f}")
    print(f"  Unique source nodes: {df.u.nunique()}")
    print(f"  Unique target nodes: {df.i.nunique()}")


if __name__ == "__main__":
    build_kg_dataset(output_name="kg", vector=True)
