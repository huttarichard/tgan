"""
Build entity mapping from Knowledge Graph

Downloads all entities from KG and creates mapping file:
- hash → entity info (name, kind, description)
- Used by surprise detector and other analysis tools
"""

import json
import argparse
import kgclient
from kgclient import kg

parser = argparse.ArgumentParser("Build entity mapping from KG")
parser.add_argument(
    "-o",
    "--output",
    type=str,
    default="kg_entity_mapping.json",
    help="output file name",
)
parser.add_argument(
    "--limit", type=int, default=None, help="limit number of entities (for testing)"
)

args = parser.parse_args()

print("=" * 80)
print("BUILDING ENTITY MAPPING FROM KNOWLEDGE GRAPH")
print("=" * 80)
print()

# Connect to KG
print("Connecting to knowledge graph...")
cli = kgclient.Client()

# Download all entities
entity_map = {}
entity_count = 0

print("Streaming entities from KG...")
print("(This may take a while depending on KG size)")
print()

for idx, result in enumerate(kg.stream_all(cli, vector=False)):
    # Only process entities, skip relationships
    if isinstance(result, kg.KGEntity):
        entity_hash = result.hash

        # Store entity information
        entity_map[entity_hash] = {
            "hash": entity_hash,
            "name": result.name,
            "kind": result.kind,
            "description": result.description,
            "sources": result.sources,
            "first_seen_at": result.first_seen_at,
            "last_seen_at": result.last_seen_at,
        }

        entity_count += 1

        # Progress update
        if entity_count % 10000 == 0:
            print(f"  Processed {entity_count} entities...")

        # Limit for testing
        if args.limit and entity_count >= args.limit:
            print(f"  Reached limit of {args.limit} entities")
            break

print()
print(f"Downloaded {entity_count} entities")

# Save to file - just the hash→info map
output_path = f"./processed/{args.output}"
print(f"Saving to {output_path}...")

with open(output_path, "w") as f:
    json.dump(entity_map, f, indent=2)

print(f"Saved {entity_count} entities")
print()
