"""Compare saved evaluation vectors in temporary Qdrant collections."""

import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from clonebench.benchmark import _point_uuid, _prepare_collection, _upsert, _wait_for_index
from clonebench.data import CodeRecord
from evaluate_similarity import build


def main(directory):
    _, ids, codes, pairs, _, user_index, _ = build()
    all_ids = ids + [f"evaluation:{i}" for i in range(len(ids), len(codes))]
    records = [CodeRecord(key, None, "pass", {}) for key in all_ids]
    offsets = {key: i for i, key in enumerate(all_ids)}
    client = QdrantClient(url="http://localhost:6333", timeout=60)
    try:
        for model in ("baseline", "candidate"):
            vectors = np.load(directory / (model + "-evaluation-vectors.npy"), allow_pickle=False)
            if vectors.ndim != 2 or vectors.shape[0] != len(records) or not np.isfinite(vectors).all():
                raise ValueError(f"invalid {model} vectors")
            for kind in ("fp32", "int8"):
                collection = "clonebench_eval_" + uuid.uuid4().hex
                created = False
                try:
                    _prepare_collection(client, collection, vectors.shape[1], quantized=kind == "int8")
                    created = True
                    _upsert(client, collection, records, vectors)
                    _wait_for_index(client, collection, len(records))
                    info = client.get_collection(collection)
                    print("index", model, kind, "indexed", info.indexed_vectors_count, "points", info.points_count)
                    for split in ("dev", "test"):
                        positives = defaultdict(set)
                        for pair in pairs:
                            if pair["split"] == split and pair["label"] == "1":
                                a, b = pair["left_id"], pair["right_id"]
                                positives[a].add(b)
                                positives[b].add(a)
                        recalls, reciprocal, latencies = [], [], []
                        for record_id, relevant in positives.items():
                            start = time.perf_counter()
                            result = client.query_points(
                                collection_name=collection, query=vectors[offsets[record_id]].tolist(),
                                query_filter=models.Filter(must_not=[models.HasIdCondition(has_id=[_point_uuid(record_id)])]),
                                limit=10, with_payload=["record_id"],
                            )
                            latencies.append((time.perf_counter() - start) * 1000)
                            found = [point.payload["record_id"] for point in result.points]
                            recalls.append(len(set(found) & relevant) / len(relevant))
                            ranks = [rank for rank, match in enumerate(found, 1) if match in relevant]
                            reciprocal.append(1 / min(ranks) if ranks else 0)
                        print(model, kind, split, "queries", len(recalls), "Recall@10", round(float(np.mean(recalls)), 4),
                              "MRR@10", round(float(np.mean(reciprocal)), 4),
                              "median_ms", round(float(np.median(latencies)), 2), flush=True)
                    target = _point_uuid(all_ids[user_index + 1])
                    result = client.query_points(
                        collection_name=collection, query=vectors[user_index].tolist(),
                        query_filter=models.Filter(must=[models.HasIdCondition(has_id=[target])]), limit=1,
                    )
                    print(model, kind, "user_pair_qdrant_score", result.points[0].score, flush=True)
                finally:
                    if created:
                        client.delete_collection(collection)
    finally:
        client.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python experiments/compare_qdrant_models.py OUTPUT_DIR")
    main(Path(sys.argv[1]))
