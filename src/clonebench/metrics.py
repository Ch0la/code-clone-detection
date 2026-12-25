"""Metrike pretrage i sazetak latencija."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Mapping, Sequence

from .data import CodeRecord, PairLabel


def recall_at_k(
    records: Sequence[CodeRecord],
    retrieved_ids: Mapping[str, Sequence[str]],
    k: int,
) -> float | None:
    """Izracunaj makroprosjek udjela pronadjenih oznacenih klonova po upitu."""
    if k < 1:
        raise ValueError("k must be at least 1")
    grupe: dict[str, set[str]] = defaultdict(set)
    for zapis in records:
        if zapis.clone_group:
            grupe[zapis.clone_group].add(zapis.record_id)

    opozivi: list[float] = []
    for zapis in records:
        if not zapis.clone_group:
            continue
        ocekivani = grupe[zapis.clone_group] - {zapis.record_id}
        if not ocekivani:
            continue
        prvih_k = set(retrieved_ids.get(zapis.record_id, ())[:k])
        opozivi.append(len(ocekivani & prvih_k) / len(ocekivani))
    return statistics.fmean(opozivi) if opozivi else None


def pairwise_recall_at_k(
    records: Sequence[CodeRecord],
    pair_labels: Sequence[PairLabel],
    retrieved_ids: Mapping[str, Sequence[str]],
    k: int,
) -> float | None:
    """Racunaj opoziv oznacenih pozitivnih parova; ostali ostaju nepoznati."""
    if k < 1:
        raise ValueError("k must be at least 1")
    poznati_id = {zapis.record_id for zapis in records}
    ocekivani: dict[str, set[str]] = defaultdict(set)
    for par in pair_labels:
        if par.label != 1:
            continue
        if par.left_id not in poznati_id or par.right_id not in poznati_id:
            raise ValueError("pair label references a record outside the corpus")
        ocekivani[par.left_id].add(par.right_id)
        ocekivani[par.right_id].add(par.left_id)

    opozivi: list[float] = []
    for id_zapisa, ocekivani_id in ocekivani.items():
        prvih_k = set(retrieved_ids.get(id_zapisa, ())[:k])
        opozivi.append(len(ocekivani_id & prvih_k) / len(ocekivani_id))
    return statistics.fmean(opozivi) if opozivi else None


def percentile(values: Sequence[float], percentile_value: float) -> float | None:
    if not values:
        return None
    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile_value must be between 0 and 100")
    sortirani = sorted(values)
    pozicija = (len(sortirani) - 1) * percentile_value / 100
    donji = math.floor(pozicija)
    gornji = math.ceil(pozicija)
    if donji == gornji:
        return sortirani[donji]
    return sortirani[donji] + (sortirani[gornji] - sortirani[donji]) * (pozicija - donji)


def latency_summary(milliseconds: Sequence[float]) -> dict[str, float | None]:
    if not milliseconds:
        return {"median_ms": None, "p95_ms": None}
    return {
        "median_ms": statistics.median(milliseconds),
        "p95_ms": percentile(milliseconds, 95),
    }
