"""Benchmark Qdrant FP32 i INT8 skalarne kvantizacije."""

from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

from .data import CodeRecord, PairLabel
from .metrics import latency_summary, pairwise_recall_at_k, recall_at_k


def _qdrant_client(url: str) -> Any:
    try:
        from qdrant_client import QdrantClient
    except ImportError as error:
        raise RuntimeError(
            "qdrant-client is missing; install the project with "
            "'python -m pip install -e .'."
        ) from error
    return QdrantClient(url=url, timeout=60)


def _point_uuid(record_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"clonebench:{record_id}"))


def _prepare_collection(
    client: Any, name: str, dimension: int, quantized: bool, on_disk: bool | None = None
) -> None:
    from qdrant_client import models

    konfiguracija_vektora = models.VectorParams(
        size=dimension,
        distance=models.Distance.COSINE,
        on_disk=quantized if on_disk is None else on_disk,
    )
    kvantizacija = None
    if quantized:
        kvantizacija = models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                quantile=0.99,
                always_ram=True,
            )
        )
    client.create_collection(
        collection_name=name,
        vectors_config=konfiguracija_vektora,
        quantization_config=kvantizacija,
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1),
    )


def _upsert(
    client: Any, name: str, records: list[CodeRecord], vectors: np.ndarray,
    include_code: bool = False,
) -> None:
    from qdrant_client import models

    for pocetak in range(0, len(records), 128):
        tacke = []
        for zapis, vektor in zip(
            records[pocetak : pocetak + 128], vectors[pocetak : pocetak + 128]
        ):
            sadrzaj = {"record_id": zapis.record_id}
            if zapis.clone_group is not None:
                sadrzaj["clone_group"] = zapis.clone_group
            if include_code:
                sadrzaj["code"] = zapis.code
                sadrzaj["provenance"] = zapis.provenance
            tacke.append(
                models.PointStruct(
                    id=_point_uuid(zapis.record_id),
                    vector=vektor.tolist(),
                    payload=sadrzaj,
                )
            )
        client.upsert(collection_name=name, points=tacke, wait=True)


def _collection_memory(url: str, name: str) -> dict[str, int | None]:
    adresa = f"{url.rstrip('/')}/collections/{quote(name)}/memory"
    with urlopen(adresa, timeout=60) as odgovor:
        telo = odgovor.read()
    izvjestaj = json.loads(telo)
    if "result" in izvjestaj:
        izvjestaj = izvjestaj["result"]

    ukupno = izvjestaj.get("total")
    vektori = izvjestaj.get("vectors")
    if not isinstance(ukupno, dict) or not isinstance(vektori, list):
        raise RuntimeError(f"Unexpected Qdrant memory report for collection {name}")

    def broj_bajtova(component: Any, key: str) -> int:
        vrednost = component.get(key, 0) if isinstance(component, dict) else 0
        if not isinstance(vrednost, int) or isinstance(vrednost, bool):
            raise RuntimeError(f"Invalid {key} value in Qdrant memory report for {name}")
        return vrednost

    rezidentni_bajtovi_vektora = 0
    for vektor in vektori:
        if not isinstance(vektor, dict):
            raise RuntimeError(f"Invalid vector entry in Qdrant memory report for {name}")
        for naziv_komponente in ("storage", "index", "quantized"):
            component = vektor.get(naziv_komponente)
            if component is not None:
                rezidentni_bajtovi_vektora += broj_bajtova(component, "ram_bytes")
                rezidentni_bajtovi_vektora += broj_bajtova(component, "cached_bytes")

    return {
        "collection_ram_bytes": broj_bajtova(ukupno, "ram_bytes"),
        "collection_disk_bytes": broj_bajtova(ukupno, "disk_bytes"),
        "collection_cached_bytes": broj_bajtova(ukupno, "cached_bytes"),
        "vector_component_resident_bytes": rezidentni_bajtovi_vektora,
    }


def _wait_for_index(client: Any, name: str, expected_count: int) -> None:
    rok = time.monotonic() + 120
    while True:
        informacije = client.get_collection(collection_name=name)
        broj_indeksiranih = getattr(informacije, "indexed_vectors_count", None)
        if broj_indeksiranih is None or broj_indeksiranih >= expected_count:
            return
        if time.monotonic() >= rok:
            raise RuntimeError(
                f"Qdrant did not finish indexing {name}: "
                f"{broj_indeksiranih}/{expected_count} vectors indexed"
            )
        time.sleep(0.25)


def _search(
    client: Any,
    collection_name: str,
    record: CodeRecord,
    vector: np.ndarray,
    k: int,
) -> tuple[list[str], float]:
    from qdrant_client import models

    id_upita = _point_uuid(record.record_id)
    vrijeme_pocetka = time.perf_counter()
    odgovor = client.query_points(
        collection_name=collection_name,
        query=vector.tolist(),
        query_filter=models.Filter(
            must_not=[models.HasIdCondition(has_id=[id_upita])]
        ),
        limit=k,
        with_payload=["record_id"],
    )
    trajanje_ms = (time.perf_counter() - vrijeme_pocetka) * 1000
    return (
        [
            tacka.payload["record_id"]
            for tacka in odgovor.points
            if tacka.payload and tacka.payload.get("record_id")
        ],
        trajanje_ms,
    )


def _benchmark_one_pair(
    client: Any,
    qdrant_url: str,
    collection_names: dict[str, str],
    records: list[CodeRecord],
    vectors: np.ndarray,
    k: int,
    pair_labels: list[PairLabel] | None = None,
) -> dict[str, dict[str, Any]]:
    rezultati: dict[str, dict[str, Any]] = {}
    pronadjeni_zapisi: dict[str, dict[str, list[str]]] = {
        oznaka: defaultdict(list) for oznaka in collection_names
    }
    latencije: dict[str, list[float]] = {oznaka: [] for oznaka in collection_names}

    for oznaka, naziv in collection_names.items():
        for indeks in range(min(5, len(records))):
            _search(client, naziv, records[indeks], vectors[indeks], k)

    for indeks, zapis in enumerate(records):
        oznake = list(collection_names)
        pomeraj = indeks % len(oznake)
        redosled = oznake[pomeraj:] + oznake[:pomeraj]
        for oznaka in redosled:
            pronadjeni, trajanje_ms = _search(
                client, collection_names[oznaka], zapis, vectors[indeks], k
            )
            pronadjeni_zapisi[oznaka][zapis.record_id] = pronadjeni
            latencije[oznaka].append(trajanje_ms)

    for oznaka, naziv in collection_names.items():
        memorija = _collection_memory(qdrant_url, naziv)
        opoziv = (
            pairwise_recall_at_k(records, pair_labels, pronadjeni_zapisi[oznaka], k)
            if pair_labels is not None
            else recall_at_k(records, pronadjeni_zapisi[oznaka], k)
        )
        rezultati[oznaka] = {
            "recall_at_k": opoziv,
            **latency_summary(latencije[oznaka]),
            **memorija,
        }
    return rezultati


def run_benchmark(
    records: list[CodeRecord],
    vectors: np.ndarray,
    model_name: str,
    k: int = 10,
    url: str = "http://localhost:6333",
    normalize_identifiers: bool = False,
    pair_labels: list[PairLabel] | None = None,
    include_fp32_disk: bool = False,
) -> dict[str, Any]:
    if len(records) != len(vectors):
        raise ValueError("record and vector counts do not match")
    if not records:
        raise ValueError("dataset contains no records")
    if len(records) < 2:
        raise ValueError("at least two records are required for retrieval")
    if k < 1:
        raise ValueError("k must be at least 1")

    klijent = _qdrant_client(url)
    sufiks = uuid.uuid4().hex[:10]
    nazivi = {"fp32": f"clonebench_{sufiks}_fp32", "int8": f"clonebench_{sufiks}_int8"}
    kreirane: list[str] = []
    try:
        dimenzija = int(vectors.shape[1])
        _prepare_collection(klijent, nazivi["fp32"], dimenzija, quantized=False)
        kreirane.append(nazivi["fp32"])
        _prepare_collection(klijent, nazivi["int8"], dimenzija, quantized=True)
        kreirane.append(nazivi["int8"])
        if include_fp32_disk:
            nazivi["fp32_disk"] = f"clonebench_{sufiks}_fp32_disk"
            _prepare_collection(klijent, nazivi["fp32_disk"], dimenzija, quantized=False, on_disk=True)
            kreirane.append(nazivi["fp32_disk"])
        for naziv in nazivi.values():
            _upsert(klijent, naziv, records, vectors)
        for naziv in nazivi.values():
            _wait_for_index(klijent, naziv, len(records))

        rezultat = _benchmark_one_pair(
            client=klijent,
            qdrant_url=url,
            collection_names=nazivi,
            records=records,
            vectors=vectors,
            k=min(k, len(records) - 1),
            pair_labels=pair_labels,
        )
        bajtovi_fp32_vektora = int(vectors.shape[0] * vectors.shape[1] * 4)
        bajtovi_int8_vektora = int(vectors.shape[0] * vectors.shape[1])
        fp32_podaci = rezultat["fp32"]
        int8_podaci = rezultat["int8"]
        fp32_ram = fp32_podaci["vector_component_resident_bytes"]
        int8_ram = int8_podaci["vector_component_resident_bytes"]
        fp32_medijana = fp32_podaci["median_ms"]
        int8_medijana = int8_podaci["median_ms"]
        poredjenje = {
            "vector_component_resident_bytes_change_percent": (
                (int8_ram - fp32_ram) / fp32_ram * 100
                if fp32_ram and int8_ram is not None
                else None
            ),
            "qdrant_collection_ram_reduction_percent": (
                (
                    fp32_podaci["collection_ram_bytes"]
                    - int8_podaci["collection_ram_bytes"]
                )
                / fp32_podaci["collection_ram_bytes"]
                * 100
                if fp32_podaci["collection_ram_bytes"]
                else None
            ),
            "recall_at_k_delta": (
                int8_podaci["recall_at_k"] - fp32_podaci["recall_at_k"]
                if int8_podaci["recall_at_k"] is not None
                and fp32_podaci["recall_at_k"] is not None
                else None
            ),
            "median_latency_change_percent": (
                (int8_medijana - fp32_medijana) / fp32_medijana * 100
                if fp32_medijana
                else None
            ),
            "estimated_vector_payload_reduction_percent": (
                (bajtovi_fp32_vektora - bajtovi_int8_vektora)
                / bajtovi_fp32_vektora
                * 100
            ),
        }
        return {
            "model": model_name,
            "qdrant_url": url,
            "records": len(records),
            "embedding_dimension": dimenzija,
            "k": min(k, len(records) - 1),
            "identifier_normalization": normalize_identifiers,
            "vector_payload_estimate_bytes": {
                "fp32": bajtovi_fp32_vektora,
                "int8": bajtovi_int8_vektora,
            },
            "configurations": rezultat,
            "evaluation": (
                {
                    "type": "explicit_pair_labels",
                    "total_pair_labels": len(pair_labels),
                    "positive_pair_labels": sum(par.label == 1 for par in pair_labels),
                    "negative_pair_labels": sum(par.label == 0 for par in pair_labels),
                    "positive_pairs_only_in_recall": True,
                    "unlabeled_pairs_are_unknown": True,
                }
                if pair_labels is not None
                else {"type": "clone_group"}
            ),
            "comparison": poredjenje,
            "notes": [
                "FP32 vectors are stored in RAM; INT8 uses scalar quantization "
                "with original vectors on disk and quantized vectors always in RAM.",
                "Qdrant collection RAM/disk values are server-reported estimates, "
                "not whole-process RSS.",
                "Query latency includes local HTTP/client overhead.",
                *(
                    ["FP32-disk stores unquantized original vectors on disk."]
                    if include_fp32_disk else []
                ),
            ],
        }
    finally:
        try:
            for naziv in kreirane:
                klijent.delete_collection(collection_name=naziv)
        finally:
            klijent.close()


def save_result(result: dict[str, Any], output: str | Path) -> None:
    odrediste = Path(output)
    odrediste.parent.mkdir(parents=True, exist_ok=True)
    odrediste.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
