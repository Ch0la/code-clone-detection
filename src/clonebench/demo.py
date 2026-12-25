"""Logika demonstracije, nezavisna od grafickog interfejsa."""

from __future__ import annotations

import ast
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .benchmark import _point_uuid, _prepare_collection, _qdrant_client, _upsert, _wait_for_index
from .data import CodeRecord, rename_identifiers

MODEL = "microsoft/codebert-base"
PODACI = Path("data/mixed-corpus.jsonl")
PAROVI = Path("data/mixed-pairs.csv")
VEKTORI = Path("data/mixed-corpus.embeddings.npy")
META = Path("data/mixed-corpus.embeddings.meta.json")
KOLEKCIJE = {"fp32": "clonebench_demo_fp32", "int8": "clonebench_demo_int8"}


def potpis(zapisi: list[CodeRecord], model: str = MODEL) -> dict[str, Any]:
    sadrzaj = json.dumps(
        [[z.record_id, z.code, z.clone_group, z.provenance] for z in zapisi],
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return {
        "model": model,
        "record_ids": [z.record_id for z in zapisi],
        "corpus_sha256": hashlib.sha256(sadrzaj).hexdigest(),
    }


def ucitaj_kes(zapisi: list[CodeRecord], model: str = MODEL,
                vektori: Path = VEKTORI, meta: Path = META) -> np.ndarray:
    try:
        podaci = json.loads(meta.read_text(encoding="utf-8"))
        ocekivano = potpis(zapisi, model)
        if any(podaci.get(k) != v for k, v in ocekivano.items()):
            raise ValueError("Korpus ili model se razlikuje od kesa")
        if hashlib.sha256(vektori.read_bytes()).hexdigest() != podaci.get("vectors_sha256"):
            raise ValueError("Kontrolni zbir vektora nije ispravan")
        niz = np.load(vektori, allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError) as greska:
        raise ValueError(f"Kes embeddinga nedostaje ili nije ispravan: {greska}") from greska
    if niz.ndim != 2 or niz.shape[0] != len(zapisi) or niz.shape[1] == 0:
        raise ValueError("Dimenzije kesa ne odgovaraju korpusu")
    if niz.dtype != np.float32 or not np.isfinite(niz).all():
        raise ValueError("Kes mora sadrzati konacne FP32 vektore")
    return niz


def sacuvaj_kes(zapisi: list[CodeRecord], niz: np.ndarray, model: str = MODEL,
                vektori: Path = VEKTORI, meta: Path = META) -> None:
    if niz.ndim != 2 or niz.shape[0] != len(zapisi) or niz.dtype != np.float32 or not np.isfinite(niz).all():
        raise ValueError("Neispravni vektori za kes")
    vektori.parent.mkdir(parents=True, exist_ok=True)
    privremeni = vektori.with_suffix(".tmp")
    with privremeni.open("wb") as izlaz:
        np.save(izlaz, niz, allow_pickle=False)
    podaci = potpis(zapisi, model)
    podaci["vectors_sha256"] = hashlib.sha256(privremeni.read_bytes()).hexdigest()
    privremeni.replace(vektori)
    meta.write_text(json.dumps(podaci, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def pripremi_kolekcije(klijent: Any, zapisi: list[CodeRecord], niz: np.ndarray,
                       model: str = MODEL) -> None:
    if not zapisi or niz.ndim != 2 or len(zapisi) != len(niz):
        raise ValueError("Korpus i vektori nisu uskladjeni")
    oznaka = potpis(zapisi, model)["corpus_sha256"]
    oznaka = hashlib.sha256((model + oznaka + hashlib.sha256(niz.tobytes()).hexdigest()).encode()).hexdigest()
    for vrsta, ime in KOLEKCIJE.items():
        if klijent.collection_exists(ime):
            info = klijent.get_collection(ime)
            tacke = klijent.retrieve(ime, ids=[_point_uuid(zapisi[0].record_id)], with_payload=True)
            if (info.points_count == len(zapisi) and tacke and tacke[0].payload
                    and tacke[0].payload.get("demo_signature") == oznaka):
                continue
            klijent.delete_collection(ime)
        _prepare_collection(klijent, ime, niz.shape[1], quantized=vrsta == "int8")
        _upsert(klijent, ime, zapisi, niz, include_code=True)
        klijent.set_payload(ime, payload={"demo_signature": oznaka},
                            points=[_point_uuid(z.record_id) for z in zapisi], wait=True)
        _wait_for_index(klijent, ime, len(zapisi))


def indeksiraj(zapisi: list[CodeRecord], url: str, model: str = MODEL) -> None:
    if not zapisi:
        raise ValueError("Korpus je prazan")
    klijent = _qdrant_client(url)
    try:
        klijent.get_collections()
        try:
            niz = ucitaj_kes(zapisi, model)
            print("Koristi se provjereni kes embeddinga.", flush=True)
        except ValueError as greska:
            print(f"{greska}. Kreiraju se embeddingi; prvi put moze potrajati.", flush=True)
            from .embeddings import CodeBertEmbedder
            enkoder = CodeBertEmbedder(model)
            delovi = []
            for pocetak in range(0, len(zapisi), 64):
                delovi.append(enkoder.encode([z.code for z in zapisi[pocetak:pocetak + 64]]))
                print(f"Obradjeno {min(pocetak + 64, len(zapisi))}/{len(zapisi)} zapisa.", flush=True)
            niz = np.concatenate(delovi, axis=0)
            sacuvaj_kes(zapisi, niz, model)
        pripremi_kolekcije(klijent, zapisi, niz, model)
    finally:
        klijent.close()


def pretrazi(klijent: Any, vektor: np.ndarray, k: int = 10) -> dict[str, Any]:
    if k < 1:
        raise ValueError("Broj rezultata mora biti pozitivan")
    odgovor: dict[str, Any] = {}
    for vrsta, ime in KOLEKCIJE.items():
        pocetak = time.perf_counter()
        tacke = klijent.query_points(collection_name=ime, query=vektor.tolist(),
                                      limit=k, with_payload=True).points
        trajanje = (time.perf_counter() - pocetak) * 1000
        kandidati = []
        for tacka in tacke:
            podaci = tacka.payload or {}
            if not podaci.get("record_id") or "code" not in podaci:
                raise ValueError("Demo kolekcija nema potrebne podatke; pokrenite index")
            kandidati.append({"record_id": podaci["record_id"], "score": tacka.score,
                              "code": podaci["code"], "provenance": podaci.get("provenance", {}),
                              "clone_group": podaci.get("clone_group")})
        odgovor[vrsta] = {"results": kandidati, "latency_ms": trajanje}
    prvi = {x["record_id"] for x in odgovor["fp32"]["results"]}
    drugi = {x["record_id"] for x in odgovor["int8"]["results"]}
    odgovor["overlap"] = len(prvi & drugi)
    return odgovor


def preimenovana_varijanta(kod: str) -> str:
    try:
        return rename_identifiers(kod, variant=123)
    except SyntaxError as greska:
        raise ValueError(f"Python kod nije sintaksicki ispravan: {greska}") from greska


def rang_originala(rezultat: dict[str, Any], identifikator: str, vrsta: str) -> int | None:
    for rang, kandidat in enumerate(rezultat[vrsta]["results"], start=1):
        if kandidat["record_id"] == identifikator:
            return rang
    return None


def provjeri_kod(kod: str) -> None:
    if not kod.strip():
        raise ValueError("Unesite Python kod.")
    try:
        ast.parse(kod)
    except SyntaxError as greska:
        raise ValueError(f"Python kod nije sintaksicki ispravan: {greska}") from greska


def formatiraj_rezultat(podaci: dict[str, Any]) -> str:
    redovi = [f"Model: {podaci['model']} | Zapisa: {podaci['records']} | K: {podaci['k']}"]
    for naziv, vrednosti in podaci["configurations"].items():
        opoziv = vrednosti["recall_at_k"]
        tekst = "N/A" if opoziv is None else f"{opoziv:.4f}"
        redovi.append(f"{naziv.upper()}: Recall@{podaci['k']} {tekst} | medijana "
                      f"{vrednosti['median_ms']:.2f} ms | p95 {vrednosti['p95_ms']:.2f} ms\n"
                      f"  Qdrant heap {vrednosti['collection_ram_bytes']:,} B | "
                      f"cache {vrednosti['collection_cached_bytes']:,} B")
    procena = podaci.get("comparison", {}).get("estimated_vector_payload_reduction_percent")
    if procena is not None:
        redovi.append(f"Procijenjeno smanjenje samih vektora: {procena:.1f}%")
    redovi.append("\nNapomena: FP32 je u RAM-u, a INT8 originali su na disku; "
                  "poredjenje ne izoluje samo kvantizaciju. Qdrant /memory su procjene "
                  "heap/cache memorije, ne ukupni RSS procesa. Rezultati su kandidati "
                  "za slicnost, ne dokaz plagijata. Korpus MBPP + Kaggle je studentskog "
                  "stila, ne autentican skup studentskih predaja.")
    return "\n".join(redovi)
