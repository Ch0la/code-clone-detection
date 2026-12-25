"""Ponovljiva priprema mjesovitog korpusa iz vanjskih izvora."""

from __future__ import annotations

import ast
import csv
import io
import json
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from .data import CodeRecord, PairLabel, write_jsonl

MBPP_LIMIT_DEFAULT = 650
MBPP_SOURCE_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/"
    "f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/mbpp.jsonl"
)
MBPP_PROJECT_URL = "https://github.com/google-research/google-research/tree/master/mbpp"
MBPP_LICENSE = "CC-BY-4.0"
KAGGLE_ARCHIVE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "ehsankhani/student-code-similarity-and-plagiarism-labels"
    "?datasetVersionNumber=1"
)
KAGGLE_SOURCE_URL = (
    "https://www.kaggle.com/datasets/"
    "ehsankhani/student-code-similarity-and-plagiarism-labels"
)
KAGGLE_MIRROR_URL = "https://github.com/ehsankhani/cheating_detector"
KAGGLE_LICENSE = "MIT"


def _download(url: str, timeout: int = 60) -> bytes:
    zahtjev = urllib.request.Request(
        url,
        headers={"User-Agent": "code-clone-detection/0.1 dataset-preparation"},
    )
    with urllib.request.urlopen(zahtjev, timeout=timeout) as odgovor:
        return odgovor.read()


def _mbpp_records(payload: bytes, limit: int) -> list[CodeRecord]:
    if limit < 1:
        raise ValueError("MBPP record limit must be at least 1")
    try:
        zadaci = [json.loads(linija) for linija in payload.decode("utf-8").splitlines() if linija.strip()]
        zadaci.sort(key=lambda task: int(task["task_id"]))
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid MBPP source data: {error}") from error
    if limit > len(zadaci):
        raise ValueError(f"requested {limit} MBPP records, but source has {len(zadaci)}")

    zapisi: list[CodeRecord] = []
    for task in zadaci[:limit]:
        id_zadatka = str(task["task_id"])
        kod = task.get("code")
        if not isinstance(kod, str) or not kod.strip():
            raise ValueError(f"MBPP task {id_zadatka} has no Python solution")
        ast.parse(kod)
        zapisi.append(
            CodeRecord(
                record_id=f"mbpp:{id_zadatka}",
                clone_group=None,
                code=kod,
                provenance={
                    "dataset": "Mostly Basic Python Problems (MBPP)",
                    "source_type": "crowdsourced_problem_solution",
                    "source": MBPP_PROJECT_URL,
                    "source_revision": "f82046ba5aabbbb427dbfd38a254d26bff08b533",
                    "license": MBPP_LICENSE,
                    "attribution": "Google Research; Austin et al. (2021)",
                    "task_id": id_zadatka,
                },
            )
        )
    return zapisi


def _clanovi_arhive(
    archive: zipfile.ZipFile,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    kod_po_datoteci: dict[str, str] = {}
    csv_datoteke: list[str] = []
    for clan in archive.infolist():
        if clan.is_dir():
            continue
        ime_datoteke = PurePosixPath(clan.filename).name
        if ime_datoteke.lower().endswith(".py"):
            if ime_datoteke in kod_po_datoteci:
                raise ValueError(f"duplicate Python filename in Kaggle archive: {ime_datoteke}")
            try:
                kod_po_datoteci[ime_datoteke] = archive.read(clan).decode("utf-8-sig")
            except UnicodeDecodeError as error:
                raise ValueError(f"Python file is not UTF-8: {ime_datoteke}") from error
        elif ime_datoteke.lower() == "cheating_dataset.csv":
            csv_datoteke.append(clan.filename)
    if len(csv_datoteke) != 1:
        raise ValueError("Kaggle archive must contain exactly one cheating_dataset.csv")

    redovi_parova = list(
        csv.DictReader(
            io.TextIOWrapper(
                io.BytesIO(archive.read(csv_datoteke[0])),
                encoding="utf-8-sig",
                newline="",
            )
        )
    )
    return kod_po_datoteci, redovi_parova


def _kaggle_records_and_pairs(
    payload: bytes,
) -> tuple[list[CodeRecord], list[PairLabel], dict[str, int]]:
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as arhiva:
            kod_po_datoteci, redovi = _clanovi_arhive(arhiva)
    except (zipfile.BadZipFile, StopIteration) as error:
        raise ValueError(f"invalid Kaggle dataset archive: {error}") from error

    prazne_datoteke = {
        ime_datoteke for ime_datoteke, kod in kod_po_datoteci.items() if not kod.strip()
    }
    zapisi: list[CodeRecord] = []
    for ime_datoteke, kod in sorted(
        kod_po_datoteci.items(), key=lambda item: int(Path(item[0]).stem.replace("submission", ""))
    ):
        if ime_datoteke in prazne_datoteke:
            continue
        try:
            ast.parse(kod)
        except SyntaxError as error:
            raise ValueError(f"invalid Python in Kaggle source file {ime_datoteke}: {error}") from error
        zapisi.append(
            CodeRecord(
                record_id=f"kaggle:{ime_datoteke}",
                clone_group=None,
                code=kod,
                provenance={
                    "dataset": "Student Code Similarity & Plagiarism Labels",
                    "source_type": "curated_simulated_student_style",
                    "source": KAGGLE_SOURCE_URL,
                    "mirror": KAGGLE_MIRROR_URL,
                    "license": KAGGLE_LICENSE,
                    "attribution": "Ehsan Khani",
                    "source_file": ime_datoteke,
                },
            )
        )

    identifikatori_zapisa = {zapis.record_id for zapis in zapisi}
    parovi: dict[tuple[str, str], PairLabel] = {}
    izostavljeni_parovi: dict[tuple[str, str], int] = {}
    for broj_linije, red in enumerate(redovi, start=2):
        leva_datoteka = (red.get("File_1") or "").strip()
        desna_datoteka = (red.get("File_2") or "").strip()
        oznaka = (red.get("Label") or "").strip()
        if leva_datoteka not in kod_po_datoteci or desna_datoteka not in kod_po_datoteci:
            raise ValueError(f"Kaggle pair references a missing submission at row {broj_linije}")
        if leva_datoteka == desna_datoteka or oznaka not in {"0", "1"}:
            raise ValueError(f"invalid Kaggle pair label at row {broj_linije}")
        levi_id, desni_id = sorted((f"kaggle:{leva_datoteka}", f"kaggle:{desna_datoteka}"))
        if leva_datoteka in prazne_datoteke or desna_datoteka in prazne_datoteke:
            prethodna_oznaka = izostavljeni_parovi.get((levi_id, desni_id))
            if prethodna_oznaka is not None and prethodna_oznaka != int(oznaka):
                raise ValueError(
                    f"conflicting Kaggle labels for pair {levi_id} / {desni_id}"
                )
            izostavljeni_parovi[(levi_id, desni_id)] = int(oznaka)
            continue
        if levi_id not in identifikatori_zapisa or desni_id not in identifikatori_zapisa:
            raise ValueError(f"invalid Kaggle record reference at row {broj_linije}")
        par = PairLabel(
            left_id=levi_id,
            right_id=desni_id,
            label=int(oznaka),
            source=KAGGLE_SOURCE_URL,
            license=KAGGLE_LICENSE,
        )
        prethodni = parovi.get((levi_id, desni_id))
        if prethodni is not None and prethodni.label != par.label:
            raise ValueError(
                f"conflicting Kaggle labels for pair {levi_id} / {desni_id}"
            )
        parovi[(levi_id, desni_id)] = par

    koristeni_id = {
        id_zapisa
        for par in parovi.values()
        for id_zapisa in (par.left_id, par.right_id)
    }
    if koristeni_id != identifikatori_zapisa:
        raise ValueError("Kaggle archive contains submissions without pair labels")
    return zapisi, list(parovi.values()), {
        "empty_records": len(prazne_datoteke),
        "empty_related_pairs": len(izostavljeni_parovi),
    }


def write_pair_labels(pairs: list[PairLabel], path: str | Path) -> None:
    odrediste = Path(path)
    odrediste.parent.mkdir(parents=True, exist_ok=True)
    with odrediste.open("w", encoding="utf-8", newline="") as datoteka:
        pisac = csv.DictWriter(
            datoteka,
            fieldnames=["left_id", "right_id", "label", "source", "license"],
        )
        pisac.writeheader()
        for par in pairs:
            pisac.writerow(
                {
                    "left_id": par.left_id,
                    "right_id": par.right_id,
                    "label": par.label,
                    "source": par.source,
                    "license": par.license,
                }
            )


def prepare_mixed_corpus(
    output: str | Path,
    pairs_output: str | Path,
    mbpp_count: int = MBPP_LIMIT_DEFAULT,
    mbpp_url: str = MBPP_SOURCE_URL,
    kaggle_url: str = KAGGLE_ARCHIVE_URL,
) -> dict[str, Any]:
    mbpp_sadrzaj = _download(mbpp_url)
    kaggle_sadrzaj = _download(kaggle_url)
    mbpp_zapisi = _mbpp_records(mbpp_sadrzaj, mbpp_count)
    kaggle_zapisi, parovi, izostavljeni = _kaggle_records_and_pairs(kaggle_sadrzaj)
    zapisi = mbpp_zapisi + kaggle_zapisi
    if len({zapis.record_id for zapis in zapisi}) != len(zapisi):
        raise ValueError("source datasets produced duplicate record IDs")

    write_jsonl(zapisi, output)
    write_pair_labels(parovi, pairs_output)
    pozitivni = sum(par.label == 1 for par in parovi)
    negativni = sum(par.label == 0 for par in parovi)
    return {
        "records": len(zapisi),
        "mbpp_records": len(mbpp_zapisi),
        "kaggle_records": len(kaggle_zapisi),
        "kaggle_empty_records_excluded": izostavljeni["empty_records"],
        "pairs_excluded_with_empty_records": izostavljeni["empty_related_pairs"],
        "labeled_pairs": len(parovi),
        "positive_pairs": pozitivni,
        "negative_pairs": negativni,
        "output": str(output),
        "pairs_output": str(pairs_output),
    }
