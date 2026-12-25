"""Generisanje sintetickih podataka i ucitavanje JSONL skupa."""

from __future__ import annotations

import ast
import builtins
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class CodeRecord:
    record_id: str
    clone_group: str | None
    code: str
    provenance: dict[str, str]


@dataclass(frozen=True)
class PairLabel:
    left_id: str
    right_id: str
    label: int
    source: str
    license: str


def _specifikacije_zadataka() -> list[tuple[str, str]]:
    specifikacije: list[tuple[str, str]] = []

    for prag in (0, 1, 2, 3, 4):
        specifikacije.append(
            (
                f"count-at-least-{prag}",
                f"""def solution(values):
    count = 0
    for value in values:
        if value >= {prag}:
            count += 1
    return count
""",
            )
        )

    for delilac in (2, 3, 4, 5, 7):
        specifikacije.append(
            (
                f"count-divisible-by-{delilac}",
                f"""def solution(values):
    count = 0
    for value in values:
        if value % {delilac} == 0:
            count += 1
    return count
""",
            )
        )

    for granica in (5, 10, 20, 50, 100):
        specifikacije.append(
            (
                f"clamp-to-{granica}",
                f"""def solution(value):
    if value < -{granica}:
        return -{granica}
    if value > {granica}:
        return {granica}
    return value
""",
            )
        )

    for znak in "aeiou":
        specifikacije.append(
            (
                f"count-character-{znak}",
                f"""def solution(text):
    count = 0
    for character in text:
        if character == {znak!r}:
            count += 1
    return count
""",
            )
        )

    for minimum_duzine in (2, 3, 4, 5, 6):
        specifikacije.append(
            (
                f"filter-words-length-{minimum_duzine}",
                f"""def solution(words):
    result = []
    for word in words:
        if len(word) >= {minimum_duzine}:
            result.append(word)
    return result
""",
            )
        )

    for broj in (1, 2, 3, 4, 5):
        specifikacije.append(
            (
                f"take-last-{broj}",
                f"""def solution(items):
    return items[-{broj}:]
""",
            )
        )

    for prefiks in "abcde":
        specifikacije.append(
            (
                f"count-prefix-{prefiks}",
                f"""def solution(words):
    count = 0
    for word in words:
        if word.startswith({prefiks!r}):
            count += 1
    return count
""",
            )
        )

    for faktor in (2, 3, 4, 5, 6):
        specifikacije.append(
            (
                f"sum-scaled-by-{faktor}",
                f"""def solution(values):
    total = 0
    for value in values:
        total += value * {faktor}
    return total
""",
            )
        )

    for ostatak in (1, 2, 3, 4, 5):
        specifikacije.append(
            (
                f"filter-remainder-{ostatak}-mod-7",
                f"""def solution(values):
    result = []
    for value in values:
        if value % 7 == {ostatak}:
            result.append(value)
    return result
""",
            )
        )

    for decimale in range(5):
        specifikacije.append(
            (
                f"round-fraction-{decimale}-digits",
                f"""def solution(value):
    return round(value * 100, {decimale})
""",
            )
        )

    return specifikacije


class _PreimenovanjeIdentifikatora(ast.NodeTransformer):
    def __init__(self, variant: int) -> None:
        self.variant = variant
        self.names: dict[str, str] = {}
        self.builtins = set(dir(builtins))

    def _preimenovano(self, name: str) -> str:
        if name in self.builtins:
            return name
        if name not in self.names:
            self.names[name] = f"item_{self.variant}_{len(self.names)}"
        return self.names[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = f"solution_{self.variant}"
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.name = f"solution_{self.variant}"
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._preimenovano(node.arg)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._preimenovano(node.id)
        return node


def rename_identifiers(code: str, variant: int) -> str:
    """Vrati sintaksicki ekvivalentnu varijantu s istim promjenama identifikatora."""
    stablo = ast.parse(code)
    stablo = _PreimenovanjeIdentifikatora(variant).visit(stablo)
    ast.fix_missing_locations(stablo)
    return ast.unparse(stablo)


def normalize_identifiers(code: str) -> str:
    """Kanonizuj imena za opcionu analizu normalizacije identifikatora."""
    return rename_identifiers(code, variant=0)


def generate_synthetic_records(variants: int = 10) -> list[CodeRecord]:
    if variants < 2:
        raise ValueError("variants must be at least 2 to define clone pairs")

    zapisi: list[CodeRecord] = []
    for id_zadatka, kod in _specifikacije_zadataka():
        for varijanta in range(variants):
            zapisi.append(
                CodeRecord(
                    record_id=f"{id_zadatka}-v{varijanta:02d}",
                    clone_group=id_zadatka,
                    code=rename_identifiers(kod, varijanta),
                    provenance={
                        "type": "synthetic",
                        "generator": "clonebench.data.generate_synthetic_records",
                        "license": "CC0-1.0",
                    },
                )
            )
    return zapisi


def write_jsonl(records: Iterable[CodeRecord], path: str | Path) -> int:
    izlaz = Path(path)
    izlaz.parent.mkdir(parents=True, exist_ok=True)
    broj = 0
    with izlaz.open("w", encoding="utf-8", newline="\n") as datoteka:
        for zapis in records:
            red = {
                "id": zapis.record_id,
                "clone_group": zapis.clone_group,
                "code": zapis.code,
                "provenance": zapis.provenance,
            }
            datoteka.write(json.dumps(red, ensure_ascii=False) + "\n")
            broj += 1
    return broj


def load_jsonl(path: str | Path) -> list[CodeRecord]:
    zapisi: list[CodeRecord] = []
    vidjeni_id: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as datoteka:
        for broj_linije, linija in enumerate(datoteka, start=1):
            if not linija.strip():
                continue
            try:
                red = json.loads(linija)
                izvorni_id = red["id"]
                if not isinstance(izvorni_id, (str, int)) or isinstance(izvorni_id, bool):
                    raise ValueError("id must be a non-empty string or integer")
                id_zapisa = str(izvorni_id)
                if not id_zapisa.strip():
                    raise ValueError("id must be a non-empty string or integer")
                kod = red["code"]
                clone_group = red.get("clone_group")
                porijeklo = red.get("provenance", {})
                if clone_group is not None and not isinstance(clone_group, str):
                    raise ValueError("clone_group must be a string or null")
                if not isinstance(porijeklo, dict) or not all(
                    isinstance(kljuc, str) and isinstance(vrednost, str)
                    for kljuc, vrednost in porijeklo.items()
                ):
                    raise ValueError("provenance must be a string-to-string object")
                if not isinstance(kod, str):
                    raise ValueError("code must be a string")
                if not kod.strip() and not (
                    porijeklo.get("source_type") == "curated_simulated_student_style"
                    and porijeklo.get("source_file")
                ):
                    raise ValueError("code must be non-empty unless source is an empty submission")
                if id_zapisa in vidjeni_id:
                    raise ValueError(f"duplicate id: {id_zapisa}")
                ast.parse(kod)
            except (KeyError, json.JSONDecodeError, SyntaxError, ValueError, TypeError) as error:
                raise ValueError(f"invalid JSONL record at line {broj_linije}: {error}") from error
            vidjeni_id.add(id_zapisa)
            zapisi.append(
                CodeRecord(
                    record_id=id_zapisa,
                    clone_group=clone_group,
                    code=kod,
                    provenance=porijeklo,
                )
            )
    if not zapisi:
        raise ValueError("dataset contains no records")
    return zapisi


def load_pair_labels(
    path: str | Path, records: Iterable[CodeRecord]
) -> list[PairLabel]:
    identifikatori_zapisa = {zapis.record_id for zapis in records}
    parovi: dict[tuple[str, str], PairLabel] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as datoteka:
        citac = csv.DictReader(datoteka)
        obavezna_polja = {"left_id", "right_id", "label", "source", "license"}
        if citac.fieldnames is None or not obavezna_polja.issubset(citac.fieldnames):
            raise ValueError(
                f"pair file must contain columns: {', '.join(sorted(obavezna_polja))}"
            )
        for broj_linije, red in enumerate(citac, start=2):
            levi_id = (red.get("left_id") or "").strip()
            desni_id = (red.get("right_id") or "").strip()
            tekst_oznake = (red.get("label") or "").strip()
            izvor = (red.get("source") or "").strip()
            naziv_licence = (red.get("license") or "").strip()
            if not levi_id or not desni_id or levi_id == desni_id:
                raise ValueError(f"invalid pair IDs at line {broj_linije}")
            if levi_id not in identifikatori_zapisa or desni_id not in identifikatori_zapisa:
                raise ValueError(f"pair references unknown record at line {broj_linije}")
            if tekst_oznake not in {"0", "1"}:
                raise ValueError(f"pair label must be 0 or 1 at line {broj_linije}")
            if not izvor or not naziv_licence:
                raise ValueError(f"pair provenance is missing at line {broj_linije}")
            kljuc_para = tuple(sorted((levi_id, desni_id)))
            par = PairLabel(
                left_id=kljuc_para[0],
                right_id=kljuc_para[1],
                label=int(tekst_oznake),
                source=izvor,
                license=naziv_licence,
            )
            prethodni = parovi.get(kljuc_para)
            if prethodni is not None and prethodni.label != par.label:
                raise ValueError(
                    f"conflicting labels for pair {kljuc_para[0]} / {kljuc_para[1]}"
                )
            parovi[kljuc_para] = par
    return list(parovi.values())
