"""Lokalna, objasnjiva heuristika nad kandidatima vracenim iz Qdranta."""

from __future__ import annotations

import ast
import builtins
import copy
import math
from collections import Counter
from decimal import Decimal
from typing import Any


_KONTROLA = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With,
             ast.AsyncWith, ast.Match, ast.IfExp, ast.comprehension,
             ast.Break, ast.Continue, ast.Raise, ast.Assert)
_OPERATOR = (ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
_BUILTINS = frozenset(dir(builtins))


class _BezAnotacija(ast.NodeTransformer):
    def visit_arg(self, cvor: ast.arg) -> ast.AST:
        cvor.annotation = None
        return cvor

    def visit_FunctionDef(self, cvor: ast.FunctionDef) -> ast.AST:
        cvor.returns = None
        return self.generic_visit(cvor)

    def visit_AsyncFunctionDef(self, cvor: ast.AsyncFunctionDef) -> ast.AST:
        cvor.returns = None
        return self.generic_visit(cvor)

    def visit_AnnAssign(self, cvor: ast.AnnAssign) -> ast.AST | None:
        if cvor.value is None:
            return None
        return self.generic_visit(ast.Assign(targets=[cvor.target], value=cvor.value))


def _anotacije(stablo: ast.AST) -> dict[tuple[str, int, str], str]:
    anotacije = {}
    funkcije = (c for c in ast.walk(stablo) if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)))
    for indeks, funkcija in enumerate(funkcije):
        argumenti = funkcija.args
        grupe = (("positional", argumenti.posonlyargs + argumenti.args),
                 ("keyword", argumenti.kwonlyargs),
                 ("vararg", [argumenti.vararg] if argumenti.vararg else []),
                 ("kwarg", [argumenti.kwarg] if argumenti.kwarg else []))
        if funkcija.returns is not None:
            anotacije[("function", indeks, "return")] = ast.dump(funkcija.returns)
        for grupa, argumenti_grupe in grupe:
            for pozicija, argument in enumerate(argumenti_grupe):
                if argument.annotation is not None:
                    anotacije[("function", indeks, f"{grupa}:{pozicija}")] = ast.dump(argument.annotation)
    dodjele = (c for c in ast.walk(stablo)
               if isinstance(c, ast.Assign) or isinstance(c, ast.AnnAssign) and c.value is not None)
    for indeks, dodjela in enumerate(dodjele):
        if isinstance(dodjela, ast.AnnAssign) and dodjela.value is not None:
            anotacije[("assignment", indeks, "type")] = ast.dump(dodjela.annotation)
    return anotacije


def _osobine(stablo: ast.AST) -> dict[str, Counter[str]]:
    osobine: dict[str, Counter[str]] = {
        "struktura": Counter(), "kontrola": Counter(), "operatori": Counter(),
        "pozivi": Counter(), "povrat": Counter(),
    }
    for cvor in ast.walk(stablo):
        naziv = type(cvor).__name__
        osobine["struktura"][naziv] += 1
        for dijete in ast.iter_child_nodes(cvor):
            osobine["struktura"][f"{naziv}>{type(dijete).__name__}"] += 1
        if isinstance(cvor, _KONTROLA):
            osobine["kontrola"][naziv] += 1
        if isinstance(cvor, _OPERATOR):
            osobine["operatori"][naziv] += 1
        if isinstance(cvor, ast.Call):
            funkcija = cvor.func
            if isinstance(funkcija, ast.Name) and funkcija.id in _BUILTINS:
                poziv = f"builtin:{funkcija.id}"
            else:
                poziv = type(funkcija).__name__
            osobine["pozivi"][poziv] += 1
        if isinstance(cvor, (ast.Return, ast.Yield, ast.YieldFrom)):
            osobine["povrat"][naziv] += 1
            if cvor.value is not None:
                for dio in ast.walk(cvor.value):
                    token = type(dio).__name__
                    if isinstance(dio, ast.Constant):
                        token += f":{type(dio.value).__name__}:{dio.value!r}"
                    osobine["povrat"][token] += 1
    return osobine


def _dice(prvi: Counter[str], drugi: Counter[str]) -> float:
    ukupno = sum(prvi.values()) + sum(drugi.values())
    return 2 * sum((prvi & drugi).values()) / ukupno if ukupno else 1.0


def ast_slicnost(prvi: ast.AST, drugi: ast.AST) -> tuple[float, dict[str, float | None]]:
    """Vrati AST skor i njegove komponente na skali 0–1."""
    prve_anotacije, druge_anotacije = _anotacije(prvi), _anotacije(drugi)
    zajednicke = prve_anotacije.keys() & druge_anotacije.keys()
    lijevi = _osobine(_BezAnotacija().visit(copy.deepcopy(prvi)))
    desni = _osobine(_BezAnotacija().visit(copy.deepcopy(drugi)))
    vrijednosti = {ime: _dice(lijevi[ime], desni[ime]) for ime in lijevi}
    komponente: dict[str, float | None] = dict(vrijednosti)
    skor = (0.30 * vrijednosti["struktura"] + 0.15 * vrijednosti["kontrola"]
            + 0.25 * vrijednosti["operatori"] + 0.15 * vrijednosti["pozivi"]
            + 0.15 * vrijednosti["povrat"])
    if zajednicke:
        anotacije = sum(prve_anotacije[k] == druge_anotacije[k] for k in zajednicke) / len(zajednicke)
        skor = 0.90 * skor + 0.10 * anotacije
        komponente["anotacije"] = anotacije
    else:
        komponente["anotacije"] = None
    return skor, komponente


def rerangiraj(kod: str, retrieval: dict[str, Any]) -> dict[str, Any]:
    """Rangiraj samo vracene kandidate; neispravne odbaci i navedi razloge."""
    if not kod.strip():
        raise ValueError("Upit za AST analizu je prazan")
    upit = ast.parse(kod)
    rezultat = dict(retrieval)
    for vrsta in ("fp32", "int8"):
        lista = retrieval[vrsta]
        kandidati = []
        odbaceni = []
        for kandidat in lista["results"]:
            sadrzaj = kandidat["code"]
            try:
                if not isinstance(sadrzaj, str) or not sadrzaj.strip():
                    raise ValueError("kod nedostaje ili je prazan")
                stablo = ast.parse(sadrzaj)
            except (SyntaxError, ValueError, RecursionError) as greska:
                odbaceni.append({"record_id": kandidat["record_id"], "reason": str(greska)})
                continue
            kosinus = kandidat["score"]
            if not isinstance(kosinus, (int, float)) or not math.isfinite(kosinus):
                raise ValueError(f"Neispravan Qdrant skor za {kandidat['record_id']}")
            ast_skor, komponente = ast_slicnost(upit, stablo)
            ograniceni_kosinus = max(0.0, min(1.0, kosinus))
            zavrsni = (Decimal("0.55") * Decimal(str(ograniceni_kosinus))
                       + Decimal("0.45") * Decimal(str(ast_skor)))
            if zavrsni > Decimal("0.60"):
                prikaz = max(float(zavrsni), math.nextafter(0.60, 1.0))
                kandidati.append((zavrsni, {**kandidat, "ast_score": ast_skor,
                                            "normalized_cosine": ograniceni_kosinus,
                                            "ast_components": komponente, "final_score": prikaz}))
        kandidati.sort(key=lambda par: par[0], reverse=True)
        rezultat[vrsta] = {**lista, "results": [par[1] for par in kandidati],
                           "ast_rejected": odbaceni}
    return rezultat
