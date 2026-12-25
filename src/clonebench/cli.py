"""Ulazna tacka komandne linije."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .benchmark import run_benchmark, save_result
from .corpus import prepare_mixed_corpus
from .data import (
    generate_synthetic_records,
    load_jsonl,
    load_pair_labels,
    normalize_identifiers,
    write_jsonl,
)
from .embeddings import CodeBertEmbedder


def _pripremi(args: argparse.Namespace) -> int:
    broj = write_jsonl(generate_synthetic_records(args.variants), args.output)
    print(f"Wrote {broj} synthetic examples to {args.output}")
    return 0


def _pripremi_mjesoviti(args: argparse.Namespace) -> int:
    izlaz = args.output
    izlaz_parova = args.pairs_output
    postojece = [putanja for putanja in (izlaz, izlaz_parova) if Path(putanja).exists()]
    if postojece and not args.force:
        raise ValueError(
            "refusing to overwrite existing corpus files: "
            + ", ".join(postojece)
            + " (pass --force to replace them)"
        )
    sazetak = prepare_mixed_corpus(
        output=izlaz,
        pairs_output=izlaz_parova,
        mbpp_count=args.mbpp_count,
    )
    print(
        f"Wrote {sazetak['records']} records: "
        f"{sazetak['mbpp_records']} MBPP + {sazetak['kaggle_records']} "
        "non-empty curated student-style submissions "
        f"({sazetak['kaggle_empty_records_excluded']} empty excluded); "
        f"{sazetak['positive_pairs']} positive / {sazetak['negative_pairs']} "
        "deduplicated labeled pairs "
        f"({sazetak['pairs_excluded_with_empty_records']} involving empty submissions excluded)."
    )
    print(f"Corpus: {sazetak['output']}")
    print(f"Pair labels: {sazetak['pairs_output']}")
    return 0


def _indeksiraj(args: argparse.Namespace) -> int:
    from .demo import PODACI, indeksiraj

    indeksiraj(load_jsonl(PODACI), args.qdrant_url)
    print("Demo kolekcije su spremne.")
    return 0


def _pokreni_gui(args: argparse.Namespace) -> int:
    from .gui import pokreni

    pokreni(args.qdrant_url)
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    if getattr(args, "include_fp32_disk", False) and Path(args.output).resolve() in {
        Path("results/mixed-corpus-final.json").resolve(),
        Path("results/benchmark-final.json").resolve(),
        Path("results/benchmark.json").resolve(),
    }:
        raise ValueError("FP32-on-disk comparison requires a separate output file")
    zapisi = load_jsonl(args.data)
    kod = [zapis.code for zapis in zapisi]
    if args.normalize_identifiers:
        kod = [normalize_identifiers(stavka) for stavka in kod]
    oznake_parova = (
        load_pair_labels(args.pairs, zapisi) if getattr(args, "pairs", None) else None
    )

    print(
        f"Encoding {len(zapisi)} functions with {args.model} "
        "(first run downloads the model)..."
    )
    vektori = CodeBertEmbedder(args.model).encode(kod, batch_size=args.batch_size)
    dodatno = {"include_fp32_disk": True} if getattr(args, "include_fp32_disk", False) else {}
    rezultat = run_benchmark(
        records=zapisi,
        vectors=vektori,
        model_name=args.model,
        k=args.k,
        url=args.qdrant_url,
        normalize_identifiers=args.normalize_identifiers,
        pair_labels=oznake_parova,
        **dodatno,
    )
    save_result(rezultat, args.output)
    print(f"Results saved to {args.output}")
    evaluacija = rezultat.get("evaluation", {})
    if evaluacija.get("type") == "explicit_pair_labels":
        print(
            "Recall uses only explicit positive pair labels; "
            f"{evaluacija['positive_pair_labels']} positive and "
            f"{evaluacija['negative_pair_labels']} negative labeled pairs; "
            "all other pairs are unknown."
        )
    for naziv in rezultat["configurations"]:
        red = rezultat["configurations"][naziv]
        opoziv = red["recall_at_k"]
        tekst_opoziva = "N/A" if opoziv is None else f"{opoziv:.4f}"
        print(
            f"{naziv:4} | Recall@{rezultat['k']}: {tekst_opoziva} | "
            f"median: {red['median_ms']:.3f} ms | "
            f"p95: {red['p95_ms']:.3f} ms | "
            f"Qdrant collection heap RAM: {red['collection_ram_bytes']} B | "
            f"cached: {red['collection_cached_bytes']} B"
        )
    poredjenje = rezultat["comparison"]
    promjena_memorije = poredjenje["vector_component_resident_bytes_change_percent"]
    promjena_opoziva = poredjenje["recall_at_k_delta"]
    tekst_memorije = "N/A" if promjena_memorije is None else f"{promjena_memorije:+.2f}%"
    tekst_opoziva = "N/A" if promjena_opoziva is None else f"{promjena_opoziva:+.4f}"
    print(
        "INT8 vs FP32 | Vector-component resident bytes change "
        f"(heap + cache): {tekst_memorije} | "
        f"Recall delta: {tekst_opoziva}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser_argumenata = argparse.ArgumentParser(
        prog="clonebench",
        description="Semantic code-clone retrieval experiment using Qdrant.",
    )
    podparseri = parser_argumenata.add_subparsers(dest="command", required=True)

    priprema = podparseri.add_parser(
        "prepare", help="generate a labeled synthetic dataset"
    )
    priprema.add_argument("--output", default="data/synthetic.jsonl")
    priprema.add_argument("--variants", type=int, default=10)
    priprema.set_defaults(handler=_pripremi)

    priprema_mjesovitog = podparseri.add_parser(
        "prepare-mixed",
        help="download and combine MBPP with the labeled Kaggle sample",
    )
    priprema_mjesovitog.add_argument("--output", default="data/mixed-corpus.jsonl")
    priprema_mjesovitog.add_argument("--pairs-output", default="data/mixed-pairs.csv")
    priprema_mjesovitog.add_argument("--mbpp-count", type=int, default=650)
    priprema_mjesovitog.add_argument(
        "--force", action="store_true", help="replace existing corpus output files"
    )
    priprema_mjesovitog.set_defaults(handler=_pripremi_mjesoviti)

    benchmark = podparseri.add_parser(
        "benchmark", help="compare FP32 and INT8 Qdrant collections"
    )
    benchmark.add_argument("--data", required=True)
    benchmark.add_argument(
        "--pairs",
        help="CSV of explicit pair labels; if set, Recall@K uses only positive pairs",
    )
    benchmark.add_argument("--output", default="results/benchmark.json")
    benchmark.add_argument("--model", default="microsoft/codebert-base")
    benchmark.add_argument("--k", type=int, default=10)
    benchmark.add_argument("--batch-size", type=int, default=16)
    benchmark.add_argument("--qdrant-url", default="http://localhost:6333")
    benchmark.add_argument(
        "--include-fp32-disk", action="store_true",
        help="also benchmark unquantized vectors on disk in a separate output",
    )
    benchmark.add_argument(
        "--normalize-identifiers",
        action="store_true",
        help="normalize Python identifiers before encoding (separate ablation)",
    )
    benchmark.set_defaults(handler=_benchmark)

    indeks = podparseri.add_parser("index", help="build persistent demo collections")
    indeks.add_argument("--qdrant-url", default="http://localhost:6333")
    indeks.set_defaults(handler=_indeksiraj)
    graficki_interfejs = podparseri.add_parser("gui", help="open the demonstration interface")
    graficki_interfejs.add_argument("--qdrant-url", default="http://localhost:6333")
    graficki_interfejs.set_defaults(handler=_pokreni_gui)
    return parser_argumenata


def main() -> None:
    parser_argumenata = build_parser()
    args = parser_argumenata.parse_args()
    try:
        izlazni_kod = args.handler(args)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    raise SystemExit(izlazni_kod)


if __name__ == "__main__":
    main()
