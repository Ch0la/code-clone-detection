import argparse
import unittest
from unittest.mock import patch

from clonebench.cli import _benchmark
from clonebench.data import CodeRecord


class TestoviBenchmarkCli(unittest.TestCase):
    @patch("clonebench.cli.save_result")
    @patch("clonebench.cli.run_benchmark")
    @patch("clonebench.cli.CodeBertEmbedder")
    @patch("clonebench.cli.load_jsonl")
    def test_benchmark_ispisuje_ram_kolekcije_i_cuva_rezultate(
        self, load_jsonl, embedder_class, run_benchmark, save_result
    ):
        load_jsonl.return_value = [CodeRecord("one", "group", "def f(): pass", {})]
        embedder_class.return_value.encode.return_value = [[0.1]]
        rezultat = {
            "k": 1,
            "configurations": {
                naziv: {
                    "recall_at_k": 1.0,
                    "median_ms": 1.0,
                    "p95_ms": 1.5,
                    "collection_ram_bytes": memorija,
                    "collection_cached_bytes": kes,
                }
                for naziv, memorija, kes in (
                    ("fp32", 100, 30),
                    ("int8", 40, 20),
                )
            },
            "comparison": {
                "vector_component_resident_bytes_change_percent": -60.0,
                "recall_at_k_delta": 0.0,
            },
        }
        run_benchmark.return_value = rezultat
        args = argparse.Namespace(
            data="input.jsonl",
            normalize_identifiers=False,
            model="test-model",
            batch_size=1,
            k=1,
            qdrant_url="http://localhost:6333",
            output="results.json",
        )

        with patch("builtins.print") as ispis_mock:
            izlazni_kod = _benchmark(args)

        self.assertEqual(izlazni_kod, 0)
        ispisano = "\n".join(str(poziv.args[0]) for poziv in ispis_mock.call_args_list)
        self.assertIn("Qdrant collection heap RAM: 100 B | cached: 30 B", ispisano)
        self.assertIn("Qdrant collection heap RAM: 40 B | cached: 20 B", ispisano)
        self.assertIn("Vector-component resident bytes change (heap + cache): -60.00%", ispisano)
        self.assertNotIn("RAM reduction", ispisano)
        self.assertNotIn("qdrant_ram_data_size_bytes", ispisano)
        save_result.assert_called_once_with(rezultat, "results.json")


if __name__ == "__main__":
    unittest.main()
