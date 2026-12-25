import unittest
from unittest.mock import Mock, patch

from qdrant_client import models

from clonebench.benchmark import _collection_memory, _prepare_collection


class TestoviQdrantKonfiguracije(unittest.TestCase):
    def test_int8_kolekcija_cuva_kvantizovane_vektore_u_ram(self):
        klijent = Mock()
        _prepare_collection(klijent, "test_int8", 768, quantized=True)
        konfiguracija = klijent.create_collection.call_args.kwargs

        self.assertTrue(konfiguracija["vectors_config"].on_disk)
        self.assertEqual(
            konfiguracija["quantization_config"].scalar.type,
            models.ScalarType.INT8,
        )
        self.assertTrue(konfiguracija["quantization_config"].scalar.always_ram)
        self.assertEqual(konfiguracija["optimizers_config"].indexing_threshold, 1)

    def test_fp32_kolekcija_je_nekvantizovana_i_ostaje_u_ram(self):
        klijent = Mock()
        _prepare_collection(klijent, "test_fp32", 768, quantized=False)
        konfiguracija = klijent.create_collection.call_args.kwargs

        self.assertFalse(konfiguracija["vectors_config"].on_disk)
        self.assertIsNone(konfiguracija["quantization_config"])
        self.assertEqual(konfiguracija["optimizers_config"].indexing_threshold, 1)

    @patch("clonebench.benchmark.urlopen")
    def test_memorija_kolekcije_sabira_ram_i_kes_bez_dupliranja(
        self, urlopen
    ):
        odgovor = Mock()
        odgovor.read.return_value = (
            b'{"result":{"total":{"ram_bytes":100,"disk_bytes":200,'
            b'"cached_bytes":30},"vectors":[{"name":"","storage":'
            b'{"ram_bytes":40,"cached_bytes":10},"index":{"ram_bytes":5,'
            b'"cached_bytes":0},"quantized":{"ram_bytes":0,'
            b'"cached_bytes":20}}]}}'
        )
        urlopen.return_value.__enter__.return_value = odgovor

        rezultat = _collection_memory("http://localhost:6333/", "bench")

        self.assertEqual(urlopen.call_args.args[0], "http://localhost:6333/collections/bench/memory")
        self.assertEqual(
            rezultat,
            {
                "collection_ram_bytes": 100,
                "collection_disk_bytes": 200,
                "collection_cached_bytes": 30,
                "vector_component_resident_bytes": 75,
            },
        )


if __name__ == "__main__":
    unittest.main()
