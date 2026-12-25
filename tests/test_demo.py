import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from qdrant_client import QdrantClient

from clonebench.benchmark import _prepare_collection, _upsert
from clonebench.cli import _benchmark
from clonebench.data import CodeRecord
from clonebench.demo import (
    formatiraj_rezultat, preimenovana_varijanta, pretrazi,
    pripremi_kolekcije, rang_originala, sacuvaj_kes, ucitaj_kes,
)


class TestDemonstracije(unittest.TestCase):
    def setUp(self):
        self.zapisi = [
            CodeRecord("jedan", "g", "def f(x): return x + 1", {"source": "MBPP", "license": "CC-BY"}),
            CodeRecord("dva", None, "def g(x): return x * 2", {"source": "Kaggle"}),
        ]
        self.niz = np.array([[1, 0], [0, 1]], dtype=np.float32)

    def test_kes_provjerava_model_redoslijed_kod_i_sadrzaj(self):
        with tempfile.TemporaryDirectory() as direktorij:
            vektori = Path(direktorij) / "v.npy"
            meta = Path(direktorij) / "v.meta.json"
            sacuvaj_kes(self.zapisi, self.niz, "model", vektori, meta)
            np.testing.assert_array_equal(ucitaj_kes(self.zapisi, "model", vektori, meta), self.niz)
            for zapisi, model in ((self.zapisi[::-1], "model"), (self.zapisi, "drugi"),
                                  ([CodeRecord("jedan", "g", "promjena", {}), self.zapisi[1]], "model")):
                with self.assertRaises(ValueError):
                    ucitaj_kes(zapisi, model, vektori, meta)
            vektori.write_bytes(b"osteceno")
            with self.assertRaises(ValueError):
                ucitaj_kes(self.zapisi, "model", vektori, meta)

    def test_pretraga_cuva_poredak_porijeklo_i_preklapanje(self):
        klijent = Mock()
        def tacka(identifikator, ocena):
            return SimpleNamespace(score=ocena, payload={"record_id": identifikator, "code": "pass",
                                    "provenance": {"source": "MBPP", "license": "CC-BY"}})
        klijent.query_points.side_effect = [
            SimpleNamespace(points=[tacka("jedan", .9), tacka("dva", .8)]),
            SimpleNamespace(points=[tacka("dva", .7)]),
        ]
        rezultat = pretrazi(klijent, self.niz[0])
        self.assertEqual(rezultat["overlap"], 1)
        self.assertEqual(rezultat["fp32"]["results"][0]["record_id"], "jedan")
        self.assertEqual(rezultat["fp32"]["results"][0]["provenance"]["license"], "CC-BY")
        self.assertGreaterEqual(rezultat["int8"]["latency_ms"], 0)
        self.assertEqual(rang_originala(rezultat, "dva", "fp32"), 2)
        self.assertIsNone(rang_originala(rezultat, "jedan", "int8"))

    @patch("clonebench.demo._wait_for_index")
    @patch("clonebench.demo._upsert")
    @patch("clonebench.demo._prepare_collection")
    def test_indeks_cuva_puni_payload(self, priprema, upis, cekanje):
        klijent = Mock()
        klijent.collection_exists.return_value = False
        pripremi_kolekcije(klijent, self.zapisi, self.niz)
        self.assertEqual(upis.call_count, 2)
        self.assertTrue(all(poziv.kwargs["include_code"] for poziv in upis.call_args_list))

    def test_upis_sadrzi_kod_i_porijeklo_samo_kad_je_trazeno(self):
        klijent = Mock()
        _upsert(klijent, "demo", self.zapisi, self.niz, include_code=True)
        podaci = klijent.upsert.call_args.kwargs["points"][0].payload
        self.assertEqual(podaci["code"], self.zapisi[0].code)
        self.assertEqual(podaci["provenance"]["license"], "CC-BY")
        _upsert(klijent, "benchmark", self.zapisi, self.niz)
        self.assertNotIn("code", klijent.upsert.call_args.kwargs["points"][0].payload)

    def test_pretraga_u_lokalnoj_qdrant_kolekciji(self):
        klijent = QdrantClient(":memory:")
        try:
            with patch("clonebench.demo._wait_for_index"):
                pripremi_kolekcije(klijent, self.zapisi, self.niz)
                rezultat = pretrazi(klijent, self.niz[0])
                self.assertEqual(rezultat["fp32"]["results"][0]["record_id"], "jedan")
                self.assertEqual(rezultat["fp32"]["results"][0]["code"], self.zapisi[0].code)
                pripremi_kolekcije(klijent, self.zapisi, self.niz)
        finally:
            klijent.close()

    def test_preimenovanje_i_neispravan_kod(self):
        rezultat = preimenovana_varijanta(self.zapisi[0].code)
        self.assertIn("solution_123", rezultat)
        self.assertIn("item_123_", rezultat)
        with self.assertRaises(ValueError):
            preimenovana_varijanta("def (")

    def test_format_ukljucuje_ogranicenja(self):
        red = {"recall_at_k": .9, "median_ms": 1.0, "p95_ms": 2.0,
               "collection_ram_bytes": 4, "collection_cached_bytes": 5}
        tekst = formatiraj_rezultat({"model": "m", "records": 2, "k": 1,
                                    "configurations": {"fp32": red, "int8": red}})
        self.assertIn("0.9000", tekst)
        self.assertIn("ne ukupni RSS", tekst)
        self.assertIn("ne dokaz plagijata", tekst)
        self.assertIn("na disku", tekst)

    def test_fp32_disk_nema_kvantizaciju(self):
        klijent = Mock()
        _prepare_collection(klijent, "disk", 2, quantized=False, on_disk=True)
        self.assertTrue(klijent.create_collection.call_args.kwargs["vectors_config"].on_disk)
        self.assertIsNone(klijent.create_collection.call_args.kwargs["quantization_config"])

    def test_fp32_disk_ne_prepisuje_zavrsne_rezultate(self):
        for izlaz in ("results/benchmark.json", "results/benchmark-final.json",
                      "results/mixed-corpus-final.json"):
            with self.assertRaises(ValueError):
                _benchmark(SimpleNamespace(include_fp32_disk=True, output=izlaz))


if __name__ == "__main__":
    unittest.main()
