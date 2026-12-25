import unittest

from clonebench.data import CodeRecord, PairLabel
from clonebench.metrics import (
    latency_summary,
    pairwise_recall_at_k,
    percentile,
    recall_at_k,
)


class TestoviMetrika(unittest.TestCase):
    def setUp(self):
        self.records = [
            CodeRecord("a1", "a", "def f(): return 1", {}),
            CodeRecord("a2", "a", "def f(): return 1", {}),
            CodeRecord("a3", "a", "def f(): return 1", {}),
            CodeRecord("b1", "b", "def f(): return 2", {}),
            CodeRecord("unlabeled", None, "def f(): return 3", {}),
        ]

    def test_opoziv_iskljucuje_sam_zapis_i_racuna_makroprosjek(self):
        pronadjeni = {
            "a1": ["a2"],
            "a2": ["a1", "a3"],
            "a3": ["a2"],
            "b1": [],
        }
        self.assertAlmostEqual(recall_at_k(self.records, pronadjeni, 2), 2 / 3)

    def test_opoziv_nije_dostupan_bez_oznaka_klonova(self):
        neoznaceni = [CodeRecord("x", None, "def f(): return 1", {})]
        self.assertIsNone(recall_at_k(neoznaceni, {}, 1))

    def test_opoziv_parova_koristi_samo_pozitivne_oznake(self):
        oznake = [
            PairLabel("a1", "a2", 1, "source", "MIT"),
            PairLabel("a2", "a3", 0, "source", "MIT"),
        ]
        pronadjeni = {"a1": ["a3"], "a2": ["a3"]}
        self.assertEqual(pairwise_recall_at_k(self.records, oznake, pronadjeni, 1), 0.0)

    def test_opoziv_parova_ne_zakljucuje_tranzitivne_pozitivne_veze(self):
        oznake = [
            PairLabel("a1", "a2", 1, "source", "MIT"),
            PairLabel("a2", "a3", 1, "source", "MIT"),
        ]
        pronadjeni = {"a1": ["a3"], "a2": ["a1", "a3"], "a3": ["a1"]}
        self.assertAlmostEqual(pairwise_recall_at_k(self.records, oznake, pronadjeni, 1), 1 / 6)

    def test_opoziv_parova_nije_dostupan_bez_pozitivnih_oznaka(self):
        oznake = [PairLabel("a1", "a2", 0, "source", "MIT")]
        self.assertIsNone(pairwise_recall_at_k(self.records, oznake, {}, 10))

    def test_percentil_interpolira(self):
        self.assertEqual(percentile([1.0, 2.0, 3.0, 4.0], 50), 2.5)

    def test_sazetak_latencija_podrzava_prazna_mjerenja(self):
        self.assertEqual(
            latency_summary([]),
            {"median_ms": None, "p95_ms": None},
        )


if __name__ == "__main__":
    unittest.main()
