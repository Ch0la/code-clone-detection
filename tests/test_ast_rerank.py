import ast
import math
import unittest
from unittest.mock import patch

from clonebench.ast_rerank import ast_slicnost, rerangiraj


def kandidat(identifikator, kod, score):
    return {"record_id": identifikator, "code": kod, "score": score,
            "provenance": {"source": "test"}, "clone_group": None}


def retrieval(fp32, int8):
    return {"fp32": {"results": fp32, "latency_ms": 1}, "int8": {
        "results": int8, "latency_ms": 2}, "overlap": 0}


class TestAstRerank(unittest.TestCase):
    def test_preimenovanje_i_razlicite_operacije(self):
        original = "def f(x):\n return sum(x) + 1"
        preimenovan = "def g(values):\n return sum(values) + 1"
        razlicit = "def g(values):\n return max(values) * 2"
        prvi = ast.parse(original)
        isti, komponente = ast_slicnost(prvi, ast.parse(preimenovan))
        drugi, razlike = ast_slicnost(prvi, ast.parse(razlicit))
        self.assertAlmostEqual(isti, 1)
        self.assertLess(drugi, isti)
        self.assertLess(razlike["operatori"], komponente["operatori"])
        self.assertLess(razlike["pozivi"], komponente["pozivi"])
        self.assertLess(razlike["povrat"], komponente["povrat"])

    def test_samo_obostrane_eksplicitne_anotacije_se_porede(self):
        neoznacen = ast.parse("def f(x):\n y = x\n return y")
        oznacen = ast.parse("def g(a: int) -> str:\n b: int = a\n return b")
        isti = ast.parse("def h(v: int) -> str:\n c: int = v\n return c")
        drukciji = ast.parse("def h(v: str) -> int:\n c: str = v\n return c")
        bez, dijelovi_bez = ast_slicnost(neoznacen, oznacen)
        poklapaju_se, dijelovi_isti = ast_slicnost(oznacen, isti)
        razliciti, dijelovi_razliciti = ast_slicnost(oznacen, drukciji)
        self.assertAlmostEqual(bez, 1)
        self.assertIsNone(dijelovi_bez["anotacije"])
        self.assertAlmostEqual(poklapaju_se, 1)
        self.assertEqual(dijelovi_isti["anotacije"], 1)
        self.assertAlmostEqual(razliciti, .9)
        self.assertEqual(dijelovi_razliciti["anotacije"], 0)
        djelimican = ast.parse("def f(x: int, y): return x")
        vise_anotacija = ast.parse("def g(a: int, b: str): return a")
        self.assertAlmostEqual(ast_slicnost(djelimican, vise_anotacija)[0], 1)
        samo_anotacija = ast.parse("def f(x):\n y: int\n return x")
        self.assertAlmostEqual(ast_slicnost(samo_anotacija, ast.parse("def g(x): return x"))[0], 1)

    def test_odvojene_liste_skala_podaci_i_neispravan_kod(self):
        kod = "def f(x): return x + 1"
        fp = [kandidat("valid", kod, 1.2), kandidat("los", "def (", .99),
              kandidat("prazan", "", .9), kandidat("tip", None, .8)]
        i8 = [kandidat("int8", kod, .8)]
        ulaz = retrieval(fp, i8)
        izlaz = rerangiraj(kod, ulaz)
        self.assertEqual([x["record_id"] for x in izlaz["fp32"]["results"]], ["valid"])
        self.assertEqual([x["record_id"] for x in izlaz["int8"]["results"]], ["int8"])
        self.assertEqual(izlaz["fp32"]["results"][0]["score"], 1.2)
        self.assertEqual(izlaz["fp32"]["results"][0]["normalized_cosine"], 1.0)
        self.assertAlmostEqual(izlaz["fp32"]["results"][0]["final_score"], 1)
        self.assertEqual(izlaz["fp32"]["results"][0]["provenance"], fp[0]["provenance"])
        self.assertEqual(izlaz["fp32"]["results"][0]["code"], kod)
        self.assertEqual([x["record_id"] for x in izlaz["fp32"]["ast_rejected"]],
                         ["los", "prazan", "tip"])
        self.assertTrue(all(x["reason"] for x in izlaz["fp32"]["ast_rejected"]))
        self.assertEqual(len(ulaz["fp32"]["results"]), 4)

    @patch("clonebench.ast_rerank.ast_slicnost", return_value=(.6, {}))
    def test_strogi_prag_i_rangiranje(self, slicnost):
        kod = "pass"
        kandidati = [kandidat("jednak", kod, .6), kandidat("manji", kod, .59),
                     kandidat("odmah_iznad", kod, math.nextafter(.6, 1)),
                     kandidat("veci", kod, .7), kandidat("najveci", kod, .9)]
        rezultat = rerangiraj(kod, retrieval(kandidati, []))
        self.assertEqual([x["record_id"] for x in rezultat["fp32"]["results"]],
                         ["najveci", "veci", "odmah_iznad"])
        self.assertEqual(rezultat["int8"]["results"], [])
        self.assertEqual(slicnost.call_count, 5)

    def test_neispravan_kosinus_nije_tihi_fallback(self):
        with self.assertRaises(ValueError):
            rerangiraj("pass", retrieval([kandidat("bad", "pass", math.nan)], []))


if __name__ == "__main__":
    unittest.main()
