import unittest
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from clonebench.gui import Demonstracija, _formatiraj_zavrsni
from clonebench.data import CodeRecord


class TestPrikazaPretrage(unittest.TestCase):
    def test_skor_prazna_lista_i_upozorenja(self):
        tabele = {vrsta: Mock() for vrsta in ("fp32", "int8")}
        prazne = {vrsta: Mock() for vrsta in tabele}
        for tabela in tabele.values():
            tabela.get_children.return_value = ()
        gui = SimpleNamespace(liste=tabele, prazne_liste=prazne, _status=Mock(),
                              detalj=Mock())
        kandidat = {"record_id": "id", "score": 1.0123, "final_score": .85, "provenance": {}}
        rezultat = {
            "fp32": {"results": [kandidat], "latency_ms": 1.0, "ast_rejected": []},
            "int8": {"results": [], "latency_ms": 2.0,
                     "ast_rejected": [{"record_id": "los", "reason": "syntax"}]},
            "overlap": 1,
        }
        with patch("clonebench.gui.messagebox.showwarning") as upozorenje:
            Demonstracija._prikazi_pretragu(gui, rezultat)
        self.assertIs(gui.poslednji, rezultat)
        gui.detalj.delete.assert_called_once_with("1.0", "end")
        self.assertEqual(tabele["fp32"].insert.call_args.kwargs["values"],
                         ("id", "85.00%", "101.23%", "N/A"))
        tabele["int8"].insert.assert_not_called()
        self.assertIn("iznad 60%", prazne["int8"].set.call_args.args[0])
        self.assertIn("INT8 los: syntax", upozorenje.call_args.args[1])
        self.assertEqual(gui._status.call_args.args[1], "greska")
        rezultat["int8"]["ast_rejected"] = []
        with patch("clonebench.gui.messagebox.showwarning") as upozorenje:
            Demonstracija._prikazi_pretragu(gui, rezultat)
        upozorenje.assert_not_called()
        self.assertEqual(gui._status.call_args.args[1], "uspjeh")
        self.assertEqual(_formatiraj_zavrsni(.600001), ">60.00%")

    @patch("clonebench.gui.rerangiraj")
    @patch("clonebench.gui.pretrazi")
    @patch("clonebench.gui._qdrant_client")
    def test_ast_dobija_samo_retrieval_output(self, klijent, pretraga, rerangiranje):
        model = Mock()
        model.encode.return_value = np.array([[1.0, 0.0]])
        gui = SimpleNamespace(model=model, url="lokalno", zapisi=object())
        izlaz = {"fp32": {}, "int8": {}}
        pretraga.return_value = izlaz
        Demonstracija._pretrazi_kod(gui, "x = 1")
        rerangiranje.assert_called_once_with("x = 1", izlaz)
        klijent.return_value.close.assert_called_once_with()

    def test_detalji_prikazuju_izvorni_i_ograniceni_kosinus(self):
        tabela = Mock()
        tabela.selection.return_value = ("0",)
        kandidat = {"record_id": "id", "clone_group": None, "final_score": .9,
                    "score": 1.2, "normalized_cosine": 1., "ast_score": .8,
                    "ast_components": {}, "provenance": {}, "code": "pass"}
        gui = SimpleNamespace(liste={"fp32": tabela}, poslednji={"fp32": {"results": [kandidat]}},
                              detalj=Mock())
        Demonstracija._detalji(gui, "fp32")
        prikaz = gui.detalj.insert.call_args.args[1]
        self.assertIn("Qdrant kosinus: 120.00%", prikaz)
        self.assertIn("Ograničeni kosinus za heuristiku: 100.00%", prikaz)

    @patch("clonebench.gui._qdrant_client")
    def test_pretraga_do_prikaza_koristi_samo_qdrant_kandidate(self, klijent):
        kod = "def f(x): return x + 1"
        def tacka(identifikator, score):
            return SimpleNamespace(score=score, payload={"record_id": identifikator, "code": kod,
                                   "provenance": {"source": "test"}})
        klijent.return_value.query_points.side_effect = [
            SimpleNamespace(points=[tacka("fp", .9)]),
            SimpleNamespace(points=[tacka("int", .8)]),
        ]
        model = Mock()
        model.encode.return_value = np.array([[1.0, 0.0]])
        gui = SimpleNamespace(model=model, url="lokalno")
        rezultat = Demonstracija._pretrazi_kod(gui, kod)
        self.assertEqual([x["record_id"] for x in rezultat["fp32"]["results"]], ["fp"])
        self.assertEqual([x["record_id"] for x in rezultat["int8"]["results"]], ["int"])
        self.assertEqual(rezultat["fp32"]["results"][0]["score"], .9)
        self.assertEqual(rezultat["fp32"]["results"][0]["provenance"], {"source": "test"})
        self.assertEqual([poziv.kwargs["limit"]
                          for poziv in klijent.return_value.query_points.call_args_list], [10, 10])


class TestTkRasporeda(unittest.TestCase):
    def test_raspored_i_tekstovi(self):
        try:
            root = tk.Tk()
        except tk.TclError as greska:
            self.skipTest(f"Tk display nije dostupan: {greska}")
        try:
            with patch("clonebench.gui.load_jsonl",
                       return_value=[CodeRecord("test", None, "pass", {})]), \
                    patch.object(Demonstracija, "_pokreni_posao"):
                gui = Demonstracija(root, "unused")
            self.assertEqual(gui.liste["fp32"].heading("score")["text"], "Qdrant (%)")
            self.assertEqual(gui.liste["int8"].heading("score")["text"], "Qdrant (%)")
            djeca = gui.pretraga.winfo_children()
            self.assertEqual([child.winfo_class() for child in djeca],
                             ["TLabel", "Frame", "TButton", "TFrame"])
            for sirina, visina in ((850, 600), (1200, 860)):
                root.geometry(f"{sirina}x{visina}")
                root.update()
                self.assertGreater(gui.detalj.winfo_height(), gui.liste["fp32"].winfo_height())
                self.assertGreaterEqual(gui.detalj.winfo_height(), 120)
                self.assertGreaterEqual(gui.liste["fp32"].winfo_height(), 60)
                self.assertEqual(gui.liste["fp32"].winfo_width(), gui.liste["int8"].winfo_width())
            self.assertEqual(gui.benchmark.winfo_children()[0].cget("text"),
                             "Benchmark koristi provjereni keš vektora i privremene Qdrant kolekcije.")
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
