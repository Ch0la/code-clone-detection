import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from clonebench.gui import Demonstracija


class TestPrikazaPretrage(unittest.TestCase):
    def test_sirovi_skor_i_poredak_ostaju_neizmijenjeni(self):
        tabele = {vrsta: Mock() for vrsta in ("fp32", "int8")}
        for tabela in tabele.values():
            tabela.get_children.return_value = ()
        gui = SimpleNamespace(liste=tabele, sazetak=Mock(), _status=Mock())
        kandidati = [
            {"record_id": str(indeks), "score": ocena, "provenance": {}}
            for indeks, ocena in enumerate((0.4, 0.9, 1.0123, -0.1))
        ]
        rezultat = {
            "fp32": {"results": kandidati, "latency_ms": 1.0},
            "int8": {"results": kandidati, "latency_ms": 2.0},
            "overlap": 4,
        }

        Demonstracija._prikazi_pretragu(gui, rezultat)

        self.assertIs(gui.poslednji, rezultat)
        for tabela in tabele.values():
            redovi = tabela.insert.call_args_list
            self.assertEqual([red.kwargs["iid"] for red in redovi], ["0", "1", "2", "3"])
            self.assertEqual([red.kwargs["values"][1] for red in redovi],
                             ["40.00%", "90.00%", "101.23%", "-10.00%"])
            self.assertEqual([red.kwargs["tags"] for red in redovi],
                             [("par",), ("nepar",), ("par",), ("nepar",)])
        self.assertEqual([kandidat["score"] for kandidat in kandidati], [0.4, 0.9, 1.0123, -0.1])


if __name__ == "__main__":
    unittest.main()
