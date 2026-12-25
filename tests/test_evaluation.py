import importlib.util
import unittest
from pathlib import Path


class TestEvaluacije(unittest.TestCase):
    def test_podjela_cuva_sve_oznake_i_ne_dijeli_zapise(self):
        putanja = Path(__file__).resolve().parents[1] / "experiments" / "evaluate_similarity.py"
        specifikacija = importlib.util.spec_from_file_location("evaluate_similarity", putanja)
        modul = importlib.util.module_from_spec(specifikacija)
        specifikacija.loader.exec_module(modul)
        _, ids, _, parovi, primjeri, _, _ = modul.build()

        zapisi = {"dev": set(), "test": set()}
        for par in parovi:
            zapisi[par["split"]].update((par["left_id"], par["right_id"]))
        self.assertTrue(zapisi["dev"])
        self.assertTrue(zapisi["test"])
        self.assertFalse(zapisi["dev"] & zapisi["test"])
        self.assertEqual(zapisi["dev"] | zapisi["test"], set(ids))
        self.assertEqual({deo for deo, _, _ in primjeri}, {"dev", "test"})


if __name__ == "__main__":
    unittest.main()
