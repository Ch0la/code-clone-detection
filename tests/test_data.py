import tempfile
import unittest
from pathlib import Path

from clonebench.data import (
    generate_synthetic_records,
    load_jsonl,
    normalize_identifiers,
    rename_identifiers,
    write_jsonl,
)


class TestoviPodataka(unittest.TestCase):
    def test_sinteticki_skup_ima_ocekivanu_velicinu_i_grupe(self):
        zapisi = generate_synthetic_records()
        self.assertEqual(len(zapisi), 500)
        self.assertEqual(len({zapis.record_id for zapis in zapisi}), 500)
        self.assertEqual(len({zapis.clone_group for zapis in zapisi}), 50)
        self.assertTrue(all(zapis.provenance["type"] == "synthetic" for zapis in zapisi))

    def test_varijante_identifikatora_cuvaju_normalizovanu_strukturu(self):
        izvor = "def f(numbers):\n    total = 0\n    for number in numbers:\n        total += number\n    return total\n"
        prvi = rename_identifiers(izvor, 1)
        drugi = rename_identifiers(izvor, 2)
        self.assertNotEqual(prvi, drugi)
        self.assertEqual(
            normalize_identifiers(prvi),
            normalize_identifiers(drugi),
        )

    def test_svaka_grupa_sintetickih_klonova_ima_isti_normalizovani_ast(self):
        kanonski: dict[str, str] = {}
        for zapis in generate_synthetic_records():
            normalizovani = normalize_identifiers(zapis.code)
            if zapis.clone_group in kanonski:
                self.assertEqual(normalizovani, kanonski[zapis.clone_group])
            else:
                kanonski[zapis.clone_group] = normalizovani

    def test_jsonl_upis_i_ucitavanje(self):
        zapisi = generate_synthetic_records(variants=2)[:4]
        with tempfile.TemporaryDirectory() as direktorij:
            putanja = Path(direktorij) / "data.jsonl"
            self.assertEqual(write_jsonl(zapisi, putanja), len(zapisi))
            ucitani = load_jsonl(putanja)
        self.assertEqual(ucitani, zapisi)

    def test_duplirani_id_se_odbijaju(self):
        with tempfile.TemporaryDirectory() as direktorij:
            putanja = Path(direktorij) / "bad.jsonl"
            putanja.write_text(
                '{"id":"same","code":"def f(): return 1"}\n'
                '{"id":"same","code":"def g(): return 2"}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                load_jsonl(putanja)

    def test_prazni_id_se_odbijaju(self):
        with tempfile.TemporaryDirectory() as direktorij:
            putanja = Path(direktorij) / "bad.jsonl"
            putanja.write_text('{"id":" ","code":"def f(): return 1"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "id must be"):
                load_jsonl(putanja)

    def test_prazan_kod_je_dozvoljen_samo_uz_porijeklo_predaje(self):
        with tempfile.TemporaryDirectory() as direktorij:
            putanja = Path(direktorij) / "empty.jsonl"
            putanja.write_text(
                '{"id":"empty","code":"","provenance":{"source_type":'
                '"curated_simulated_student_style","source_file":"submission97.py"}}\n',
                encoding="utf-8",
            )
            self.assertEqual(load_jsonl(putanja)[0].code, "")
            putanja.write_text(
                '{"id":"empty","code":"","provenance":{}}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "code must be non-empty"):
                load_jsonl(putanja)


if __name__ == "__main__":
    unittest.main()
