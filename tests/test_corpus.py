import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from clonebench.corpus import (
    _kaggle_records_and_pairs,
    _mbpp_records,
    prepare_mixed_corpus,
)
from clonebench.data import (
    PairLabel,
    load_jsonl,
    load_pair_labels,
)
from clonebench.corpus import write_pair_labels


def _kaggle_archive(pair_rows):
    bafer = io.BytesIO()
    with zipfile.ZipFile(bafer, "w") as arhiva:
        arhiva.writestr(
            "cheating_dataset.csv",
            "File_1,File_2,Label\n"
            + "".join(f"{levi},{desni},{oznaka}\n" for levi, desni, oznaka in pair_rows),
        )
        arhiva.writestr("submission1.py", "def first(): return 1\n")
        arhiva.writestr("submission2.py", "def second(): return 1\n")
        arhiva.writestr("submission3.py", "def third(): return 2\n")
        arhiva.writestr("submission4.py", "")
    return bafer.getvalue()


class TestoviKorpusa(unittest.TestCase):
    def test_mbpp_uvoz_cuva_porijeklo_i_deterministican_je(self):
        izvor = b"\n".join(
            json.dumps(
                {"task_id": id_zadatka, "code": f"def solve(): return {id_zadatka}"}
            ).encode()
            for id_zadatka in (2, 1, 3)
        )
        zapisi = _mbpp_records(izvor, limit=2)

        self.assertEqual([zapis.record_id for zapis in zapisi], ["mbpp:1", "mbpp:2"])
        self.assertEqual(zapisi[0].clone_group, None)
        self.assertEqual(zapisi[0].provenance["source_type"], "crowdsourced_problem_solution")
        self.assertEqual(zapisi[0].provenance["license"], "CC-BY-4.0")

    def test_kaggle_uvoz_uklanja_duplikate_bez_tranzitivnosti(self):
        arhiva = _kaggle_archive(
            [
                ("submission1.py", "submission2.py", 1),
                ("submission2.py", "submission3.py", 0),
                ("submission1.py", "submission2.py", 1),
                ("submission1.py", "submission4.py", 1),
            ]
        )
        zapisi, parovi, izostavljeni = _kaggle_records_and_pairs(arhiva)

        self.assertEqual(len(zapisi), 3)
        self.assertEqual(len(parovi), 2)
        self.assertEqual(sum(par.label == 1 for par in parovi), 1)
        self.assertEqual(izostavljeni, {"empty_records": 1, "empty_related_pairs": 1})
        self.assertTrue(
            all(
                zapis.provenance["source_type"] == "curated_simulated_student_style"
                for zapis in zapisi
            )
        )
        self.assertTrue(all(zapis.clone_group is None for zapis in zapisi))

    def test_kontradiktorne_kaggle_oznake_se_odbijaju(self):
        arhiva = _kaggle_archive(
            [
                ("submission1.py", "submission2.py", 1),
                ("submission2.py", "submission1.py", 0),
                ("submission2.py", "submission3.py", 0),
            ]
        )
        with self.assertRaisesRegex(ValueError, "conflicting Kaggle labels"):
            _kaggle_records_and_pairs(arhiva)

    def test_oznake_parova_se_cuvaju_i_provjeravaju_reference(self):
        from clonebench.data import CodeRecord

        zapisi = [
            CodeRecord("left", None, "def left(): pass", {}),
            CodeRecord("right", None, "def right(): pass", {}),
        ]
        oznake = [PairLabel("left", "right", 1, "dataset", "MIT")]
        with tempfile.TemporaryDirectory() as direktorij:
            putanja = Path(direktorij) / "pairs.csv"
            write_pair_labels(oznake, putanja)
            self.assertEqual(load_pair_labels(putanja, zapisi), oznake)
            putanja.write_text(
                "left_id,right_id,label,source,license\nleft,missing,1,dataset,MIT\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unknown record"):
                load_pair_labels(putanja, zapisi)

    @patch("clonebench.corpus._download")
    def test_priprema_korpusa_upisuje_zapise_i_oznacene_parove(self, download):
        mbpp_podaci = b"\n".join(
            json.dumps(
                {"task_id": id_zadatka, "code": f"def solve(): return {id_zadatka}"}
            ).encode()
            for id_zadatka in range(1, 4)
        )
        kaggle_podaci = _kaggle_archive(
            [
                ("submission1.py", "submission2.py", 1),
                ("submission2.py", "submission3.py", 0),
            ]
        )
        download.side_effect = [mbpp_podaci, kaggle_podaci]

        with tempfile.TemporaryDirectory() as direktorij:
            putanja_korpusa = Path(direktorij) / "corpus.jsonl"
            putanja_parova = Path(direktorij) / "pairs.csv"
            sazetak = prepare_mixed_corpus(
                output=putanja_korpusa,
                pairs_output=putanja_parova,
                mbpp_count=2,
            )
            zapisi = load_jsonl(putanja_korpusa)
            parovi = load_pair_labels(putanja_parova, zapisi)

        self.assertEqual(sazetak["records"], 5)
        self.assertEqual(sazetak["mbpp_records"], 2)
        self.assertEqual(sazetak["kaggle_records"], 3)
        self.assertEqual(sazetak["kaggle_empty_records_excluded"], 1)
        self.assertEqual(sazetak["pairs_excluded_with_empty_records"], 0)
        self.assertEqual(sazetak["labeled_pairs"], 2)
        self.assertEqual([zapis.record_id for zapis in zapisi[:2]], ["mbpp:1", "mbpp:2"])
        self.assertEqual([par.label for par in parovi].count(1), 1)


if __name__ == "__main__":
    unittest.main()
