"""Tkinter demonstracija pronalazenja kandidata za slicnost."""

from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk
from typing import Any, Callable

from .ast_rerank import rerangiraj
from .benchmark import _qdrant_client, run_benchmark, save_result
from .data import load_jsonl, load_pair_labels
from .demo import (
    MODEL, PAROVI, PODACI, formatiraj_rezultat, preimenovana_varijanta,
    pretrazi, provjeri_kod, rang_originala, ucitaj_kes,
)
from .embeddings import CodeBertEmbedder

POZADINA = "#f1f5f9"
POVRSINA = "#ffffff"
TAMNA = "#10243d"
PLAVA = "#2563a6"
NARANDZASTA = "#b45309"
ZELENA = "#166534"
KOD = "#f5f8fc"


def _formatiraj_zavrsni(skor: float) -> str:
    tekst = f"{skor * 100:.2f}%"
    return ">60.00%" if skor > 0.60 and tekst == "60.00%" else tekst


class Demonstracija:
    def __init__(self, prozor: tk.Tk, url: str) -> None:
        self.prozor = prozor
        self.url = url
        self.zapisi = load_jsonl(PODACI)
        self.red: queue.Queue = queue.Queue()
        self.model: CodeBertEmbedder | None = None
        self.zauzeto = False
        self.poslednji: dict[str, Any] | None = None
        self.prozor.title("Code Clone Detekcija — demonstracija")
        self.prozor.geometry("1200x860")
        self.prozor.minsize(850, 600)
        self._podesi_stil()
        okvir = ttk.Frame(prozor, padding=(12, 0, 12, 12))
        okvir.pack(fill="both", expand=True)
        zaglavlje = tk.Frame(okvir, bg=TAMNA, padx=16, pady=10)
        zaglavlje.pack(fill="x", pady=(0, 10))
        tk.Label(zaglavlje, text="Code Clone Detekcija", bg=TAMNA, fg="white",
                 font=("Segoe UI", 18, "bold")).pack(anchor="w")
        self.status = tk.StringVar(value="Učitavanje CodeBERT modela u pozadini...")
        self.traka_statusa = tk.Label(okvir, textvariable=self.status, bg="#e2e8f0", fg=TAMNA,
                                      anchor="w", padx=10, pady=6, font=("Segoe UI", 9))
        self.traka_statusa.pack(side="bottom", fill="x", pady=(8, 0))
        self.kartice = ttk.Notebook(okvir)
        self.kartice.pack(fill="both", expand=True)
        self.pretraga = ttk.Frame(self.kartice, padding=10)
        self.preimenovanje = ttk.Frame(self.kartice, padding=10)
        self.rezultati = ttk.Frame(self.kartice, padding=10)
        self.benchmark = ttk.Frame(self.kartice, padding=10)
        for kartica, naziv in ((self.pretraga, "Pretraga"), (self.preimenovanje, "Demo preimenovanja"),
                               (self.rezultati, "Rezultati"), (self.benchmark, "Ponovni benchmark")):
            self.kartice.add(kartica, text=naziv)
        self._napravi_pretragu()
        self._napravi_preimenovanje()
        self._napravi_rezultate()
        self._napravi_benchmark()
        self._pokreni_posao(lambda: CodeBertEmbedder(MODEL), self._model_spreman)
        self.prozor.after(100, self._obradi_red)

    def _podesi_stil(self) -> None:
        self.prozor.configure(bg=POZADINA)
        stil = ttk.Style(self.prozor)
        stil.theme_use("clam")
        stil.configure(".", font=("Segoe UI", 10), background=POZADINA, foreground=TAMNA)
        stil.configure("TNotebook", background=POZADINA, borderwidth=0)
        stil.configure("TNotebook.Tab", padding=(15, 8), background="#e2e8f0", foreground="#475569")
        stil.map("TNotebook.Tab", background=[("selected", POVRSINA)], foreground=[("selected", PLAVA)])
        stil.configure("Primarno.TButton", background=PLAVA, foreground="white",
                       borderwidth=0, padding=(14, 8), font=("Segoe UI", 10, "bold"))
        stil.map("Primarno.TButton", background=[("active", "#1d4d7f"), ("disabled", "#94a3b8")])
        for vrsta, boja in (("fp32", PLAVA), ("int8", NARANDZASTA)):
            stil.configure(f"{vrsta}.Treeview", background=POVRSINA, fieldbackground=POVRSINA,
                           foreground=TAMNA, rowheight=27, borderwidth=0)
            stil.map(f"{vrsta}.Treeview", background=[("selected", boja)], foreground=[("selected", "white")])
        stil.configure("Treeview.Heading", background="#e8eef5", foreground=TAMNA,
                       relief="flat", font=("Segoe UI", 9, "bold"))
        stil.map("Treeview.Heading", background=[("active", "#dae5f0")])

    def _status(self, tekst: str, stanje: str = "neutralno") -> None:
        pozadina, boja = {
            "neutralno": ("#e2e8f0", TAMNA),
            "uspjeh": ("#dcfce7", ZELENA),
            "greska": ("#fee2e2", "#991b1b"),
        }[stanje]
        self.status.set(tekst)
        self.traka_statusa.configure(bg=pozadina, fg=boja)

    @staticmethod
    def _polje_koda(roditelj: Any, **opcije: Any) -> scrolledtext.ScrolledText:
        return scrolledtext.ScrolledText(roditelj, bg=KOD, fg=TAMNA, insertbackground=TAMNA,
                                         relief="flat", padx=10, pady=8,
                                         font=("Consolas", 10), **opcije)

    def _napravi_pretragu(self) -> None:
        ttk.Label(self.pretraga, text="Unesite Python kod i pronađite kandidate:").pack(anchor="w")
        self.unos = self._polje_koda(self.pretraga, height=4)
        self.unos.pack(fill="x", pady=5)
        self.unos.insert("1.0", "def total(values):\n    return sum(values)\n")
        ttk.Button(self.pretraga, text="Pretraži FP32 i INT8", style="Primarno.TButton", command=self._trazi).pack(anchor="w")
        sadrzaj = ttk.Frame(self.pretraga)
        sadrzaj.pack(fill="both", expand=True)
        sadrzaj.columnconfigure(0, weight=1)
        sadrzaj.rowconfigure(0, weight=1, uniform="rezultati")
        sadrzaj.rowconfigure(2, weight=1, uniform="rezultati")
        kolone = ttk.Frame(sadrzaj)
        kolone.grid(row=0, column=0, sticky="nsew")
        for indeks in range(2):
            kolone.columnconfigure(indeks, weight=1, uniform="kolone")
        kolone.rowconfigure(0, weight=1)
        self.liste: dict[str, ttk.Treeview] = {}
        self.prazne_liste: dict[str, tk.StringVar] = {}
        for indeks, vrsta in enumerate(("fp32", "int8")):
            okvir = ttk.Frame(kolone, padding=4)
            okvir.grid(row=0, column=indeks, sticky="nsew", padx=4)
            boja = PLAVA if vrsta == "fp32" else NARANDZASTA
            tk.Label(okvir, text=vrsta.upper(), bg=boja, fg="white", anchor="w",
                     padx=9, pady=5, font=("Segoe UI", 10, "bold")).pack(fill="x")
            tabela = ttk.Treeview(okvir, columns=("id", "final", "score", "source"), show="headings",
                                 height=4, style=f"{vrsta}.Treeview")
            tabela.tag_configure("par", background=POVRSINA)
            tabela.tag_configure("nepar", background="#edf3f9")
            for ime, naslov, sirina in (("id", "ID", 180), ("final", "Završni (%)", 105),
                                       ("score", "Qdrant (%)", 130), ("source", "Izvor", 120)):
                tabela.heading(ime, text=naslov)
                tabela.column(ime, width=sirina)
            prazno = tk.StringVar(value="")
            ttk.Label(okvir, textvariable=prazno, wraplength=400).pack(side="bottom", anchor="w", fill="x")
            self.prazne_liste[vrsta] = prazno
            tabela.pack(fill="both", expand=True)
            tabela.bind("<<TreeviewSelect>>", lambda dogadjaj, v=vrsta: self._detalji(v))
            self.liste[vrsta] = tabela
        ttk.Label(sadrzaj, text="Izabrani kandidat i porijeklo:").grid(row=1, column=0, sticky="w")
        self.detalj = self._polje_koda(sadrzaj, height=8)
        self.detalj.grid(row=2, column=0, sticky="nsew")

    def _napravi_preimenovanje(self) -> None:
        ttk.Label(self.preimenovanje, text="Izaberite zapis; identifikatori se preimenuju AST transformacijom.").pack(anchor="w")
        self.izbor = ttk.Combobox(self.preimenovanje, values=[z.record_id for z in self.zapisi], state="readonly")
        self.izbor.pack(fill="x", pady=5)
        self.izbor.current(0)
        ttk.Button(self.preimenovanje, text="Preimenuj i pretraži", style="Primarno.TButton", command=self._trazi_varijantu).pack(anchor="w")
        self.rang = tk.StringVar(value="Rang originala biće prikazan nakon pretrage.")
        ttk.Label(self.preimenovanje, textvariable=self.rang).pack(anchor="w", pady=8)
        self.varijanta = self._polje_koda(self.preimenovanje)
        self.varijanta.pack(fill="both", expand=True)

    def _napravi_rezultate(self) -> None:
        self.fajlovi = sorted(Path("results").glob("*.json"))
        self.izbor_rezultata = ttk.Combobox(self.rezultati, values=[str(p) for p in self.fajlovi], state="readonly")
        self.izbor_rezultata.pack(fill="x")
        self.izbor_rezultata.bind("<<ComboboxSelected>>", self._prikazi_rezultate)
        self.podaci_rezultata = tk.StringVar(value="")
        ttk.Label(self.rezultati, textvariable=self.podaci_rezultata,
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=10)
        red = ttk.Frame(self.rezultati)
        red.pack(fill="x")
        self.kartice_rezultata: dict[str, tk.StringVar] = {}
        for vrsta, boja in (("fp32", PLAVA), ("int8", NARANDZASTA)):
            panel = tk.Frame(red, bg=POVRSINA, highlightbackground="#d9e3ed", highlightthickness=1)
            panel.pack(side="left", fill="both", expand=True, padx=(0, 8))
            tk.Label(panel, text=vrsta.upper(), bg=boja, fg="white", anchor="w", padx=12,
                     pady=8, font=("Segoe UI", 11, "bold")).pack(fill="x")
            vrednost = tk.StringVar(value="Nema podataka")
            tk.Label(panel, textvariable=vrednost, bg=POVRSINA, fg=TAMNA, anchor="nw",
                     justify="left", padx=12, pady=12, font=("Segoe UI", 10)).pack(fill="both", expand=True)
            self.kartice_rezultata[vrsta] = vrednost
        self.dodatni_rezultat = tk.StringVar(value="")
        ttk.Label(self.rezultati, textvariable=self.dodatni_rezultat, justify="left").pack(anchor="w", pady=10)
        ciljni = str(Path("results/mixed-corpus-final.json"))
        if self.fajlovi:
            vrednosti = [str(p) for p in self.fajlovi]
            self.izbor_rezultata.current(vrednosti.index(ciljni) if ciljni in vrednosti else 0)
            self._prikazi_rezultate()

    def _napravi_benchmark(self) -> None:
        ttk.Label(self.benchmark, wraplength=950, text=(
            "Benchmark koristi provjereni keš vektora i privremene Qdrant kolekcije."
        )).pack(anchor="w", pady=8)
        self.disk = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.benchmark, text="Uključi FP32 na disku (dodatno poređenje)", variable=self.disk).pack(anchor="w")
        ttk.Button(self.benchmark, text="Pokreni benchmark", style="Primarno.TButton", command=self._benchmark).pack(anchor="w", pady=8)
        self.izvestaj_benchmark = self._polje_koda(self.benchmark, wrap="word")
        self.izvestaj_benchmark.pack(fill="both", expand=True)

    def _pokreni_posao(self, posao: Callable, uspesno: Callable) -> None:
        if self.zauzeto:
            messagebox.showinfo("Sačekajte", "Druga operacija je još u toku.")
            return
        self.zauzeto = True
        def izvrsi() -> None:
            try:
                self.red.put((uspesno, posao(), None))
            except Exception as greska:
                self.red.put((uspesno, None, greska))
        threading.Thread(target=izvrsi, daemon=True).start()

    def _obradi_red(self) -> None:
        try:
            while True:
                uspesno, vrednost, greska = self.red.get_nowait()
                self.zauzeto = False
                if greska is not None:
                    self._status("Greška — provjerite poruku.", "greska")
                    messagebox.showerror("Greška", f"{greska}\n\nProvjerite Docker Desktop i Qdrant; "
                                         "za preuzimanje modela potrebna je internet veza. "
                                         "Pokušajte ponovo pokrenuti .\\start-demo.ps1.")
                else:
                    uspesno(vrednost)
        except queue.Empty:
            pass
        self.prozor.after(100, self._obradi_red)

    def _model_spreman(self, model: CodeBertEmbedder) -> None:
        self.model = model
        self._status("Model je spreman. Za pretragu Qdrant mora biti pokrenut i indeksiran.", "uspjeh")

    def _pretrazi_kod(self, kod: str) -> dict[str, Any]:
        provjeri_kod(kod)
        if self.model is None:
            raise RuntimeError("Model nije učitan; ponovo pokrenite aplikaciju.")
        vektor = self.model.encode([kod])[0]
        klijent = _qdrant_client(self.url)
        try:
            return rerangiraj(kod, pretrazi(klijent, vektor))
        finally:
            klijent.close()

    def _trazi(self) -> None:
        kod = self.unos.get("1.0", "end")
        if self.zauzeto:
            messagebox.showinfo("Sačekajte", "Druga operacija je još u toku.")
            return
        self._status("Pretraga je u toku...")
        self._pokreni_posao(lambda: self._pretrazi_kod(kod), self._prikazi_pretragu)

    def _prikazi_pretragu(self, rezultat: dict[str, Any]) -> None:
        self.poslednji = rezultat
        self.detalj.delete("1.0", "end")
        for vrsta, tabela in self.liste.items():
            tabela.delete(*tabela.get_children())
            self.prazne_liste[vrsta].set(
                "" if rezultat[vrsta]["results"] else "Nema kandidata sa završnim skorom iznad 60%."
            )
            for indeks, kandidat in enumerate(rezultat[vrsta]["results"]):
                ocena = kandidat["score"]
                tabela.insert("", "end", iid=str(indeks), values=(kandidat["record_id"],
                             _formatiraj_zavrsni(kandidat["final_score"]), f"{ocena * 100:.2f}%",
                             kandidat["provenance"].get("source", "N/A")),
                             tags=("par" if indeks % 2 == 0 else "nepar",))
        odbaceni = [
            f"{vrsta.upper()} {stavka['record_id']}: {stavka['reason']}"
            for vrsta in ("fp32", "int8") for stavka in rezultat[vrsta]["ast_rejected"]
        ]
        if odbaceni:
            self._status("Pretraga završena — neki kandidati su odbijeni zbog AST greške.", "greska")
            messagebox.showwarning("AST analiza — odbijeni kandidati", "\n".join(odbaceni))
        else:
            self._status("Pretraga završena.", "uspjeh")

    def _detalji(self, vrsta: str) -> None:
        izbor = self.liste[vrsta].selection()
        if not izbor or self.poslednji is None:
            return
        kandidat = self.poslednji[vrsta]["results"][int(izbor[0])]
        self.detalj.delete("1.0", "end")
        self.detalj.insert("1.0", f"ID: {kandidat['record_id']}\nGrupa: {kandidat['clone_group']}\n"
                           f"Završni: {_formatiraj_zavrsni(kandidat['final_score'])} | "
                           f"Qdrant kosinus: {kandidat['score'] * 100:.2f}% | "
                           f"Ograničeni kosinus za heuristiku: {kandidat['normalized_cosine'] * 100:.2f}% | "
                           f"AST: {kandidat['ast_score'] * 100:.2f}%\n"
                           f"AST komponente: {json.dumps(kandidat['ast_components'], ensure_ascii=False)}\n"
                           f"Porijeklo: {json.dumps(kandidat['provenance'], ensure_ascii=False)}\n\n"
                           f"{kandidat['code']}")

    def _trazi_varijantu(self) -> None:
        if self.zauzeto:
            messagebox.showinfo("Sačekajte", "Druga operacija je još u toku.")
            return
        zapis = self.zapisi[self.izbor.current()]
        try:
            kod = preimenovana_varijanta(zapis.code)
        except ValueError as greska:
            messagebox.showerror("Greška", str(greska))
            return
        self.varijanta.delete("1.0", "end")
        self.varijanta.insert("1.0", kod)
        self._status("Pretraga preimenovane varijante...")
        def prikazi(rezultat: dict[str, Any]) -> None:
            rangovi = []
            for vrsta in ("fp32", "int8"):
                pozicija = rang_originala(rezultat, zapis.record_id, vrsta)
                rang = str(pozicija) if pozicija is not None else "nije među prikazanim kandidatima"
                rangovi.append(f"{vrsta.upper()}: {rang}")
            self.rang.set("Rang originala — " + " | ".join(rangovi))
            self._prikazi_pretragu(rezultat)
        self._pokreni_posao(lambda: self._pretrazi_kod(kod), prikazi)

    def _prikazi_rezultate(self, dogadjaj: Any = None) -> None:
        try:
            podaci = json.loads(Path(self.izbor_rezultata.get()).read_text(encoding="utf-8"))
            self.podaci_rezultata.set(f"Model: {podaci['model']}  |  Zapisa: {podaci['records']}  |  K: {podaci['k']}")
            for vrsta, promenljiva in self.kartice_rezultata.items():
                red = podaci["configurations"][vrsta]
                opoziv = red["recall_at_k"]
                opoziv_tekst = "N/A" if opoziv is None else f"{opoziv:.4f}"
                promenljiva.set(f"Recall@{podaci['k']}:  {opoziv_tekst}\n\n"
                                f"Medijana:  {red['median_ms']:.2f} ms\n"
                                f"p95:  {red['p95_ms']:.2f} ms\n\n"
                                f"Qdrant heap:  {red['collection_ram_bytes']:,} B\n"
                                f"Qdrant cache:  {red['collection_cached_bytes']:,} B")
            procena = podaci.get("comparison", {}).get("estimated_vector_payload_reduction_percent")
            tekst = f"Procijenjeno smanjenje samih vektora: {procena:.1f}%" if procena is not None else ""
            if Path(self.izbor_rezultata.get()).name in ("mixed-corpus-final.json", "mixed-corpus-rerun.json"):
                tekst += ("\nINT8 Recall@10 u dosadašnjim ponavljanjima: 0.8540–0.9007; "
                          "završni izvještaj je jedno pokretanje.")
            if "fp32_disk" in podaci["configurations"]:
                disk = podaci["configurations"]["fp32_disk"]
                opoziv = disk["recall_at_k"]
                tekst += f"\nFP32 na disku — Recall: {'N/A' if opoziv is None else f'{opoziv:.4f}'}, medijana: {disk['median_ms']:.2f} ms"
            self.dodatni_rezultat.set(tekst)
        except (OSError, ValueError, KeyError, TypeError) as greska:
            self.podaci_rezultata.set(f"Nije moguće pročitati izvještaj: {greska}")
            self.dodatni_rezultat.set("")
            for promenljiva in self.kartice_rezultata.values():
                promenljiva.set("Nema podataka")

    def _benchmark(self) -> None:
        if self.zauzeto:
            messagebox.showinfo("Sačekajte", "Druga operacija je još u toku.")
            return
        disk = self.disk.get()
        self._status("Benchmark je u toku...")
        def izvrsi() -> tuple[Path, dict[str, Any]]:
            niz = ucitaj_kes(self.zapisi)
            parovi = load_pair_labels(PAROVI, self.zapisi)
            rezultat = run_benchmark(self.zapisi, niz, MODEL, url=self.url, pair_labels=parovi,
                                     include_fp32_disk=disk)
            putanja = Path("results") / f"gui-run-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
            save_result(rezultat, putanja)
            return putanja, rezultat
        def prikazi(ishod: tuple[Path, dict[str, Any]]) -> None:
            putanja, rezultat = ishod
            self.izvestaj_benchmark.delete("1.0", "end")
            self.izvestaj_benchmark.insert("1.0", f"Sačuvano: {putanja}\n\n{formatiraj_rezultat(rezultat)}")
            vrednosti = list(self.izbor_rezultata["values"])
            vrednosti.append(str(putanja))
            self.izbor_rezultata["values"] = vrednosti
            self._status(f"Benchmark završen: {putanja}", "uspjeh")
        self._pokreni_posao(izvrsi, prikazi)


def pokreni(url: str = "http://localhost:6333") -> None:
    prozor = tk.Tk()
    Demonstracija(prozor, url)
    prozor.mainloop()
