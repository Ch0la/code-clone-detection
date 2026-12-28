# Code Clone detekcija

## 1. Opis zadatka

Cilj projekta je pronalaženje Python koda koji je sličan unesenom kodu, čak i kada se nazivi promjenljivih ili izgled koda razlikuju. Program prikazuje moguće kandidate za poređenje i omogućava pregled njihovog izvornog koda.

## 2. Tehnologije i alati

- **Python 3.10 ili noviji** i **Tkinter** za aplikaciju i grafički interfejs.
- **CodeBERT**, pomoću biblioteka PyTorch i Transformers, za pretvaranje koda u vektore koji predstavljaju njegovo značenje.
- **Qdrant** za čuvanje vektora i pronalaženje sličnih primjera.
- **Docker Desktop** i Docker Compose za pokretanje Qdranta.
- **FP32 i INT8** predstavljaju dva načina prikaza vektora: INT8 koristi manje precizne brojeve i može smanjiti potrebnu memoriju, ali rezultati pretrage mogu se razlikovati od FP32.

## 3. Uputstvo za korištenje

Potrebni su Git, Python 3.10 ili noviji s podrškom za Tkinter, Docker Desktop i internet veza za početno preuzimanje potrebnih komponenti.

1. Preuzmi projekat i u PowerShellu otvori njegov direktorij:

   ```powershell
   git clone https://github.com/Ch0la/code-clone-detection.git
   cd code-clone-detection
   ```

2. Napravi virtuelno okruženje i instaliraj zavisnosti:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e .
   ```

3. Pokreni Docker Desktop i sačekaj da bude spreman. Zatim iz direktorija projekta pokreni:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\start-demo.ps1
   ```

Skripta pokreće Qdrant, priprema podatke za pretragu i otvara aplikaciju. Prvo pokretanje može trajati duže zbog preuzimanja Docker slike i modela te obrade podataka.

U aplikaciji su dostupne sljedeće kartice:

- **Pretraga** — unesi ispravan Python kod i klikni „Pretraži FP32 i INT8“. Izborom kandidata možeš pogledati njegov kod i detalje.
- **Demo preimenovanja** — izaberi primjer i klikni „Preimenuj i pretraži“ da vidiš kako pretraga reaguje na promijenjene nazive.
- **Rezultati** — pregledaj ranije sačuvane rezultate poređenja.
- **Ponovni benchmark** — pokreni novo poređenje FP32 i INT8 pretrage; po želji uključi i dodatno poređenje FP32 na disku.

## 4. Kako radi

CodeBERT pretvara uneseni kod i primjere iz skupa podataka u vektore. Qdrant zatim u odvojenim FP32 i INT8 kolekcijama pronalazi kandidate čiji su vektori slični vektoru unesenog koda.

Nakon pretrage program dodatno poredi strukturu vraćenih kandidata pomoću Python AST-a, koji predstavlja kod kroz njegove sastavne dijelove. Završni skor kombinuje sličnost koju vraća Qdrant i strukturnu sličnost; kandidati se ponovo rangiraju zasebno za FP32 i INT8. Ova dodatna provjera ne obuhvata primjere koje Qdrant nije vratio.

Benchmark poredi konfiguracije Qdrant pretrage i njihove zahtjeve za memorijom; ne mjeri cijeli postupak pretrage sa dodatnim AST poređenjem. Poređenje FP32 i INT8 ne razlikuje se samo po preciznosti vektora nego i po načinu njihovog čuvanja.

## 5. Očekivani rezultati

Nakon pretrage prikazuju se odvojene liste za FP32 i INT8, sa završnim skorom, Qdrant skorom i izvorom pronađenih primjera. Prikazuju se samo kandidati čiji je završni skor **strogo veći od 60%**; ako ih nema, program prikazuje odgovarajuću poruku. Izborom rezultata možeš pregledati kod i detalje kandidata.

Skor je pomoć pri pronalaženju sličnog koda, a ne dokaz plagijata ili dokaz da dva programa rade isto. Rezultate je potrebno ručno pregledati.
