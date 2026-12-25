# Code Clone detekcija

## Pokretanje
1. Pokreni Docker Desktop.
2. Otvori PowerShell u folderu projekta.
3. Pokreni:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\start-demo.ps1
   ```

Skripta pokreće Qdrant, priprema pretragu i otvara GUI. Prvo pokretanje može potrajati dok se preuzmu potrebni model i podaci.

## FP32 i INT8
FP32 čuva vrijednosti vektora kao 32-bitne brojeve s pokretnim zarezom i daje precizniji prikaz.

INT8 ih kvantizuje u 8-bitne cijele brojeve, što može smanjiti memoriju potrebnu za vektore, ali poneki rezultat pretrage može biti drugačiji. Ovo poređenje se odnosi na vektore u Qdrantu, ne na ukupnu memoriju cijele aplikacije.

## Korištenje
U kartici „Pretraga“ izaberi model, unesi ispravan Python kod i klikni „Pretraži FP32 i INT8“. Rezultati prikazuju pronađene primjere i skor za obje varijante Qdrant pretrage. Možeš otvoriti kod rezultata i uporediti ga sa svojim.

## Kako čitati skor
Skor je rezultat sličnosti vektora pomnožen sa 100. Nije procenat plagijata niti dokaz da dva programa rade isto. Veliki skor je samo razlog da se kodovi dodatno pregledaju; model može pogriješiti, a INT8 skor može biti i veći od 100.
