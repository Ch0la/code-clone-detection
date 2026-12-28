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
U kartici „Pretraga“ unesi ispravan Python kod i klikni „Pretraži FP32 i INT8“. Rezultati prikazuju pronađene primjere i skor za obje varijante Qdrant pretrage. Možeš otvoriti kod rezultata i uporediti ga sa svojim.

## Kako čitati skor
Qdrant prvo vraća do 10 kandidata za svaku listu; lokalna Python AST analiza upoređuje samo njihov kod s upitom. FP32 i INT8 ostaju odvojeni. Izvorni Qdrant kosinus je prikazan nepromijenjen (pomnožen sa 100, pa INT8 može biti i iznad 100%).

Privatni prototip rangira po heuristici `0.55 * clamp(kosinus, 0, 1) + 0.45 * AST` i prikazuje samo vrijednosti strogo veće od 0.60, prije zaokruživanja prikaza; vrijednost neposredno iznad praga se prikazuje kao `>60.00%`. Samo za računanje završnog skora kosinus ispod 0 svodi se na 0, a iznad 1 na 1; detalji prikazuju i ograničeni i neizmijenjeni izvorni kosinus.

Osnovni AST skor je ponderisani Dice koeficijent multiskupova: struktura čvorova i njihovih veza 30%, kontrolni tok 15%, operatori 25%, pozivi 15% i povratni izrazi 15%. Prazna osobina na obje strane daje 1. Kada postoje anotacije na odgovarajućim pozicijama s obje strane, AST je 90% osnovni skor i 10% udio sintaksno identičnih anotacija; inače se koristi samo osnovni skor. Porede se eksplicitne anotacije argumenata, povratnih vrijednosti i dodjela s vrijednošću, po redoslijedu funkcija i dodjela; tipovi se ne izvode, ne upoređuju se semantički niti se odsutne anotacije kažnjavaju. Samostalne anotacije bez dodjele se ignorišu. Imena korisničkih identifikatora se inače zanemaruju; za pozive se razlikuju ugrađene funkcije, a ostali pozivi po obliku. Literali povratnih izraza se porede doslovno. Sintaksno neispravan, prazan ili ne-tekstualan kod kandidata, kao i kod koji prekorači dubinu parsiranja, odbacuje se; ID i razlog se prikazuju bez prekida ostalih kandidata.

Težine su ručno odabrane, nisu naučene ni kalibrisane. CodeBERT samo generiše embeddinge; nije pairwise AST model. Završni skor nije vjerovatnoća plagijata niti procenat funkcionalne ekvivalencije. Različiti kodovi mogu dobiti visok skor, a klonovi biti propušteni, uključujući one koje Qdrant nije vratio. Potreban je ljudski pregled.
