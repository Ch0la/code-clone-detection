# Evaluacija kvaliteta pretrage

## Zaključak

Zadržan je `microsoft/codebert-base` s postojećim mean poolingom i indeksima.
Isprobani model [CodeCloneDetection-ModernBERT-Owl][model] nije dovoljno
pouzdan za zamjenu: na izdvojenim Python primjerima sva četiri suprotna
programa dobila su viši skor od odgovarajuće parafraze. Njegov rezultat na
jednom označenom skupu ne garantuje kvalitet za proizvoljan Python kod.
Nijedan model nije kalibrisan za procenat funkcionalne sličnosti. GUI zato
prikazuje sirovi skor, bez izmišljenog praga ili oznake pouzdanog poklapanja.
I dalje prikazuje najbliže kandidate i kad kvalitet nije poznat.

## Podaci i metoda

- Koristi se svih 287 eksplicitnih Kaggle oznaka (97 pozitivnih, 190
  negativnih), sa 173 neprazna zapisa. Neoznačeni parovi nisu negativni.
  Komponente grafa svih označenih veza razdvojene su deterministički po
  najmanjem ID-u: razvojni skup ima 168 parova (62/106), testni 119 (35/84);
  nijedan zapis ili označena veza ne prelazi granicu. Komponente nisu nužno
  nezavisni zadaci, a Kaggle podaci nisu reprezentativni za sve MBPP zapise.
- Osam malih ručno pripremljenih grupa sadrži original, preimenovanje,
  parafrazu i različitu operaciju. Razvojne su sabiranje/oduzimanje,
  minimum/maksimum, parni/neparni i suprotni uslovi. Izdvojene testne grupe
  su množenje/dijeljenje, redoslijed sortiranja, `any`/`all` i
  lista/skup. Grupe su odvojene, ali pojedine vrste operacija slične su u oba
  dijela; ovo je mali dijagnostički skup, ne statistički reprezentativan
  test. Nijedan od ovih programa niti kod korpusa nije izvršavan.
- Korisnikov upit i `mbpp:266` služe kao već poznati negativni dijagnostički
  par, ne kao nezavisan test. Nisu korišteni za podešavanje praga.
- CodeBERT koristi postojeći provjereni keš i normalizovani mean pooling.
  Kandidat koristi CLS pooling naveden u kartici modela i 256 tokena, jednako
  kao postojeći sistem. Oba modela koriste lokalnu CPU inferenciju.
  Kandidat je Apache-2.0, revizija
  `95276fdfd28daf66635f69d2a270bd93d0e38dcb`, 768 dimenzija, oko 607 MB
  težina; podešen je na BigCloneBench, pa prenos na Python treba provjeriti.
  Učitavanje koristi `safetensors` i `trust_remote_code=False`.

## Rezultati

Na testnih 119 označenih Kaggle parova, AUC razdvajanja pozitivnih i
negativnih parova bio je **0,8531** za CodeBERT i **0,6908** za kandidata.
Kod rangiranja samo među eksplicitno označenim susjedima, MRR je bio 0,9392
naspram 0,8722, a P@1 0,8958 naspram 0,7917. Recall@10 je u oba slučaja 1,
ali označeni skup susjeda je mali, pa ta vrijednost nije puna korpusna
evaluacija. Razvojni AUC iznosio je 0,7360 odnosno 0,6876.

Na malom testnom skupu oba modela su u sve četiri grupe dali viši skor
negativnom primjeru nego parafrazi. Kandidat je u razvojnoj grupi
sabiranje/oduzimanje bio ispravan, ali je pogriješio u ostale tri.
Za korisnikov par direktni kosinus je bio 0,975723 (CodeBERT) odnosno
0,774366 (kandidat): promjena skale sama po sebi ne dokazuje bolje
razumijevanje.

Za oba modela indeksirano je istih 207 evaluacijskih zapisa u zasebne
privremene Qdrant kolekcije (173 označena Kaggle + 34 dijagnostička zapisa).
Testni upiti su samo zapisi s poznatim pozitivnim parom; među preostalim
rezultatima su i neoznačeni kandidati.

| Model i indeks, prvo pokretanje | Recall@10, 48 testnih upita | MRR@10 |
|---|---:|---:|
| CodeBERT FP32 | 0,9549 | 0,8866 |
| CodeBERT INT8 | 0,9167 | 0,6083 |
| Kandidat FP32 | 0,9792 | 0,7754 |
| Kandidat INT8 | 0,9722 | 0,8049 |

Kandidat ovdje ima veći Recall@10 i bolji INT8 MRR, ali niži FP32 MRR,
slabije razdvajanje označenih parova i ne rješava nijednu od četiri testne
suprotnosti. Promjene se ne svode na kvantizaciju. Korisnikov par u tim
kolekcijama imao je FP32/INT8 skorove 0,975723/0,976456 za CodeBERT i
0,774366/0,776215 za kandidata.

U drugom pravljenju istih privremenih indeksa FP32 rezultati bili su isti,
ali INT8 testni Recall@10/MRR@10 promijenio se na 0,7708/0,5551 za
CodeBERT i 0,9861/0,7820 za kandidata; korisnikov INT8 skor bio je
0,974991 odnosno 0,776215. Ta varijabilnost ograničava zaključke o INT8 i
treba je dodatno istražiti; iz ova dva pokretanja nije utvrđen uzrok.

U stvarnoj pretrazi svih 823 zapisa testni Recall@10/MRR@10 postojećeg
CodeBERT indeksa iznosio je 0,9549/0,8866 (FP32) i 0,9306/0,7242 (INT8).
Kod korisnikovog upita najviši rezultat bio je `mbpp:405` sa 0,9876/0,9924;
`mbpp:266` nije bio u top 10. U stvarnom GUI toku preimenovani `mbpp:266`
takođe nije vratio original u top 10 ni u FP32 ni u INT8. To je konkretan
neuspjeh postojećeg rješenja, ne dokaz da preimenovanje uopšte radi pouzdano.

Odvojeni puni benchmark sa svih 823 zapisa i svih 287 oznaka trajao je 46,2 s.
Recall@10 je bio 0,9440 (FP32) i 0,8933 (INT8); medijana upita
29,84/29,27 ms, p95 33,77/32,82 ms. Qdrantova procjena rezidentne memorije
vektorskih komponenti (heap + cache) bila je 67.251.169/3.179.027 bajtova,
ne ukupni RSS procesa. Mjeri se pretraga iz prethodno izračunatih vektora,
bez vremena embeddinga. Originalni završni izvještaji nisu prepisani.

Kandidat je za učitavanje i kodiranje 207 zapisa na CPU-u u ovom pokretanju
trebao oko 216 s. Qdrant upiti nad 207 zapisa imali su medijane otprilike
14–31 ms, zavisno od konfiguracije, uz lokalni HTTP; to nije vrijeme
embeddinga. Potrošnja memorije modela nije izmjerena. Ovi brojevi nisu
prenosivi na druga računala.

## Pokušaj klasifikatora parova

Naknadno je lokalno ispitan
[`4luc/codebert-code-clone-detector`](https://huggingface.co/4luc/codebert-code-clone-detector),
revizija `0ca4f9f3ee8177f7856d69c812e131fd94732f98`. Kartica navodi MIT
licencu za model; prije redistribucije zasebno provjeriti uslove osnovnog
CodeBERT modela i korištenih podataka. Riječ je o RoBERTa klasifikatoru koji
prima oba isječka u jednom ulazu. Dokumentovani postupak pripreme jednog
skupa za treniranje koristi Python primjere i preimenovanje prve funkcije;
kartica ne razjašnjava potpuno porijeklo i ograničenja podataka konkretnog
checkpointa. Nisu korišteni udaljeni Python moduli: učitane su lokalne
`safetensors` težine uz `trust_remote_code=False`, provjerene SHA-256
vrijednosti `35fbe6bc95fab936ae1cfb11f3826fbe5aa63c59846d48e1e93571f7a40ee799`.
Kod za upite nije poslan van računara.

Za probu je ime prve funkcije normalizovano u `method_name`, oba isječka su
ograničena na po 255 tokena i zatim spojena. Kompaktno uklanjanje paddinga
upoređeno je s dokumentovanim paddingom na jednom paru; najveća razlika
logita bila je 0,0000192. Rangiranje koristi razliku logita klase klon i
neklon, bez proglašavanja softmaxa kalibrisanom vjerovatnoćom. Obrada imena
i ovaj mali uzorak ne garantuju ispravno ponašanje za proizvoljan Python.

Na istim izdvojenim Kaggle komponentama AUC klasifikatora iznosio je 0,3361
naspram 0,8531 za izvorni kosinus. Na 27 usmjerenih upita sa poznatim
pozitivnim susjedom, MRR među označenim susjedima bio je 0,5951 naspram
0,9198 za kosinus. Na četiri izdvojene ručno pripremljene grupe
klasifikator je u dvije rangirao negativni primjer iznad parafraze; u dvije
je negativni primjer rangirao iznad preimenovanog originala. Korisnikov
poznati negativni par dobio je razliku logita -8,3815, ali taj pojedinačni
uspjeh ne poništava ostale promašaje.

Za kompletnu pretragu ispitano je 48 testnih upita nad svih 823 zapisa:
klasifikator je ponovo rangirao samo top 10 kandidata dobijenih iz Qdranta.
Recall@10 kandidata bio je 0,9549 FP32 i 0,9306 INT8, a MRR@10 se promijenio
sa **0,8866 na 0,2310** za FP32 i sa **0,7242 na 0,1987** za INT8. Reranker
ne mijenja skup top 10 ni njegov Recall@10. Neoznačeni parovi nisu tretirani
kao potvrđeni neklonovi; MRR se odnosi samo na pronalaženje poznatih
pozitivnih parova. Recall@50 kandidata na ovim istim označenim upitima bio
je 1,0 za oba indeksa, ali original preimenovanog `mbpp:266` nije se našao
ni među prvih 100 u stvarnom upitu. Reranker ne može vratiti kandidata koji
nije dobio.

Na CPU-u Ryzen 3 5425U sa dvije radne niti, 865 različitih parova obrađeno
je grupno za 619,5 s (1.231,2 s procesorskog vremena); najveći zabilježeni
radni skup cijelog Python procesa iznosio je oko 920 MB. U zasebnoj probi
jednog upita sa po 10 kandidata, prvo rerangiranje trajalo je 59,3 s, a
naredna tri 1,96–2,14 s; mjerenja uključuju obradu ulaza i jako zavise od
dužine koda i uslova na računaru. Qdrant upiti u toj probi trajali su
5,8–20,0 ms, bez embeddinga i rerankiranja. Zbog velikog pada MRR-a,
neriješenih tvrdih negativnih primjera i dodatnog troška, klasifikator nije
ugrađen i postojeći indeksi i izvještaji nisu promijenjeni.

## Ponovno pokretanje

Iz korijena projekta, sa aktivnim Qdrantom i instaliranim zavisnostima:

```powershell
$env:PYTHONPATH = 'src'
$izlaz = Join-Path $env:TEMP ('clonebench-eval-' + [guid]::NewGuid())
.\.venv\Scripts\python.exe experiments\evaluate_similarity.py baseline $izlaz
.\.venv\Scripts\python.exe experiments\evaluate_similarity.py candidate $izlaz
.\.venv\Scripts\python.exe experiments\compare_qdrant_models.py $izlaz
```

Kandidat zahtijeva Transformers s podrškom za ModernBERT (najmanje 4.48),
oko 607 MB preuzimanja i dovoljno slobodne memorije. Preuzimaju se samo javne
datoteke modela; korisnički kod ne šalje se mrežom. Skripte ne prepisuju
postojeće vektore u izlaznom direktoriju ni postojeće benchmark izvještaje.
Druga skripta privremeno pravi i zatim briše samo vlastite Qdrant kolekcije.
Vrijednosti mogu blago varirati zbog numerike i indeksiranja.

[model]: https://huggingface.co/Shuu12121/CodeCloneDetection-ModernBERT-Owl
