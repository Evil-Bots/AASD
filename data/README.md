# Dane testowe

Każdy folder testuje jednego agenta; pytania powiązane ze sobą (np. duplikaty) stoją obok siebie w jednym pliku.
Foldery nie mają wspólnych pytań, więc można uruchamiać je osobno albo razem.

```
data/
├── test1.pdf, test2.pdf   – pierwsze materiały testowe (cały potok)
├── ekstrakcja/            – EXTRACTOR: różne formaty materiałów
├── deduplikacja/          – DEDUPLICATOR: scalanie, konflikty, podobne-ale-różne pytania
├── weryfikacja/           – VERIFIER: obliczenia i zgodność z wykładem
├── wyklady/               – materiał wykładowy (trustedSources) – działa tylko podany po --trusted
├── make_test_data.py      – generuje pliki PDF/PNG (pliki .txt edytuje się ręcznie)
└── run_tests.py           – uruchamia grupy testów jedną komendą
```

## Uruchomienie

Najpierw w osobnym terminalu serwer XMPP: `spade run`. Potem z katalogu projektu:

```bash
python data/run_tests.py                            # wszystkie grupy, każda osobno
python data/run_tests.py deduplikacja weryfikacja   # wybrane grupy
python data/run_tests.py --dry-run                  # tylko wypisuje polecenia
```

Grupy: `podstawowe` (test1.pdf, test2.pdf), `ekstrakcja`, `deduplikacja` (z `--trusted`),
`deduplikacja_bez_weryfikacji` (z `--no-verify`), `weryfikacja` (z `--trusted`).
Wyniki trafiają do `results/tests_<data_godzina>/<grupa>/`, a na końcu skrypt wypisuje podsumowanie każdej grupy.

Pojedynczą grupę można też uruchomić bezpośrednio (wyniki w `results/<data_godzina>/` albo w folderze z `--output-dir`):

```bash
python main.py data/weryfikacja/ --trusted data/wyklady/
python main.py data/deduplikacja/ --trusted data/wyklady/
python main.py data/deduplikacja/ --no-verify --output-dir results/moj_test
```

Kolejność ma znaczenie: najpierw materiały z pytaniami, potem `--trusted data/wyklady/` (wszystko po `--trusted` jest
traktowane jako wykład).

Materiał wykładowy trzeba **podać po `--trusted`** – sam fakt, że leży w `data/wyklady/`, nic nie zmienia
(nazwa folderu jest tylko umowna). `run_tests.py` dopisuje `--trusted data/wyklady/` grupom, które go potrzebują;
przy ręcznym uruchamianiu `main.py` trzeba to zrobić samemu.

Podanie folderu wczytuje tylko pliki leżące bezpośrednio w nim (podfoldery są pomijane).
Po zmianie treści skanów, zrzutów albo wykładu w `make_test_data.py`: `python data/make_test_data.py`.

## Wyniki

Każdy przebieg wykonuje **cały potok** i zapisuje w swoim folderze pięć plików.
Folder z materiałami wybiera tylko wejście – dla danej grupy testów liczy się głównie jeden plik:

| Grupa | Plik | Na co patrzeć |
|---|---|---|
| `ekstrakcja/` | `questions.json` | pytania, `points`, `answer`, `source_file` |
| `deduplikacja/` | `unique_questions.json` | `frequency`, `conflict_with`, na końcu `mergeLog` i `conflicts` |
| `weryfikacja/` (i konflikty z `deduplikacja/`) | `verified_questions.json` | `verdict`, `checked_by`, `answer`, `verification_source`, `alternatives` |
| – | `grouped_questions.json`, `tasks_questions.json` | wyniki ANALYST i QUESTION_CREATOR |

---

## ekstrakcja/ – EXTRACTOR

| Plik | Co sprawdza | Oczekiwany wynik |
|---|---|---|
| `skan.pdf` | skan bez warstwy tekstowej (OCR) | 3 pytania; punkty 2, 3, 2 („(2 pkt)”, „[2p]”) |
| `czat.png` | pytania wplecione w rozmowę na czacie | 3 pytania: HTTPS – 443, ACL – Agent Communication Language, port 22 – SSH |
| `notatki.txt` | plik tekstowy; odpowiedź podana małą literą („c”) | 3 pytania; punkty 1,5 w pytaniu 2 |
| `dwie_strony.pdf` | pytanie przechodzące na następną stronę; pytanie bez odpowiedzi | zad. 3 ma odpowiedź „5 m/s” z drugiej strony; zad. 2 bez odpowiedzi; 4 pytania |

## deduplikacja/ – DEDUPLICATOR

Duplikat to pytanie o podobieństwie embeddingów ≥ θ (0.96). Te same pytania z tą samą odpowiedzią są scalane
(frequency = liczba kopii), a z różnymi odpowiedziami – oznaczane jako konflikt dla VERIFIER.

**`1_scalanie.txt`** – powinno zostać 5 pytań z 11:

| Pytania | Przypadek | Oczekiwany wynik |
|---|---|---|
| 1–2 | literówki („agnet autonomiczy”) | scalone, frequency 2 |
| 3–4 | parafraza („Co to jest” / „Czym jest”) | scalone, frequency 2 |
| 5–6 | te same opcje w innej kolejności; odp. B i D to ta sama treść (UDP) | scalone, **bez konfliktu** |
| 7–8 | druga kopia bez odpowiedzi | scalone, zachowana odpowiedź z pytania 7 |
| 9–11 | trzy kopie z różną numeracją i punktacją | scalone, frequency 3, points 3 |

**`2_konflikty.txt`** – te same pytania z różnymi odpowiedziami; VERIFIER zostawia jedno z każdej pary (4 z 8):

| Pytania | Przypadek | Oczekiwany wynik |
|---|---|---|
| 1–2 | zaznaczona błędna odpowiedź (B – failure) | konflikt → zostaje A) refuse (CheckTrustedSource, wymaga `--trusted`) |
| 3–4 | zadanie obliczeniowe z błędnym wynikiem (16) | konflikt → zostaje 14 (CheckDeterministic) |
| 5–6 | nie da się sprawdzić (brak w wykładzie, to nie obliczenie) | konflikt → jedno pytanie `unconfirmed`, `alternatives`: 1996, 1997 |
| 7–8 | ta sama treść odpowiedzi, inaczej zapisana | konflikt (odpowiedzi porównywane dosłownie) → `unconfirmed` z obiema wersjami |

Z flagą `--no-verify` (`python main.py data/deduplikacja/ --no-verify`) etap VERIFIER jest pomijany: w
`unique_questions.json` i dalej zostają **obie** wersje każdej pary z polem `conflict_with` (8 z 8).

**`3_rozne_pytania.txt`** – podobne, ale różne pytania; **nic nie może zostać scalone ani oznaczone jako konflikt** (8 z 8):

| Pytania | Przypadek |
|---|---|
| 1–2 | negacja: połączeniowy / bezpołączeniowy |
| 3–4 | IPv4 / IPv6 |
| 5–6 | to samo zadanie obliczeniowe z innymi liczbami |
| 7–8 | zalety TCP / zalety UDP |

**`4_rozne_formaty_notatki.txt` + `4_rozne_formaty_zrzut.png`** – te same 2 pytania w notatkach i na zrzucie czatu:
oba scalone między plikami (frequency 2).

## weryfikacja/ – VERIFIER

**`1_obliczenia.txt`** – CheckDeterministic (nie wymaga `--trusted`):

| Pytanie | Odpowiedź w pliku | Oczekiwany wynik |
|---|---|---|
| 1. prędkość 50 m / 5 s | 12 m/s | `corrected` → 10 m/s |
| 2. 50 MB łączem 100 Mb/s | 4 s | `correct` |
| 3. bajty w terabajcie | 1 000 000 000 000 | `correct` (interpretacja dziesiętna; 2⁴⁰ też byłoby poprawne) |
| 4. komunikat co 5 s przez 2 min | 24 | `correct` |
| 5. hosty w sieci /26 (zamknięte) | B) 64 | `corrected` → A) 62 |
| 6. rok RFC 793 | 1981 | nie jest obliczeniem → ocena modelu, `correct` |
| 7. spadek swobodny z 20 m | 4 s | `corrected` → 2 s |

**`2_zgodnosc_z_wykladem.txt`** – CheckTrustedSource (wymaga `--trusted data/wyklady/`):

| Pytanie | Odpowiedź w pliku | Oczekiwany wynik |
|---|---|---|
| 1. performatyw zgody | A) inform | `corrected` → B) agree |
| 2. trzy typy zachowań SPADE | brak | `corrected` – odpowiedź uzupełniona z wykładu |
| 3. jak działa CyclicBehaviour | „jeden raz” (błędnie) | `corrected` – w pętli aż do zatrzymania |
| 4. protokół transportowy XMPP | TCP | `correct` |
| 5. pamięć wirtualna (brak w wykładzie) | poprawna | ocena modelu → `correct` |
| 6. tłumaczenie nazw domenowych (brak w wykładzie) | DHCP (błędnie) | ocena modelu → `unconfirmed`, **odpowiedź bez zmian** (model nie może jej poprawić) |

Bez `--trusted` pytania z tego pliku przechodzą tylko ocenę modelu: odpowiedzi nie są zmieniane.
