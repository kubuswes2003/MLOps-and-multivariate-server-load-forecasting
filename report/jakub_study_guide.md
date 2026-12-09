# Ściąga Jakuba – co zrobiłem w Q2, Q4, Q5, Q7, Q9, Q10

Wszystkie liczby poniżej są policzone na naszych danych (`data/m_3330.csv`), tym samym kodem,
który jest w repo. Jedna minuta przewija się przez cały dokument jako przykład:
**dzień 5, godzina 12:00 od startu śladu** (w kodzie: `pd.Timedelta("5D12h")`).

Droga danych, w skrócie:

```
data/m_3330.csv  (65 044 wierszy, co 10 s)
   │  load_machine()                    data.py        ← przygotowanie (wspólne)
   ▼
tabela minutowa (11 520 minut)
   │  make_lag_features(), make_target()  features.py  ← TY (Q4)
   ▼
X: 32 cechy, y: CPU za minutę
   │  podział w czasie                   dataset.py / split.py ← Carolina (Q6)
   ▼
trening 6555 (dni 0–5) | walidacja 2160 (5–6.5) | test 2129 (6.5–8)
   │  persistence / Ridge / boosting     models.py     ← TY (Q5, Q7)
   │  regression_report()                metrics.py    ← TY (Q9)
   ▼
tables/q9_results.csv, figures/q10_*.png  scripts/models.py ← eksperyment (Q9, Q10)
```

---

## 0. Zanim dane trafią do Ciebie – co dostajesz z `load_machine`

Surowy plik (pierwsze wiersze):

| time_stamp | cpu | mem | net_in | net_out | disk |
|---|---|---|---|---|---|
| 0  | 17 | 92 | 45.21 | 38.1 | 3 |
| 10 | 28 | 91 | 45.21 | 38.1 | 3 |
| 20 | 24 | 91 | 45.21 | 38.1 | 3 |
| … co 10 s … | | | | | |

`load_machine` robi z tego tabelę **minutową** (średnia z 6 pomiarów) i dokłada kolumny:

| minuta | cpu | mem | disk | net_in | net_in_diff | hour | hour_sin | hour_cos |
|---|---|---|---|---|---|---|---|---|
| 0:00 | 23.0 | 91.5 | 3 | 45.210 | NaN | 0.000 | 0.000 | 1.0 |
| 0:01 | 19.5 | 91.5 | 4 | 45.210 | 0.000 | 0.017 | 0.004 | 1.0 |
| 0:02 | 17.3 | 91.3 | 4 | 45.213 | 0.003 | 0.033 | 0.009 | 1.0 |

- `net_in_diff` w pierwszej minucie to NaN – nie ma poprzedniej minuty, od której liczyć różnicę.
- Minut jest 11 520 (8 dni × 1440), ale w **608** z nich nie było żadnego pomiaru (dziury w śladzie)
  → tam `cpu` = NaN.

---

## Q2 – Zmienne objaśniające

**Pytanie:** które zmienne mogą wyjaśniać CPU i czy to przyczyna, czy tylko korelacja?

**Co zrobiliśmy:**
1. Dla każdej zmiennej: przewidywany znak związku i typ (przyczyna / tylko predyktor).
2. Sprawdziliśmy to na danych – korelacja zmiennej w chwili *t* z CPU w chwili *t+1*:

| Zmienna | ρ z CPU(t+1) | Typ | Dlaczego |
|---|---|---|---|
| `cpu` (teraz) | **0.90** | autoregresja | obciążenie trwa minutami |
| `disk` | **0.47** | przyczyna, znak niepewny | zadania wsadowe czytają dysk *i* liczą |
| `hour_cos` / `hour_sin` | **−0.50 / 0.43** | predyktor | rytm dobowy |
| `net_in_diff` | 0.10 | przyczyna (wyprzedza) | żądania przychodzą przed obliczeniami |
| `net_out_diff` | 0.08 | predyktor (skutek) | odpowiedzi wychodzą po obliczeniach |
| `mem` | 0.08 | głównie predyktor | pamięć zostaje zajęta po obliczeniach |

3. Trzy decyzje wynikające z danych (to jest „Twoja” wiedza do obrony):
   - **`mem_gps`, `mkpi` wyrzucone** – istnieją dopiero od dnia 6, czyli w całym treningu ich nie ma.
   - **`net_in`, `net_out` → różnice** – to liczniki (45 → 62 przez 8 dni, nigdy nie maleją).
     Poziom licznika mówi „który to dzień”, a nie „ile ruchu teraz”. Na teście licznik ma wartości,
     których model nigdy nie widział.
   - **Godzina jako sin/cos** – zwykła godzina ma skok 23 → 0, choć to sąsiednie chwile.
     Na kole (sin, cos) 23:00 i 0:00 leżą obok siebie. Korelacja: |−0.50| zamiast |−0.30|.

**Gdzie w kodzie:** lista wejść w `src/server_load/config.py`:
```python
lag_columns = ("cpu", "mem", "disk", "net_in_diff", "net_out_diff")
calendar_columns = ("hour_sin", "hour_cos")
```

**Pułapka na egzaminie:** korelacja ≠ przyczynowość. `net_out` koreluje z CPU, bo jest *skutkiem*
pracy CPU – i mimo to wolno go użyć jako wejście, bo bierzemy wartość z chwili *t* lub wcześniej.

---

## Q4 – Cechy opóźnione (lags) – `src/server_load/features.py`

### Twój kod, linijka po linijce

```python
def make_lag_features(df, columns, lags):
    lagged = {
        f"{col}_lag{k}": df[col].shift(k)
        for col in columns                       # cpu, mem, disk, net_in_diff, net_out_diff
        for k in lags                            # 1, 5, 15, 30, 60
    }                                            # df[col].shift(k) = wartość sprzed k minut
    return pd.concat([df, pd.DataFrame(lagged, index=df.index)], axis=1)
```
(Wersja z pętlą `out[...] = ...` robiła to samo; `concat` jest szybszy przy setkach kolumn.)

`shift(k)` przesuwa kolumnę **w dół** o k wierszy, więc w wierszu 12:00 ląduje wartość z 11:59
(k=1), 11:55 (k=5), 11:45 (k=15), 11:30 (k=30), 11:00 (k=60). To jest przeszłość → **dozwolone**.

```python
def make_target(df, target, horizon_steps):
    return df[target].shift(-horizon_steps).rename(f"{target}_t+{horizon_steps}")
```

`shift(-1)` przesuwa **w górę**, więc w wierszu 12:00 ląduje CPU z 12:01. To przyszłość →
wolno tylko jako **cel** (y), nigdy jako cecha (X). Inaczej to wyciek danych.

### Przykład: minuta 12:00 dnia 5

CPU minuta po minucie od 11:45 do 12:01:
```
11:45 50.3 · 11:46 50.3 · 11:47 50.5 · 11:48 50.7 · 11:49 47.0 · 11:50 48.5 · 11:51 45.7
11:52 43.2 · 11:53 41.5 · 11:54 39.7 · 11:55 42.3 · 11:56 45.5 · 11:57 52.2 · 11:58 44.8
11:59 44.8 · 12:00 49.3 · 12:01 51.0
```

Wiersz dla 12:00 po Twoich funkcjach:

| cpu | cpu_lag1 | cpu_lag5 | cpu_lag15 | mem | disk | disk_lag1 | net_in_diff | hour_sin | hour_cos | **y = cpu(12:01)** |
|---|---|---|---|---|---|---|---|---|---|---|
| 49.3 | 44.8 (11:59) | 42.3 (11:55) | 50.3 (11:45) | 97.3 | 7 | 4 | 0.007 | 0.0 | −1.0 | **51.0** |

Do tego `cpu_lag30` = 46.5 (11:30) i `cpu_lag60` = 53.5 (11:00), i tak samo dla pozostałych zmiennych.
(hour = 12 → kąt = π → sin = 0, cos = −1, czyli „przeciwna strona zegara” niż start śladu.)

### Ile cech i co z brakami
- 5 zmiennych × (teraz + 5 opóźnień) = 30, + `hour_sin`, `hour_cos` = **32 cechy**.
- Z 11 520 wierszy **wyrzucamy 676**: tam, gdzie nie ma CPU teraz (608 dziur) albo nie ma celu
  (minuta później jest dziura). Bez CPU teraz nie ma nawet baseline'u, bez celu nie ma czego oceniać.
- Opóźnienia też czasem wpadają w dziurę: np. `net_in_diff_lag60` brakuje w 6 % wierszy
  treningu. Tych wierszy **nie wyrzucamy** – brak uzupełnia imputer w modelu (patrz Q5).

### Jak wybraliśmy opóźnienia – `scripts/q4_lags.py`
Start: (1, 5, 15) jako rozsądne założenie. Potem test: te same wiersze, ten sam podział, zmieniają
się **tylko** opóźnienia. Wynik w `tables/q4_lags.csv` (RMSE, mniej = lepiej):

| Opóźnienia | Cech | Ridge trening | **Ridge walidacja** |
|---|---|---|---|
| brak | 7 | 5.213 | 4.470 |
| 1 | 12 | 5.141 | 4.453 |
| 1, 5 | 17 | 5.090 | 4.400 |
| 1, 5, 15 | 22 | 5.079 | 4.391 |
| **1, 5, 15, 30, 60** | **32** | 5.066 | **4.375** ← wybrane |
| co minutę 1–15 | 82 | 5.030 | 4.408 |
| co minutę 1–60 | 307 | 4.914 | 4.438 |

Wybieramy najmniejszy błąd na **walidacji** → (1, 5, 15, 30, 60), zapisane w `config.py`.
Pokrywa ostatnią godzinę 32 cechami.

**Bias–wariancja (to jest sedno Q4):**
- Mało opóźnień → model nie widzi dynamiki → błąd na obu zbiorach wyższy (**bias**).
- Dużo opóźnień → błąd treningowy dalej spada (5.21 → 4.91), a walidacyjny **rośnie**
  (4.375 → 4.438) – model dopasowuje się do szumu (**wariancja**, przeuczenie).
- Rzadkie opóźnienia (1, 5, 15, 30, 60) to „kolano”: cały zysk, mało cech.

Dlaczego błąd treningowy > walidacyjny? Trening obejmuje bardzo zaszumiony okres CPU (dni 3.3–4,
widoczny w Q3) – to cecha danych, nie błąd.

---

## Q5 – Baseline i Ridge – `src/server_load/models.py`

### Persistence (baseline)
```python
def persistence_forecast(current_target):
    return current_target.rename("persistence")
```
Prognoza = CPU teraz. Dla 12:00: **ŷ = 49.3**, prawda 51.0, błąd 1.7.
Nic się nie uczy, więc nie ma czego przeuczyć. Każdy model musi to pobić, inaczej jest zbędny.

### Ridge – Twój Pipeline
```python
Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale",  StandardScaler()),
    ("ridge",  Ridge(alpha=alpha)),
])
```

Co robi każdy krok przy `fit` (na treningu) i `predict`:

| Krok | `fit` – uczy się z treningu | `predict` – stosuje | Nasze liczby |
|---|---|---|---|
| **imputer** | medianę każdej cechy | wpisuje ją w miejsce NaN | mediana `cpu` = 41 |
| **scaler** | średnią i odchylenie każdej cechy | z = (x − średnia) / odchylenie | `cpu`: średnia 42.83, odch. 11.77 |
| **ridge** | wagi β minimalizujące błąd + karę | ŷ = β₀ + Σ βᵢ·zᵢ | β₀ = 42.84 |

**Dlaczego Pipeline, a nie osobno?** Bo `fit` widzi tylko trening. Gdybyś policzył medianę
i średnią na wszystkich danych, informacja z walidacji/testu „wyciekłaby” do modelu.

**Dlaczego skalowanie?** Kara Ridge to α·Σβ². Bez skalowania waga cechy w dużych jednostkach
byłaby karana inaczej niż w małych. Po skalowaniu wszystkie cechy są „w tej samej walucie”
(odchylenia standardowe), więc wagi można też porównywać między sobą.

### Czego nauczył się Ridge (wagi w jednostkach odchylenia)

| Cecha | Waga | Co to znaczy |
|---|---|---|
| `cpu` | **+7.0** | zdecydowanie najważniejsze: CPU teraz |
| `mem` | +1.63 | ┐ razem ≈ **zmiana pamięci w ostatniej minucie** |
| `mem_lag1` | −1.44 | ┘ (pamięć rośnie → CPU za minutę wyżej) |
| `cpu_lag1` | +1.51 | CPU minutę temu |
| `cpu_lag5` | +0.96 | CPU 5 min temu |
| `hour_cos`, `hour_sin` | −0.70, +0.66 | rytm dobowy |
| `cpu_lag15`, `cpu_lag30` | +0.42, +0.42 | trend z ostatniego kwadransa / pół godziny |
| `disk` | +0.18 | mało – prawdopodobnie informację o dysku niesie już samo CPU |
| sieć (`net_*_diff`) | ≈ 0.1 | prawie nic |

Ciekawostka do obrony: pamięć sama koreluje słabo (0.08), ale model wykorzystuje jej **zmianę**
(+1.63 teraz, −1.43 minutę temu).

### Co robi α – na naszych danych

| α | Σ\|β\| | waga `cpu` | RMSE walidacja |
|---|---|---|---|
| 0.01 | 16.48 | 7.00 | **4.375** |
| 1 | 16.48 | 7.00 | 4.375 |
| 100 | 16.00 | 6.63 | 4.399 |
| 1 000 | 14.34 | 4.78 | 4.627 |
| 10 000 | 12.19 | 2.01 | 5.814 |

Większe α ściska wagi do zera → model coraz „głupszy” (bias). Do α ≈ 10 nic się nie zmienia,
bo mamy 6555 wierszy na 32 cechy – dane same stabilizują wagi, kara nie ma czego naprawiać.
Wybór α robi `tune_ridge` w `scripts/models.py`: najmniejsze RMSE na **walidacji** → α = 0.01.

### Przykład 12:00
Persistence 49.3, Ridge **48.6**, prawda 51.0. Tu akurat Ridge jest gorszy – pociągnęło go niskie
CPU sprzed 5 min (42.3). Pojedyncze minuty bywają różnie; liczy się średnia po tysiącach minut
(Q9), a tam Ridge wygrywa.

---

## Q7 – Model nieliniowy – `build_gradient_boosting` w `models.py`

```python
Pipeline([("gbm", HistGradientBoostingRegressor(random_state=random_seed, **params))])
```

**Jak działa:** suma wielu małych drzew. Drzewo 1 przewiduje CPU, drzewo 2 uczy się błędów
drzewa 1, drzewo 3 błędów pierwszych dwóch… Każde drzewo to reguły typu
„jeśli `cpu` > 55 i `hour_cos` < −0.5, to +2.1”.

- **Bez imputera i skalera** – HistGB sam obsługuje NaN, a drzewa dzielą po progach, więc skala
  cechy nie ma znaczenia.
- `random_state` = 42 z configu → ten sam wynik przy każdym uruchomieniu.

**Strojenie** (`tune_boosting`, 300 drzew, RMSE na walidacji):

| learning_rate | max_depth | RMSE walidacja |
|---|---|---|
| **0.03** | **3** | **4.430** ← wybrane |
| 0.03 | 6 | 4.468 |
| 0.1 | 3 | 4.474 |
| 0.1 | 6 | 4.590 |

- `learning_rate` – jak mocno każde drzewo poprawia poprzednie (mały = ostrożnie).
- `max_depth` – jak skomplikowane reguły (głębokość 6 = do 6 warunków naraz).
- Głębsze / szybsze → gorzej na walidacji = **przeuczenie**.

**Dlaczego nie pobił Ridge'a (4.430 vs 4.375)?** Związek jest głównie liniowy („CPU za minutę ≈ CPU
teraz + trochę trendu”). Drzewa mają przewagę przy progach i nasyceniu – a CPU na tej maszynie
nigdy nie przekracza 90 %, więc nasycenia nie ma. Drzewa przybliżają prostą linię „schodkami”,
co kosztuje trochę dokładności.

Przykład 12:00: boosting **49.2** (prawda 51.0).

---

## Q9 – Porównanie – `src/server_load/metrics.py`

### Twój kod
```python
pred = pd.Series(np.asarray(y_pred), index=y_true.index)   # wyrównanie do indeksu y_true
mask = y_true.notna() & pred.notna()                       # oceniamy tylko pełne pary
if not mask.any():
    raise ValueError(...)                                  # nie ma czego oceniać → błąd
yt, yp = y_true[mask], pred[mask]
rmse = sqrt(mean_squared_error(yt, yp))
return {"MAE": ..., "RMSE": rmse, "R2": ..., "NRMSE": rmse / yt.std()}
```

### Co znaczy każda miara (z błędami e = prawda − prognoza)

| Miara | Wzór | Jak czytać |
|---|---|---|
| **MAE** | średnia \|e\| | „przeciętnie mylę się o tyle punktów %” |
| **RMSE** | √(średnia e²) | jak MAE, ale duże błędy liczą się mocniej (kwadrat) |
| **R²** | 1 − Σe² / Σ(y − ȳ)² | jaki % zmienności CPU wyjaśnia model (1 = idealnie) |
| **NRMSE** | RMSE / odch. std. prawdy | < 1 → lepiej niż zgadywanie średniej |

### Wyniki (`tables/q9_results.csv`)

| Model | MAE val | RMSE val | R² val | MAE test | RMSE test | R² test | NRMSE test |
|---|---|---|---|---|---|---|---|
| Persistence | 3.456 | 4.595 | 0.853 | 3.526 | 4.798 | 0.768 | 0.482 |
| Ridge (α=0.01) | **3.414** | **4.375** | **0.867** | **3.473** | **4.626** | **0.784** | **0.464** |
| HistGB | 3.488 | 4.430 | 0.863 | 3.537 | 4.655 | 0.781 | 0.467 |

**Jak to czytać:**
1. Ridge wygrywa **wszystkie** miary na walidacji i na teście. Model wybrany na walidacji
   zachował przewagę na teście → wybór był uczciwy.
2. Zysk względem persistence: RMSE −4 %, MAE tylko −1–2 % → Ridge zmniejsza głównie **duże
   błędy**; typowe małe błędy ma podobne.
3. **Ranking zależy od miary** (pytanie Q9!): na teście boosting ma gorsze MAE niż persistence
   (3.537 vs 3.526), ale lepsze RMSE (4.655 vs 4.798), bo RMSE mocniej karze duże pomyłki.
4. Test jest trochę gorszy niż walidacja u wszystkich – inne dni, inne obciążenie.
5. NRMSE 0.46: błąd to 46 % naturalnej zmienności CPU (odch. std. na teście = 9.96).

**Dlaczego wybieramy po RMSE, a nie MAE?** Modele uczą się, minimalizując błąd kwadratowy,
więc RMSE to ta sama miara. Persistence nie bierze udziału w wyborze – to punkt odniesienia.

---

## Q10 – Prognoza vs. prawda + analiza błędów

Pliki: `figures/q10_scatter.png`, `figures/q10_pred_vs_true_time.png` (model: Ridge, zbiór testowy).

**Co pokazuje scatter** (oś x prawda, oś y prognoza, przerywana linia = idealna prognoza):
- Chmura leży wzdłuż przekątnej → model jest dobrze skalibrowany. Średni błąd (bias) = **+0.41**
  punktu, czyli prawie zero.
- Ale chmura jest „płaska”: nachylenie 0.79 zamiast 1. **Szczyty są zaniżane:** gdy prawdziwe
  CPU > 65 % (50 minut), model myli się średnio o **7.7** w dół. Gdy CPU < 35 %, zawyża średnio
  o 2.1. To „ciągnięcie do średniej” – model nie wierzy w skrajne wartości.

**Gdzie są największe błędy** – 5 najgorszych minut testu:

| Dzień | Prawda | Ridge | CPU minutę wcześniej |
|---|---|---|---|
| 7.244 | 79.2 | 55.9 | 56.8 |
| 6.630 | 64.7 | 43.0 | 41.7 |
| 7.824 | 67.2 | 47.5 | 50.7 |
| 7.384 | 74.0 | 55.5 | 57.7 |
| 7.675 | 54.7 | 37.1 | 37.2 |

Wszystkie to **nagłe skoki w górę** o 17–23 punkty w jedną minutę. Model przewiduje „mniej więcej
jak teraz”, więc skoku nie widzi. Korelacja |błędu| z wielkością skoku = **0.82** – prawie cały
duży błąd to nieprzewidywalne skoki. Połowa błędów < 2.7 punktu, 90 % < 7.6; tylko 90 z 2129
minut (4 %) ma błąd > 10 punktów.

Dni 7.24–7.38 to dzienny szczyt (patrz Q3). Błędy są też większe w pierwszej ćwiartce doby, gdy
obciążenie rośnie do szczytu (MAE 3.9 vs 3.3 w ostatniej ćwiartce).

**Wniosek do raportu:** model dobrze śledzi poziom i rytm dobowy, ale nie przewiduje nagłych skoków
i zaniża szczyty. Żeby to poprawić, potrzebne byłyby informacje *wyprzedzające* skok (np. kolejka
przychodzących zadań), których w danych nie ma.

---

## Pytania kontrolne (zakryj odpowiedź i sprawdź się)

1. Co robi `shift(5)`, a co `shift(-1)`? Dlaczego drugie wolno tylko w celu?
2. Ile mamy cech (32) i skąd ta liczba? Ile wierszy wyrzucamy i dlaczego?
3. Po co imputer i scaler są *w* Pipeline? Co by się stało, gdyby nie były?
4. Co robi α? Dlaczego u nas prawie nic nie zmienia?
5. Dlaczego `mem` ma dużą wagę, choć słabo koreluje z CPU?
6. Czym różni się MAE od RMSE? Dlaczego boosting przegrywa z persistence w MAE, a wygrywa w RMSE?
7. Dlaczego boosting nie pobił Ridge'a? Co pokazuje, że głębokie drzewa się przeuczają?
8. Jak wybraliście opóźnienia 1, 5, 15, 30, 60? Gdzie w tabeli widać bias, a gdzie wariancję?
9. Gdzie model myli się najbardziej i dlaczego?
10. Dlaczego test używamy tylko raz?
