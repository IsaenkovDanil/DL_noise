# DL_noise — шум в разметке: влияние, компенсация, аудит

Курсовой проект ИППИ РАН, курс «Основные методы кластеризации и распознавания», **проект 5**.
Автор — Исаенков Данил, 2026.

> **Вопрос.** Насколько ошибки в метках вредят нейросети, что помогает с ними бороться и можно ли
> находить неверные метки автоматически?
>
> **Ответ в одном абзаце.** На CIFAR-10 случайный шум снижает точность ResNet-18 почти линейно
> (−6 п.п. на каждые +20% ошибок), а систематический и человеческий — ещё на ~5 п.п. сильнее.
> Лучший приём обучения — **mixup** (+4…+6 п.п.). Но лучше всего работает **очистка данных
> независимой моделью CLIP**: она находит ошибки на 11–32 п.п. точнее, чем loss самой сети, и
> поднимает точность до уровня всего на 1.4–3 п.п. ниже обучения на идеально чистых метках.
> Аудит CIFAR-100 нашёл реальные ошибки разметки и дубликаты между train и test с разными метками.

![Итоговое сравнение всех подходов](results/slides/slide_overview.png)

---

## Содержание

1. [Что исследуется](#что-исследуется)
2. [Установка эксперимента](#установка-эксперимента)
3. [Результаты](#результаты)
4. [Быстрый старт](#быстрый-старт)
5. [Воспроизведение по этапам](#воспроизведение-по-этапам)
6. [Запуск на Kaggle](#запуск-на-kaggle)
7. [Структура репозитория](#структура-репозитория)
8. [Ограничения](#ограничения)
9. [Литература](#литература)

---

## Что исследуется

| # | Вопрос | Как проверяется |
|---|---|---|
| 1 | Насколько шум в метках ухудшает качество и когда сеть начинает запоминать ошибки? | CIFAR-10, искусственный шум 0–60%, метрики запоминания по эпохам |
| 2 | Какие приёмы обучения помогают и почему? | CE, label smoothing, mixup, SCE, ранняя остановка — 3 запуска на вариант |
| 3 | Портит ли зашумлённая валидация выбор модели? *(гипотеза из диплома)* | Выбор эпохи по чистой и по шумной валидации в одном запуске + формула |
| 4 | Можно ли находить ошибочные метки автоматически? | Фильтр по loss против аудита CLIP; переобучение на очищенных данных |
| 5 | Есть ли ошибки и дубликаты в «чистом» датасете? | Слепой аудит CIFAR-100 с ручной проверкой |

Работа идёт от контролируемого эксперимента (сами портим метки и знаем правду) к реальному
человеческому шуму (CIFAR-10N) и к слепому аудиту (CIFAR-100).

---

## Установка эксперимента

| | |
|---|---|
| **Данные** | CIFAR-10: 45 000 train / 5 000 validation (фиксированное разбиение, `SPLIT_SEED=0`) / 10 000 test (всегда чистый) |
| **Модель** | ResNet-18 с нуля, первая свёртка 3×3 с шагом 1, без max-pool (под картинки 32×32) |
| **Обучение** | 30 эпох, SGD (momentum 0.9, Nesterov), lr 0.1 OneCycle, weight decay 5e-4, batch 256, random crop + flip, mixed precision |
| **Повторы** | 3 запуска (seed 0, 1, 2) для основных вариантов, в таблицах — среднее ± std |
| **Железо** | Kaggle T4, около 11 GPU-часов на все серии |

### Виды шума

| Шум | Что происходит | Доля неверных меток |
|---|---|---|
| **Симметричный** (`sym`) | с вероятностью η метка меняется на любой из 9 других классов | η |
| **Асимметричный** (`asym`) | с вероятностью η путаются похожие классы: truck→automobile, bird→airplane, deer→horse, cat↔dog | η/2 (затронута половина классов) |
| **Человеческий** (CIFAR-10N) | реальные ответы разметчиков: `aggre` (голосование), `random1` (один человек), `worse` (худший из трёх) | 9% / 17% / 40% |

Валидация зашумляется так же, как обучение (столбцы `val_noisy_*`), — как в реальной жизни.

### Что логируется каждую эпоху

Так как мы знаем, какие метки испорчены, можно измерить запоминание напрямую:

- $\mathrm{Acc}_{\text{clean}}$ — точность на чистых обучающих примерах;
- $\mathrm{Acc}_{\text{noisy}\to\text{true}}$ — доля испорченных примеров, где сеть вопреки метке называет **истинный** класс;
- $\mathrm{Mem}_{\text{wrong}}$ — доля испорченных примеров, где сеть повторяет **навязанную ошибку**;
- точность на чистой и на зашумлённой валидации, точность на тесте.

---

## Результаты

### 1. Вред от шума

![Точность от доли шума](results/slides/slide_acc_vs_noise.png)

| Шум | Доля ошибок | Тест, % |
|---|---|---|
| без шума | 0% | **92.8** |
| sym 20% | 20% | 86.7 |
| sym 40% | 40% | 80.9 |
| sym 60% | 60% | 74.5 |
| asym 40% | 20% | 81.1 |
| CIFAR-10N worse | 40% | 76.2 ± 0.4 |

- Случайный шум вредит почти линейно: **≈ −6 п.п. на каждые +20%** ошибок. Даже при 60% ошибок сеть даёт 74.5%: верный класс по-прежнему самый частый в каждом классе (40% против 6.7% у любого неверного).
- **Систематический шум вреднее**: при тех же 20% ошибок asym даёт 81.1 против 86.7 у sym. Все ошибки согласованы и тянут границу решения в одну сторону.
- **Человеческий шум тоже вреднее случайного**: 76.2 против 80.9 при 40% ошибок.

### 2. Сеть сначала учится, потом запоминает

![Запоминание на 100 эпохах](results/slides/slide_memorization_long.png)

Контрольный запуск на 100 эпох (sym 40%): первые ~35 эпох сеть учит закономерности и почти не
повторяет ошибки; затем доля выученных ошибок растёт до **98%**, а точность на тесте падает с
**79.1% (эпоха 24) до 63.2%**. Это совпадает с наблюдениями Arpit et al. (2017) и Zhang et al. (2017).

### 3. Методы обучения при 40% шума

![Сравнение методов](results/slides/slide_methods_bars.png)

| Метод | Идея | sym 40% | asym 40% | CIFAR-10N worse |
|---|---|---|---|---|
| CE | обычная кросс-энтропия | 81.0 ± 0.7 | 82.0 ± 1.2 | 76.2 ± 0.4 |
| label smoothing, ε=0.1 | цель 0.91 вместо 1 | 81.8 ± 0.4 | 81.8 ± 0.4 | — |
| SCE, α=0.1, β=1 | CE + ограниченная обратная CE | **86.2 ± 0.5** | 82.5 ± 0.3 | 81.7 ± 0.1 |
| **mixup, α=1** | учим на смесях пар картинок и меток | 85.8 ± 0.4 | **85.9 ± 0.2** | **82.6 ± 0.5** |

- **Mixup — лучший и самый стабильный**: +4.0…+6.4 п.п. к CE на всех видах шума, выученных ошибок в 2–5 раз меньше.
- **SCE работает только против случайного шума** (+5.2 на sym, +0.5 на asym): обратная CE гасит примеры, с которыми сеть *не согласна*, а систематическую ошибку сеть выучивает как правило.
- **Label smoothing** почти не помогает: цель всё равно указывает на неверный класс.

Функции потерь:

$$
\mathcal{L}_{\text{CE}} = -\ln p_{\tilde y}(x), \qquad
\mathcal{L}_{\text{SCE}} = \alpha\,\mathcal{L}_{\text{CE}} + \beta\,\underbrace{\bigl(-\textstyle\sum_c p_c(x)\ln q_c\bigr)}_{\text{RCE},\ \ln 0 \to \ln 10^{-4}}, \qquad
\tilde x = \lambda x_i + (1-\lambda) x_j,\ \lambda \sim \mathrm{Beta}(1,1)
$$

### 4. Гипотеза: зашумлённая валидация и выбор модели

При симметричном шуме точность по шумным меткам — линейная растущая функция настоящей точности
(пока $\eta < 0.9$), поэтому лучшая эпоха по шумной валидации совпадает с лучшей по чистой:

$$
\mathrm{Acc}_{\text{noisy}} = (1-\eta)\,\mathrm{Acc} + \frac{\eta}{9}\,(1-\mathrm{Acc}) = \frac{\eta}{9} + \Bigl(1 - \frac{10}{9}\eta\Bigr)\mathrm{Acc}.
$$

![Проверка формулы](results/slides/slide_noisy_val_check.png)

| asym 40%, 3 запуска | остановка по чистой валидации | остановка по шумной валидации |
|---|---|---|
| CE | 83.2 ± 0.2 | 82.2 ± **3.2** |
| label smoothing | 84.5 ± 0.5 | 82.8 ± 0.9 |

**Гипотеза подтвердилась:** при случайном шуме шумная валидация безопасна (точки ложатся на линию
формулы с точностью ~1 п.п.), а при систематическом шуме выбор эпохи становится ненадёжным —
у CE разброс вырастает в 14 раз, у label smoothing потеря 1.7 п.п. во всех трёх запусках.

### 5. Поиск ошибок: loss самой сети против CLIP

**Фильтр по loss (small-loss trick):** берём $\ell_i = -\ln p_{\tilde y_i}(x_i)$ на эпохе 10,
выкидываем долю $\eta_{\text{total}}$ примеров с наибольшим loss и учимся заново.

![Фильтр по loss](results/slides/slide_filtering.png)

**Аудит CLIP ViT-B/16** (без дообучения): два независимых сигнала несогласия с меткой.

$$
s_{\text{knn}}(i) = 1 - \frac{1}{10}\sum_{j \in \mathcal{N}_{10}(i)} \mathbb{I}[\tilde y_j = \tilde y_i], \qquad
s_{\text{clip}}(i) = 1 - \mathrm{softmax}_c\bigl(100\, v_i^\top u_c\bigr)_{\tilde y_i}, \qquad
S(i) = \tfrac12\bigl(s_{\text{knn}} + s_{\text{clip}}\bigr)
$$

где $v_i$ — эмбеддинг картинки, $u_c$ — эмбеддинг текста «a photo of a {class}.».

| Precision (выкидываем истинную долю шума) | loss, эп. 10 | соседи | CLIP | **соседи + CLIP** | ROC AUC | ошибок в топ-100 |
|---|---|---|---|---|---|---|
| sym 40% | 86% | 94% | 94% | **97%** | 0.995 | 100 |
| asym 40% | 49% | 59% | 79% | **81%** | 0.963 | 73 |
| CIFAR-10N worse | 79% | 88% | 91% | **92%** | 0.985 | 100 |
| CIFAR-10N aggre | — | 80% | 68% | **81%** | 0.980 | 100 |

![Топ-10 подозреваемых](results/slides/slide_suspects_top10.png)

Loss самой сети ломается на систематическом шуме (precision 49%): сеть выучивает «40% птиц — самолёты»,
и loss чистых и испорченных птиц сливается. CLIP нашей разметки не видел, поэтому его не обманывает
систематика.

### 6. Итог: очистка данных против методов обучения

| Тест, % | sym 40% | asym 40% | CIFAR-10N worse | шума осталось |
|---|---|---|---|---|
| CE (без защиты) | 81.0 | 82.0 | 76.2 ± 0.4 | 40 / 20 / 40% |
| mixup (лучший метод обучения) | 85.8 | 85.9 | 82.6 ± 0.5 | 40 / 20 / 40% |
| фильтр по loss, эпоха 10 | 81.1 | 79.5 | 78.8* | 9 / 13 / 14% |
| **фильтр CLIP** | **88.8\*** | **87.8\*** | **86.6 ± 0.1** | 2 / 5 / 5% |
| фильтр CLIP + mixup | — | — | 87.6* | 5% |
| оракул (только чистые метки) | 90.2* | 90.8* | 88.8* | 0% |

\* — один запуск (seed 0); остальное — среднее ± std по 3 запускам.

**Вывод:** при зашумлённой разметке выгоднее очистить данные независимой предобученной моделью,
чем усложнять функцию потерь. Очистка с CLIP: +6…+10 п.п. к CE, +2…+4 к mixup, на 1.4–3 п.п.
ниже оракула.

### 7. Слепой аудит CIFAR-100

**Ошибки разметки.** S(i) посчитан для всех 50 000 обучающих картинок; 50 самых подозрительных
проверены вручную.

| Вердикт | Число | Примеры |
|---|---|---|
| метка неверна | **12 (24%)** | «seal» — акула (#18910), «leopard» — тигр (#24861), «porcupine» — черепаха (#41790) |
| неоднозначно | 16 (32%) | «forest» с поездом (#25563), неразборчивые кадры |
| метка верна | 22 (44%) | трудный ракурс: жук сверху похож на яблоко (#31134) |

![Ручная проверка CIFAR-100](results/slides/slide_review_gallery.png)

Среди 50 случайных картинок ошибок было бы 1–3 (в CIFAR-100 их ≈ 6%, Northcutt et al., 2021),
так что ручная проверка по списку аудита в 4–8 раз эффективнее.

**Дубликаты train ↔ test.** Для каждой тестовой картинки — ближайшая обучающая по CLIP
($\mathrm{sim}_{\max}$) и попиксельная разница ($\mathrm{MAE}_{\text{pix}}$).

- **15** тестовых картинок совпадают с обучающими ($\mathrm{MAE}_{\text{pix}} < 0.02$, из них 10 — ровно), и у **8 из них метки разные**: seal/otter ×3, baby/girl ×2, worm/snake ×2, willow/oak ×1.

![Копии с разными метками](results/slides/slide_dup_conflicts.png)

- Простой порог по сходству не работает: $\mathrm{sim}_{\max} \ge 0.95$ у 55% теста. Поэтому хвост ≥ 0.975 разбит на 4 диапазона, в каждом вручную проверено 12 случайных пар:

| Диапазон $\mathrm{sim}_{\max}$ | Картинок | Дубликатов из 12 | Оценка |
|---|---|---|---|
| ≥ 0.990 | 60 | 11 (92%) | 55 |
| 0.985–0.990 | 113 | 6 (50%) | 57 |
| 0.980–0.985 | 264 | 3 (25%) | 66 |
| 0.975–0.980 | 439 | 2 (17%) | 73 |
| **итого** | **876** | 48 пар | **≈ 251 (≥ 2.5% теста)** |

Оценка снизу (95%-интервал ≈ 1.4–3.7%); в ciFAIR (Barz & Denzler, 2020) более тщательным методом
нашли ≈ 10% дубликатов в тесте CIFAR-100.

---

## Быстрый старт

```bash
git clone https://github.com/IsaenkovDanil/DL_noise.git
cd DL_noise
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py --epochs 30 --seed 0 --out results/runs/baseline_seed0
```

CIFAR-10 и CIFAR-100 скачиваются в `data/` при первом запуске. Метки CIFAR-10N скачиваются из
репозитория авторов (`UCSC-REAL/cifar-10-100n`, файл `CIFAR-10_human.pt`); их `clean_label`
сверяется с метками torchvision.

Все графики строятся из сохранённых логов **без повторного обучения**: каждый запуск пишет
`config.json`, `log.csv` (по эпохам), `summary.json` и `labels.npz` (метки и маска шума).
Скрипты серий пропускают уже готовые запуски.

---

## Воспроизведение по этапам

### Этап 1. Обучение без шума

| Что | Команда | Результат |
|---|---|---|
| обучение | `python src/train.py --epochs 30 --seed 0 --out results/runs/baseline_seed0` | 92.8% на тесте |
| график | `python src/plot_curves.py results/runs/baseline_seed0 --out results/stage1_baseline_curves.png` | кривые обучения |

### Этап 2. Влияние доли и вида шума

| Что | Команда | Результат |
|---|---|---|
| серия sym 0/20/40/60%, asym 20/40% | `bash scripts/stage2.sh` | `results/runs/{sym,asym}*_seed0/` |
| таблица и графики | `python src/plot_noise.py` | `results/stage2_*.png`, `results/stage2_table.csv` |

### Этап 3. Методы компенсации

| Что | Команда | Результат |
|---|---|---|
| CE / LS / mixup / SCE × sym, asym × 3 сида | `bash scripts/stage3.sh` | `results/runs/stage3/` |
| длинный запуск CE, sym 40%, 100 эпох | `bash scripts/stage3_long.sh` | `results/runs/long/` |
| таблица ± std и графики | `python src/summarize_methods.py` | `results/stage3_table.csv`, `results/stage3_methods.png` |

Ранняя остановка считается по логам: эпоха с лучшей чистой валидацией и эпоха с лучшей шумной.

### Этап 4. Фильтр по loss

| Что | Команда | Результат |
|---|---|---|
| исходный запуск с loss каждого примера, фильтрация, переобучение (эпоха 10 × 3 сида, последняя эпоха, оракул) | `bash scripts/stage4.sh` | `results/runs/stage4/` |
| анализ | `python src/analyze_filtering.py` | `results/stage4_filtering.png`, `results/stage4_filtering_table.csv` |

Выкидывается известная доля шума (40% для sym, 20% для asym) с наибольшим loss; при переобучении
метки те же, меняется только сид модели.

### Этап 5. Человеческий шум CIFAR-10N

| Что | Команда | Результат |
|---|---|---|
| aggre / random1 / worse; CE, mixup, SCE на worse × 3 сида; фильтр на worse; фильтр по классам | `bash scripts/stage5.sh` | `results/runs/stage5/` |
| человек против синтетики, матрицы путаницы | `python src/analyze_c10n.py` | `results/stage5_vs_synthetic.*`, `results/stage5_confusion.png` |
| методы на worse | `python src/summarize_methods.py --runs results/runs/stage5/methods --prefix stage5` | `results/stage5_table.csv`, `results/stage5_methods.png` |
| фильтр на worse | `python src/analyze_filtering.py --runs results/runs/stage5/filter --baseline results/runs/stage5/methods --prefix stage5` | `results/stage5_filtering.*` |

### Этап 6. Аудит с CLIP

| Что | Команда | Результат |
|---|---|---|
| эмбеддинги CLIP ViT-B/16 | `python src/embed.py --dataset cifar10` и `--dataset cifar100` | `results/embeddings/*.npz` (не в git) |
| проверка детектора на CIFAR-10 | `python src/audit.py --emb results/embeddings/cifar10_clip_b16.npz --labels <run>/labels.npz --prefix stage6_cifar10_<noise>` | `results/stage6_cifar10_*_detector_eval.csv` |
| аудит CIFAR-100 + дубликаты | `python src/audit.py --emb results/embeddings/cifar100_clip_b16.npz --duplicates --prefix stage6_cifar100` | `results/stage6_cifar100_*` |
| страница ручной проверки | `python src/make_review_page.py` → открыть `results/stage6_review.html` → сохранить `results/stage6_review_verdicts.csv` | вердикты |
| итоги проверки | `python src/summarize_review.py` | `results/stage6_review_summary.csv`, галерея |
| переобучение на очищенных метках | `bash scripts/stage6_retrain.sh` | `results/runs/stage6/` |
| итоговое сравнение | `python src/plot_overview.py` | `results/overview_all_approaches.png`, `results/overview_table.csv` |
| графики для слайдов (на русском) | `python src/plot_slides.py` | `results/slides/*.png` |

<details>
<summary>Какие запуски подставлять в <code>&lt;run&gt;</code> для проверки детектора</summary>

| Шум | `<run>` |
|---|---|
| sym 40% | `results/runs/stage4/source_sym0.4_seed0` |
| asym 40% | `results/runs/stage4/source_asym0.4_seed0` |
| CIFAR-10N worse | `results/runs/stage5/filter/source_c10n-worse_seed0` |
| CIFAR-10N aggre | `results/runs/stage5/rates/ce_c10n-aggre_seed0` |

</details>

---

## Запуск на Kaggle

Настройки ноутбука: Accelerator **GPU T4** (или P100), Internet **On**. Можно подключить CIFAR-10
как Input — любая папка `cifar-10-batches-py` внутри `/kaggle/input` находится автоматически.

```python
%cd /kaggle/working
!rm -rf DL_noise
!git clone https://github.com/IsaenkovDanil/DL_noise.git
%cd DL_noise
!bash scripts/stage6_retrain.sh
!zip -r /kaggle/working/stage6_runs.zip results/runs/stage6
```

Запускать через **Save Version → Save & Run All (Commit)**, чтобы результаты из `/kaggle/working`
сохранились в Output версии.

---

## Структура репозитория

```text
DL_noise/
├── src/
│   ├── common.py              данные, разбиение, аугментации, модель, оценка
│   ├── noise.py               симметричный и асимметричный шум
│   ├── losses.py              SCE и выбор функции потерь
│   ├── train.py               обучение, лог каждой эпохи в CSV
│   ├── filtering.py           отбор по loss, precision/recall, ROC AUC
│   ├── embed.py               эмбеддинги CLIP для картинок и текстов
│   ├── audit.py               аудит соседи + CLIP, проверка детектора, дубликаты
│   ├── make_review_page.py    HTML-страница для ручной проверки
│   ├── summarize_review.py    итоги ручной проверки
│   ├── summarize_methods.py   таблица методов (среднее ± std)
│   ├── analyze_filtering.py   анализ фильтра по loss
│   ├── analyze_c10n.py        человеческий шум против синтетического
│   ├── plot_curves.py         кривые одного запуска
│   ├── plot_noise.py          графики этапа 2
│   ├── plot_overview.py       итоговое сравнение подходов
│   ├── plot_slides.py         русские графики для презентации
│   ├── look_at_data.py        примеры картинок датасета
│   └── benchmark.py           замер скорости
├── scripts/                   серии запусков по этапам (stage2.sh … stage6_retrain.sh)
├── results/                   графики, таблицы, логи запусков
│   └── slides/                графики для слайдов
└── requirements.txt
```

---

## Ограничения

- Одна архитектура (ResNet-18) и 30 эпох; 100 эпох — только контрольный запуск CE.
- Гиперпараметры методов взяты из статей без подбора — иначе пришлось бы подбирать по шумной валидации.
- При фильтрации доля шума считалась известной; в реальной задаче её нужно оценивать.
- Один запуск: оракул, фильтр CLIP на sym и asym, CLIP + mixup, фильтр по loss на worse.
- Ручная проверка CIFAR-100 — один разметчик; сходство CLIP на увеличенных 32×32 — грубая мера.

**Что можно сделать дальше:** оценивать долю шума (смесь распределений по loss), исправлять метки
вместо удаления, сравнить с Co-teaching, DivideMix и ELR, искать дубликаты через DINOv2 и
перцептивные хеши.

---

## Литература

- Arpit et al. *A Closer Look at Memorization in Deep Networks.* ICML 2017.
- Zhang et al. *Understanding Deep Learning Requires Rethinking Generalization.* ICLR 2017.
- Zhang et al. *mixup: Beyond Empirical Risk Minimization.* ICLR 2018.
- Ghosh, Kumar, Sastry. *Robust Loss Functions under Label Noise for Deep Neural Networks.* AAAI 2017.
- Wang et al. *Symmetric Cross Entropy for Robust Learning with Noisy Labels.* ICCV 2019.
- Patrini et al. *Making Deep Neural Networks Robust to Label Noise: a Loss Correction Approach.* CVPR 2017.
- Han et al. *Co-teaching: Robust Training of Deep Neural Networks with Extremely Noisy Labels.* NeurIPS 2018.
- Wei et al. *Learning with Noisy Labels Revisited: A Study Using Real-World Human Annotations* (CIFAR-10N). ICLR 2022.
- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML 2021.
- Northcutt, Athalye, Mueller. *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks.* NeurIPS 2021.
- Barz, Denzler. *Do We Train on Test Data? Purging CIFAR of Near-Duplicates* (ciFAIR). J. Imaging 2020.
