# Пайплайн: пошаговое описание

Документ описывает стадии пайплайна от подготовки инфраструктуры до
teacher–student псевдоразметки. Стадии 0–3 реализованы или в активной
разработке, стадии 4–7 — на очереди (см. также «Известные ограничения» в
[README.md](../README.md)).

## Stage 0 — Подготовка инфраструктуры

- **Conditions schema**: фиксируется полный список колонок условий
  эксперимента (pH, температура, буфер, дозировка и т.д.), извлекаемых как
  из литературы, так и применяемых к CSD pool на более поздних стадиях.
- **Идентификаторы бенчмарка**: для каждой молекулы и пары считаются
  canonical SMILES, InChIKey, Morgan-2 fingerprint hash (для Tanimoto) и
  `pair_key` как отсортированная конкатенация InChIKey обеих молекул.
- **Анти-лик фильтр** (раздел 0.3): определяется здесь и применяется на
  каждой последующей стадии перед использованием внешнего корпуса —
  подробности в [ANTI_LEAKAGE.md](ANTI_LEAKAGE.md).
- **Hold-out**: часть пар уходит в pool для кросс-валидации по 4 стратегиям
  сплита, отдельная часть по самым новым DOI — в locked test, который
  трогается один раз в конце.

Инструменты: RDKit, pandas, parquet, scikit-learn (`GroupKFold` /
`StratifiedGroupKFold`).

## Stage 1 — Очистка и признаки gold-датасета

- Приведение имён к структурам (PubChem/Cactus, с ручными фиксами для
  опечаток и составных солевых имён).
- Раскрытие солевых форм: `strip_salt` на уровне имени + `largest_fragment`
  на уровне структуры (сохраняется крупнейший органический фрагмент через
  `Chem.GetMolFrags`).
- Нормализация числовых полей с проблемами локали (запятая как десятичный
  разделитель в `ph`) и единиц температуры.
- Логарифмирование таргетов: `logRAUC/logRC_max/logRT_max = log10(R*)`,
  определено только при `R* > 0`.

## Stage 2 — LogS-энкодер и pair encoder

- Обучение предиктора logS на BigSolDB v2.1 для четырёх растворителей
  (вода, метанол, этанол, ДМСО) — Ridge-голова над эмбеддингами Uni-Mol2 или
  ансамбль ML-моделей на дескрипторах/фингерпринтах.
- Подтверждено уравнение Ван-Гоффа (`logS ~ a − b/T`) на воде с высоким
  within-molecule R²; 93.5% молекул BigSolDB имеют измерения при нескольких
  температурах.
- **Литературный корпус через LLM extraction** (для будущего teacher pool),
  семь подэтапов: DOI acquisition (Scopus/WoS) → PDF retrieval →
  PDF→markdown (Nougat) → параллельная LLM-экстракция двумя моделями →
  cross-extraction filter (согласие по InChIKey + числовым значениям в
  пределах 10%) → sanity checks (валидность SMILES, физические ограничения
  на RAUC/RC_max/RT_max) → анти-лик фильтр → выборочная ручная проверка
  (5% sample, precision per field идёт в статью).
  Итоговый вес записи: `weight = self_score × cross_agreement ×
  sanity_pass_fraction × manual_review_adjustment`, масштабированный в
  `[0.3, 1.0]`; записи с весом < 0.3 отбрасываются.

## Stage 3 — Прямой бенчмарк предикторов на gold-датасете

Бенчмарк шести наборов признаков (`morgan`, `rdkit`, `unimol`,
`all_struct`, `logs`, `all_struct+logs`) × моделей ML/TFM по трём таргетам
(`logRAUC`, `logRC_max`, `logRT_max`), leave-pair-out `GroupKFold` по
`pair_key`. Подробности в README, раздел «Бенчмарк шести наборов
признаков».

## Stage 4 — Candidate pool (CSD)

- Фильтрация CSD: drop гидратов/сольватов (опционально), drop записей с
  количеством тяжёлых атомов выше лимита Uni-Mol2, drop записей с тяжёлыми
  металлами, дедупликация по `pair_key`, **анти-лик фильтр против
  бенчмарка** (обязателен, пока не реализован — см. README).
- Ожидаемый выход: 8–12 тыс. уникальных пар.
- **Conditions strategy**: CSD не содержит условий растворения →
  distribution-matched sampling условий из эмпирического распределения
  литературного корпуса (~10 тыс. записей).
- **Pair embedding extraction**: frozen Stage 2 pair encoder → 1024-dim
  эмбеддинг пары, конкатенированный с вектором условий →
  `csd_pool_embeddings.npz`.

## Stage 3.4–3.7 — TabPFN teacher и псевдоразметка

- **Context preparation**: 390 labeled pairs (или 310, если 80 ушли в
  locked test) + top-300 наиболее уверенных записей литературного корпуса
  → ≈600–700 строк × ~1040 колонок, три отдельных вызова TabPFN (по одному
  на таргет), в пределах лимитов TabPFN-v2 cloud API.
- **Inference**: батчи по 1000 query rows; на выходе median prediction,
  10-й/90-й перцентили и std (uncertainty score) по каждому таргету.
- **Filtering и weighting**: нормализация std делением на 95-й перцентиль
  распределения по pool (`u_norm ∈ [0, ~1]`); consensus filter — пара
  проходит только если `u_norm < 0.5` одновременно по всем трём таргетам;
  `weight = (1 − max(u_norm)) × 0.7` (потолок 0.7, псевдо-метки не
  превышают вес ground truth).
- **Distribution sanity check**: KS-тест pseudo-labels vs literature corpus
  per target; при `p < 0.001` и large effect size — записи помечаются
  `low_confidence` или исключаются (сигнал экстраполяции TabPFN в область
  без поддерживающих данных).
- Контрольная точка: после фильтрации должно остаться 3000–5000 пар; если
  меньше 1000 — порог uncertainty слишком строгий, диагностический раунд
  (понизить порог до 0.6, проверить per-target распределения, рассмотреть
  single-target pseudo-labeling для самого стабильного таргета).

## Stage 4 (валидация) — Финальная оценка

- Сплиты: leave-API-out, leave-DOI-out, locked test.
- Сравнения: TFM vs ML как предикторы; TFM vs ML как учителя; TFM vs ML как
  студенты; real+pseudo-labels vs real only.
- Метрики per target: R², MAE, RMSE, Spearman ρ, conformal coverage при
  80%/90% номинальных уровнях.
- Калибровка: reliability diagram (10 бинов), Expected Calibration Error,
  sharpness vs accuracy trade-off, empirical coverage на 80/85/90/95% —
  adequate, если при 90% номинальном покрытии эмпирическое ≥ 85%.
- Distribution drift: UMAP литература vs csd_pseudo, KS-тест по фичам с
  BH-коррекцией, C2ST через LightGBM (целевой AUC < 0.7; AUC > 0.8 —
  severe shift, документируется как limitation).
- Контрольные точки: leave-molecule-out R² > 0.3 по любому таргету
  (минимальный порог практической полезности); empirical coverage ≥
  nominal − 5% по всем сплитам и таргетам. Если не выполняется —
  диагностический раунд, датасет в текущем виде не публикуется.

Позиционирование расширения данных: **uncertainty-weighted pseudo-labeled
extension**, не «synthetic data generation».
