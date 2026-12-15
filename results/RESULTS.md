# MarketMood AI - Evaluation results

Labeled headlines: 100 (34 positive, 34 neutral, 32 negative)

| Method | Accuracy | Macro F1 |
| --- | --- | --- |
| FinBERT (ProsusAI/finbert) | 87.0% | 0.87 |
| Keyword baseline | 66.0% | 0.65 |

## FinBERT per class

| Class | Precision | Recall | F1 | Headlines |
| --- | --- | --- | --- | --- |
| positive | 0.96 | 0.68 | 0.79 | 34 |
| neutral | 0.82 | 0.94 | 0.88 | 34 |
| negative | 0.86 | 1.00 | 0.93 | 32 |

## Accuracy by industry

| Industry | FinBERT | Keyword baseline |
| --- | --- | --- |
| Energy | 86.0% | 62.0% |
| Semiconductors | 88.0% | 70.0% |

## Context test (8 headlines where the same word changes meaning)

FinBERT correct: 6 of 8; keyword baseline correct: 2 of 8

## Mood score cutoff

Labeling each headline by its mood score with the dashboard cutoff (+/-0.05) gives 82.0% accuracy; the best cutoff in this test is +/-0.12 with 88.0%.

## FinBERT errors

| Headline | Human label | FinBERT | Mood score |
| --- | --- | --- | --- |
| More people are buying chips | positive | neutral | +0.17 |
| Chip company makes more money | positive | neutral | +0.07 |
| Chip company opens a new factory | positive | neutral | +0.15 |
| Oil company makes more money | positive | neutral | +0.05 |
| Gas prices go up | neutral | positive | +0.49 |
| Gas prices go down | neutral | negative | -0.50 |
| Solar company opens a new project | positive | neutral | +0.13 |
| New wind farm opens | positive | neutral | +0.13 |
| Natural gas producer raises full-year production forecast | positive | negative | -0.55 |
| Pipeline operator reports decline in operating costs, lifting margins | positive | negative | -0.95 |
| Semiconductor company announces $10 billion share buyback | positive | neutral | +0.07 |
| Analog chip maker raises quarterly dividend | positive | negative | -0.26 |
| Falling component costs lift chip designer's profit | positive | negative | -0.71 |

## Dashboard dates: averaged mood label vs. human labels

| Industry | Date | Headlines | Dashboard mood | Dashboard label | Human majority | Match |
| --- | --- | --- | --- | --- | --- | --- |
| Energy | 2026-11-17 | 2 | -0.42 | negative | neutral | no |
| Energy | 2026-11-18 | 2 | -0.00 | neutral | neutral | yes |
| Energy | 2026-11-19 | 2 | -0.37 | negative | neutral | no |
| Energy | 2026-11-20 | 4 | +0.01 | neutral | positive | no |
| Semiconductors | 2026-11-17 | 2 | -0.05 | negative | neutral | no |
| Semiconductors | 2026-11-18 | 2 | -0.44 | negative | negative | yes |
| Semiconductors | 2026-11-19 | 2 | -0.36 | negative | neutral | no |
| Semiconductors | 2026-11-20 | 4 | +0.08 | positive | positive | yes |

Labels were assigned by the team. Results reflect this small test set and may change with model or library versions.
