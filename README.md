# Predicting a Runner's Slowdown Ratio by the Halfway Point
BA810 Supervised Machine Learning · Boston University · Fall 2026

Team A1-01: Alicia Mora, Sree Maanasa Dandu, Tobey Fung, Weiran Wang

---

## The question
Almost every marathon runner slows down in the second half. We look at data from the Boston Marathon from 2015 to 2017 and ask: using only what we know at the halfway mark (21.1 km), can we predict **how much** each runner will slow down?

**Target:** `slowdown_ratio = second-half time ÷ first-half time`. The median is 1.11, so the second half usually takes about 11% longer.

## Data
- **79,638 finishers** of the Boston Marathon in 2015, 2016 and 2017 ([Kaggle, rojour](https://www.kaggle.com/datasets/rojour/boston-results), from official B.A.A. results)
- 80/20 train/test split, stratified by year
- **Features:** age, gender, local/international, year, the five first-half segment paces, plus three pacing features we built: `out_too_fast`, `pace_trend_half` and `pace_std_half`
- **No leakage:** only information available at the half is used, and missing values are imputed inside the pipeline on the training folds only

## Approach
1. Baselines: even pace (1.00) and median ratio
2. Stepwise feature selection (forward and backward agree: 8 features predict as well as 16)
3. Linear regression, Ridge, Lasso, KNN and decision tree on the same 5 CV folds
4. Tuning, then ensembles: random forest, gradient boosting, voting and stacking
5. Final check on the held-out test set

## Key results
| Model | Test MAE | Avg. finish-time error |
|---|---|---|
| Null (median) | 0.0811 | 8.89 min |
| Linear regression | 0.0685 | 7.52 min |
| KNN (k = 50) | 0.0624 | 6.82 min |
| **Gradient boosting** | **0.0597** | **6.55 min** |

- Gradient boosting is **26% better than the null baseline**, and it doesn't overfit (test 6.55 min vs. CV 6.49 min)
- The strongest signals: already slowing before the half, gender (men slowed more), race year, and going out too fast

### Error by runner group
We grouped the test runners by finish time to see who the model predicts well (groups adapted from Gordon et al., 2017).

| Runner group | Finish time | Avg. slowdown | Avg. finish-time error |
|---|---|---|---|
| Elite | M < 2:30 · W < 2:50 | 1.05 | 2.46 min |
| High-Performance | M 2:30–3:00 · W 2:50–3:00 | 1.06 | 3.14 min |
| Sub-Elite | 3:00–3:30 | 1.09 | 4.35 min |
| Recreational | 3:30–4:30 | 1.13 | 6.33 min |
| Casual | > 4:30 | 1.21 | 11.49 min |

- **Faster runners are easier to predict.** They pace more evenly and slow down less.
- **Casual runners are the hardest.** They slow down the most, and because their first half is longer, the same error in the ratio turns into more minutes.
- **The model pulls everyone toward the typical slowdown.** It predicts that elite runners finish about 1 min later than they actually do, and casual runners about 6 min earlier.

## Next steps
- **Earlier predictions:** how does the error change if we predict at the 5K, 10K, 15K and 20K splits instead of the half?
- **Elevation:** adjust each segment's pace for its slope, since Boston's downhill start and Newton hills shape how runners pace
- **Other races:** test the model on other marathons and make it reusable for any course, not just Boston

## Gen AI disclosure
- **Topic understanding:** We used Claude and ChatGPT to better understand `scikit-learn` and supervised machine learning concepts, including search methods, KNN, cross-validation, error types and ensembles, and how to apply lab code in our project.
- **Brainstorming & debugging:** Each member used Claude or ChatGPT to scope the project, understand each part of the workflow, and get code suggestions. For example, Claude suggested `k_features = "parsimonious"` for feature selection, and choosing CV MAE over RMSE for comparability.
- **Review & verification:** Each member reviewed another's work, using Claude and ChatGPT to understand the code, run consistency checks and suggest improvements aligned with our proposal.
- **Organization & meetings:** Claude helped track deadlines from course and project files; Gemini and Yogurt recorded meetings and produced summaries.
- **Polishing text:** We used AI to polish text and markdown formatting.

The full statement is at the end of the notebook.

## Repository
| File | Description |
|---|---|
| `A1_01_Boston_Marathon_2015_to_2017.ipynb` | Full notebook: cleaning, features, selection, models and evaluation |
| `BA810_A101_Boston_Marathon_Slides.pdf` | Final presentation |

**Run it:** open the notebook in [Google Colab](https://colab.research.google.com/drive/1NFHNX57xODJo7r1IsYiu1m93A5bD62UU). The data downloads automatically through `kagglehub`.
