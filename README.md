# Titanic Survival Classifier

**Goal:** predict whether a passenger survived from class, sex, age and fare.

## Method
- Data: seaborn Titanic dataset, 891 rows; 177 missing ages filled with the training-set median.
- Split: 80/20, stratified, `random_state=42` (712 train, 179 test).
- Model: Decision Tree, `max_depth=4`.

## Results
| Measure | Value |
|---|---|
| Baseline accuracy (always "died") | 0.615 |
| Decision tree accuracy | 0.777 |
| MSE on class labels | 0.223 |
| Brier score | 0.154 |

| | Predicted died | Predicted survived |
|---|---|---|
| **Actually died** | 105 | 5 |
| **Actually survived** | 35 | 34 |

The model beats the baseline by about 16 percentage points. However, it finds only 49% of actual survivors (recall), although it is right 87% of the time when it predicts survival.

## Overfitting
From depth 1 to 12, training accuracy rises from 0.789 to 0.938. Cross-validation accuracy peaks at 0.815 (depth 6) and then drops to about 0.80. The test curve is noisy and shows no clear decline.

## Important features
Sex matters most (tree importance 0.60), followed by class (0.21), fare (0.10) and age (0.09). Permutation importance gives the same order.

## Limitations
- The dataset is small, so scores change with the split.
- More than half of the survivors are missed.
- Median filling hides the uncertainty about missing ages.
- Only four features are used.
- The patterns are historical associations, not proof of cause, and do not transfer to other disasters.

## Run
`pip install jupyter pandas matplotlib seaborn scikit-learn`, then open `titanic_classifier.ipynb`.
