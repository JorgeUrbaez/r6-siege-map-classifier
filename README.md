# Which Rainbow Six Siege map is this?

Can a classifier tell which of 16 maps was played just from the operators players picked?

Final project for CAI 3105 Machine Learning.

## Results

| Model | Accuracy (10-fold cross-validation) |
| --- | --- |
| RBF-kernel perceptron | 82.6% |
| Logistic regression | 78.3% |
| Linear-kernel perceptron | 46.9% |
| Random guess | 6.2% |

`gamma` (RBF) and `C` (logistic regression) are chosen on a validation part of the training data, not on the test data.

## Data

Ubisoft's public *Data Peek* for Year 2 Season 1 (February to May 2017), a table of pick counts. The data is not included in this repo. The code downloads it from Ubisoft's server (64 MB) into `data-r6/` the first time it runs.

Each example is one `(platform, week, rank, map)` group with at least 300 picks, 3,966 in all. Unranked games are left out. The 35 features are the square root of each operator's share of the picks.

## Run it

```
pip install numpy scikit-learn
python r6_maps.py
```

`r6_maps.ipynb` is the same work as a notebook with explanations. `results_maps.txt` is the script's output.

## Limits

- One example is a week of games, not a single match.
- The folds are random, so a test example can have a close relative in the training part, such as the same map and week on another platform.
- The data is from 2017, when the game had fewer operators and a different set of maps.
