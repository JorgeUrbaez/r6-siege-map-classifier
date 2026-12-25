# Which Rainbow Six Siege map is this?  Guess it from which operators players picked.  Run: python r6_maps.py
import csv, datetime, io, random, urllib.request, zipfile
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

URL = "http://static2.cdn.ubi.com/pxm/RainbowSix/Data_Dump/datadump_S5_summary_objectives.zip"  # Ubisoft Data Peek, 2017
ranks = ["Copper", "Bronze", "Silver", "Gold", "Platinum", "Diamond"]


def load_data():
    """For every (platform, week, rank, map): how many times each operator was picked."""
    path = Path("data-r6") / "objectives.zip"  # download once (64 MB)
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    first_day = datetime.date(2017, 2, 10)
    picks = {}
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        rows = csv.reader(io.TextIOWrapper(f, encoding="latin-1"), delimiter=";")
        next(rows)  # header
        for platform, date, mode, map_, site, rank, role, op, wins, kills, deaths, n in rows:
            if rank in ranks:
                week = (datetime.date(int(date[:4]), int(date[4:6]), int(date[6:])) - first_day).days // 7
                counts = picks.setdefault((platform, week, rank, map_), {})
                counts[op] = counts.get(op, 0) + int(n)
    return picks


def linear(A, B):
    return A @ B.T


def rbf(A, B, gamma):  # similarity: 1 for identical examples, near 0 for very different ones
    sq_dist = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * sq_dist)


def kperceptron(K, gold, num_classes, epochs=30):
    """Kernelized multiclass perceptron, as in class: each class keeps an error count per training example."""
    errorcounts = np.zeros((num_classes, len(gold)))
    for epoch in range(epochs):
        errors = 0
        for i in range(len(gold)):
            guess = int((errorcounts @ K[:, i]).argmax())  # K[:, i] = similarity of example i to every training example
            if guess != gold[i]:
                errors += 1
                errorcounts[guess, i] -= 1
                errorcounts[gold[i], i] += 1
        if errors == 0:
            break
    return errorcounts


def predict_kernel(kernel, X_train, y_train, X_test):
    errorcounts = kperceptron(kernel(X_train, X_train), y_train, len(maps))
    return (errorcounts @ kernel(X_train, X_test)).argmax(0)


# each model: predict(setting, X_train, y_train, X_test) -> guessed maps
def predict_linear(setting, X_train, y_train, X_test):
    return predict_kernel(linear, X_train, y_train, X_test)


def predict_rbf(gamma, X_train, y_train, X_test):
    return predict_kernel(lambda A, B: rbf(A, B, gamma), X_train, y_train, X_test)


def predict_logreg(C, X_train, y_train, X_test):
    return LogisticRegression(C=C, max_iter=2000).fit(X_train, y_train).predict(X_test)


def accuracy(predict, settings, X, y, test_folds):
    """For each fold, choose the setting (gamma or C) that is best on a validation part of the training data
    (every 5th training example), then train on all of the training data with that setting and score the test part once."""
    scores, chosen = [], []
    for test in test_folds:
        train = ~test
        validation = np.zeros(len(y), dtype=bool)
        validation[np.flatnonzero(train)[::5]] = True
        if len(settings) == 1:
            best = settings[0]
        else:
            best = max(settings, key=lambda s: (predict(s, X[train & ~validation], y[train & ~validation], X[validation]) == y[validation]).mean())
        scores.append((predict(best, X[train], y[train], X[test]) == y[test]).mean())
        chosen.append(best)
    return sum(scores) / len(scores), chosen


picks = load_data()
operators = sorted({op for counts in picks.values() for op in counts})
maps = sorted({key[3] for key in picks})
keys = [key for key, counts in picks.items() if sum(counts.values()) >= 300]  # skip tiny samples
random.seed(0)
random.shuffle(keys)

# features: share of picks for each operator (square root, so small differences between rare operators count too)
X = np.array([[(picks[key].get(op, 0) / sum(picks[key].values())) ** 0.5 for op in operators] for key in keys])
y = np.array([maps.index(key[3]) for key in keys])

folds = [np.arange(len(y)) % 10 == k for k in range(10)]  # 10-fold cross-validation

gammas = [10, 30, 60, 100, 200]  # candidates for the RBF kernel
Cs = [1, 10, 100, 1000, 10000]  # candidates for logistic regression

print(f"{len(keys)} examples, {len(maps)} maps, {len(operators)} operators")
print(f"random guessing: 1 / {len(maps)} = {1 / len(maps):.1%}")

linear_acc, _ = accuracy(predict_linear, [None], X, y, folds)
rbf_acc, rbf_gammas = accuracy(predict_rbf, gammas, X, y, folds)
logreg_acc, logreg_Cs = accuracy(predict_logreg, Cs, X, y, folds)

print(f"linear kernel:       {linear_acc:.1%}")
print(f"RBF kernel:          {rbf_acc:.1%}")
print(f"logistic regression: {logreg_acc:.1%}")
print("gamma chosen in each fold:", rbf_gammas)
print("C chosen in each fold:", logreg_Cs)
