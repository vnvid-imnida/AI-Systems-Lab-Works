# -*- coding: utf-8 -*-
"""Лабораторная работа №4. Ансамблевые методы.

1. Бэггинг на glass.csv: качество от числа классификаторов
   при разных базовых моделях.
2. AdaBoost на vehicle.csv: то же для бустинга.
3. Стекинг на titanic_train.csv и применение к titanic_test.csv.
"""

import json
import os
import warnings

os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
HERE = os.path.dirname(os.path.abspath(__file__))

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False

COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]


def cv_metrics(estimator, X, y, skf):
    """Средние accuracy и macro-F1 по фолдам, отдельно train и test."""
    acc_tr, acc_te, f1_te = [], [], []
    for train_idx, test_idx in skf.split(X, y):
        model = clone(estimator)
        model.fit(X[train_idx], y[train_idx])
        pred_tr = model.predict(X[train_idx])
        pred_te = model.predict(X[test_idx])
        acc_tr.append(accuracy_score(y[train_idx], pred_tr))
        acc_te.append(accuracy_score(y[test_idx], pred_te))
        f1_te.append(f1_score(y[test_idx], pred_te, average="macro"))
    return {
        "acc_train": float(np.mean(acc_tr)),
        "acc_test": float(np.mean(acc_te)),
        "acc_test_std": float(np.std(acc_te)),
        "f1_test": float(np.mean(f1_te)),
        "f1_test_std": float(np.std(f1_te)),
    }


def make_bagging(base, n_estimators, scale):
    bag = BaggingClassifier(
        estimator=base,
        n_estimators=n_estimators,
        bootstrap=True,
        random_state=RANDOM_STATE,
    )
    if scale:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("bag", bag),
            ]
        )
    return bag


def make_boosting(base, n_estimators):
    return AdaBoostClassifier(
        estimator=base,
        n_estimators=n_estimators,
        learning_rate=1.0,
        random_state=RANDOM_STATE,
    )


class MeanOneLogistic(BaseEstimator, ClassifierMixin):
    """Логистическая регрессия с весами, приведёнными к среднему 1.

    AdaBoost передаёт sample_weight с суммой 1. При обычной L2-регуляризации
    такой масштаб делает штраф слишком большим, и базовая модель недообучается.
    Деление весов на их среднее возвращает тот же масштаб, что и у единичных весов.
    """

    def __init__(self, max_iter=500, random_state=RANDOM_STATE):
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        sw = None
        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=float)
            mean = float(sw.mean())
            if mean > 0:
                sw = sw / mean
        self.model_ = LogisticRegression(
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.model_.fit(X, y, sample_weight=sw)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)


class ScaledBoost(BaseEstimator, ClassifierMixin):
    """AdaBoost поверх стандартизованных признаков (нужно линейной модели и Байесу)."""

    def __init__(self, estimator=None, n_estimators=10):
        self.estimator = estimator
        self.n_estimators = n_estimators

    def fit(self, X, y):
        self.scaler_ = StandardScaler().fit(X)
        self.model_ = make_boosting(clone(self.estimator), self.n_estimators)
        self.model_.fit(self.scaler_.transform(X), y)
        return self

    def predict(self, X):
        return self.model_.predict(self.scaler_.transform(X))


def sweep(builders, X, y, n_grid, skf):
    """builders: список (имя, функция n -> модель, одиночная модель без ансамбля)."""
    curves = {}
    singles = {}
    for name, builder, single in builders:
        singles[name] = cv_metrics(single, X, y, skf)
        points = []
        for n in n_grid:
            point = cv_metrics(builder(n), X, y, skf)
            point["n"] = int(n)
            points.append(point)
            print(
                f"  {name:28s} n={n:3d}  "
                f"test={point['acc_test']:.3f}±{point['acc_test_std']:.3f}  "
                f"train={point['acc_train']:.3f}  f1={point['f1_test']:.3f}",
                flush=True,
            )
        curves[name] = points
    return {"single": singles, "curves": curves}


def plot_curves(curves, xlabel, title, path):
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for color, (name, points) in zip(COLORS, curves.items()):
        ns = [p["n"] for p in points]
        mean = np.array([p["acc_test"] for p in points])
        std = np.array([p["acc_test_std"] for p in points])
        ax.plot(ns, mean, marker="o", color=color, label=name)
        ax.fill_between(ns, mean - std, mean + std, color=color, alpha=0.12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Accuracy (среднее по фолдам)")
    ax.set_title(title)
    ax.set_ylim(0.30, 1.02)
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


class TitanicPreprocessor(BaseEstimator, TransformerMixin):
    """Признаки пассажиров: титул, семья, каюта, заполнение пропусков, one-hot."""

    TITLES = ("Mr", "Mrs", "Miss", "Master", "Rare")

    def fit(self, X, y=None):
        df = X.copy()
        titles = self._titles(df)
        self.age_global_ = float(df["Age"].median())
        self.age_by_title_ = {}
        for title in self.TITLES:
            med = df.loc[titles == title, "Age"].median()
            self.age_by_title_[title] = (
                float(med) if pd.notna(med) else self.age_global_
            )
        self.fare_median_ = float(df["Fare"].median())
        mode = df["Embarked"].dropna().mode()
        self.embarked_mode_ = str(mode.iloc[0]) if len(mode) else "S"
        return self

    def transform(self, X):
        df = X.copy()
        titles = self._titles(df)
        age = df["Age"].astype(float).copy()
        for title in self.TITLES:
            mask = age.isna() & (titles == title)
            age.loc[mask] = self.age_by_title_[title]
        age = age.fillna(self.age_global_)

        fare = df["Fare"].astype(float).fillna(self.fare_median_)
        embarked = df["Embarked"].fillna(self.embarked_mode_)
        family = df["SibSp"].astype(float) + df["Parch"].astype(float) + 1.0
        has_cabin = (
            df["Cabin"].notna() & df["Cabin"].astype(str).str.strip().ne("")
        ).astype(float)

        data = {
            "Pclass": df["Pclass"].astype(float).to_numpy(),
            "Age": age.to_numpy(),
            "SibSp": df["SibSp"].astype(float).to_numpy(),
            "Parch": df["Parch"].astype(float).to_numpy(),
            "Fare": fare.to_numpy(),
            "FamilySize": family.to_numpy(),
            "IsAlone": (family == 1.0).astype(float).to_numpy(),
            "HasCabin": has_cabin.to_numpy(),
            "Sex_female": (df["Sex"] == "female").astype(float).to_numpy(),
        }
        for title in self.TITLES:
            data[f"Title_{title}"] = (titles == title).astype(float).to_numpy()
        for port in ("C", "Q", "S"):
            data[f"Embarked_{port}"] = (embarked == port).astype(float).to_numpy()

        self.feature_names_ = list(data.keys())
        return np.column_stack([data[name] for name in self.feature_names_])

    @staticmethod
    def _titles(df):
        raw = df["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
        raw = raw.replace(
            {
                "Mlle": "Miss",
                "Ms": "Miss",
                "Mme": "Mrs",
                "Lady": "Rare",
                "Countess": "Rare",
                "Capt": "Rare",
                "Col": "Rare",
                "Don": "Rare",
                "Dr": "Rare",
                "Major": "Rare",
                "Rev": "Rare",
                "Sir": "Rare",
                "Jonkheer": "Rare",
                "Dona": "Rare",
            }
        )
        known = {"Mr", "Mrs", "Miss", "Master"}
        return raw.where(raw.isin(known), "Rare")


def binary_metrics(y_true, y_pred, y_score):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def positive_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def run_glass():
    print("=== glass / bagging ===")
    df = pd.read_csv(os.path.join(HERE, "glass.csv"))
    y = df["Type"].astype(str).to_numpy()
    X = df.drop(columns=["Id", "Type"]).to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    n_grid = [1, 5, 10, 15, 20, 30, 50, 75, 100]

    tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    tree_d3 = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)
    knn = KNeighborsClassifier(n_neighbors=5)
    nb = GaussianNB()

    builders = [
        (
            "Дерево решений",
            lambda n: make_bagging(clone(tree), n, scale=False),
            clone(tree),
        ),
        (
            "Дерево (глубина 3)",
            lambda n: make_bagging(clone(tree_d3), n, scale=False),
            clone(tree_d3),
        ),
        (
            "kNN (k = 5)",
            lambda n: make_bagging(clone(knn), n, scale=True),
            Pipeline([("scaler", StandardScaler()), ("clf", clone(knn))]),
        ),
        (
            "Наивный Байес",
            lambda n: make_bagging(clone(nb), n, scale=True),
            Pipeline([("scaler", StandardScaler()), ("clf", clone(nb))]),
        ),
    ]
    # lambda захватывает n как аргумент, модели клонируются внутри make_*
    result = sweep(builders, X, y, n_grid, skf)
    dummy = cv_metrics(DummyClassifier(strategy="most_frequent"), X, y, skf)
    counts = {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    plot_curves(
        result["curves"],
        "Число классификаторов в бэггинге",
        "glass.csv: accuracy бэггинга",
        os.path.join(HERE, "fig_lab4_bagging.png"),
    )
    return {
        "n_samples": int(len(df)),
        "n_features": int(X.shape[1]),
        "classes": counts,
        "dummy_acc": dummy["acc_test"],
        "single": result["single"],
        "curves": result["curves"],
    }


def run_vehicle():
    print("=== vehicle / adaboost ===")
    df = pd.read_csv(os.path.join(HERE, "vehicle.csv"))
    y = df["Class"].astype(str).to_numpy()
    X = df.drop(columns=["Class"]).to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    n_grid = [1, 5, 10, 20, 40, 60, 80, 100]

    stump = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
    tree_d3 = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)
    nb = GaussianNB()
    logreg = MeanOneLogistic()

    builders = [
        (
            "Пень (глубина 1)",
            lambda n: make_boosting(clone(stump), n),
            clone(stump),
        ),
        (
            "Дерево (глубина 3)",
            lambda n: make_boosting(clone(tree_d3), n),
            clone(tree_d3),
        ),
        (
            "Наивный Байес",
            lambda n: ScaledBoost(estimator=clone(nb), n_estimators=n),
            Pipeline([("scaler", StandardScaler()), ("clf", clone(nb))]),
        ),
        (
            "Логистическая регрессия",
            lambda n: ScaledBoost(estimator=clone(logreg), n_estimators=n),
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(max_iter=500, random_state=RANDOM_STATE),
                    ),
                ]
            ),
        ),
    ]
    result = sweep(builders, X, y, n_grid, skf)
    dummy = cv_metrics(DummyClassifier(strategy="most_frequent"), X, y, skf)
    counts = {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    plot_curves(
        result["curves"],
        "Число классификаторов в AdaBoost",
        "vehicle.csv: accuracy AdaBoost",
        os.path.join(HERE, "fig_lab4_boosting.png"),
    )
    return {
        "n_samples": int(len(df)),
        "n_features": int(X.shape[1]),
        "classes": counts,
        "dummy_acc": dummy["acc_test"],
        "single": result["single"],
        "curves": result["curves"],
    }


def stacking_estimators():
    return [
        (
            "logreg",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                    ),
                ]
            ),
        ),
        (
            "tree",
            DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
        ),
        (
            "knn",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=11)),
                ]
            ),
        ),
        ("nb", GaussianNB()),
    ]


def run_titanic():
    print("=== titanic / stacking ===")
    train = pd.read_csv(os.path.join(HERE, "titanic_train.csv"))
    test = pd.read_csv(os.path.join(HERE, "titanic_test.csv"))
    y = train["Survived"].astype(int).to_numpy()
    X_df = train.drop(columns=["Survived"])

    X_tr_df, X_te_df, y_tr, y_te = train_test_split(
        X_df,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    prep = TitanicPreprocessor().fit(X_tr_df)
    X_tr = prep.transform(X_tr_df)
    X_te = prep.transform(X_te_df)

    names = {
        "logreg": "Логистическая регрессия",
        "tree": "Дерево (глубина 4)",
        "knn": "kNN (k = 11)",
        "nb": "Наивный Байес",
        "stacking": "Стекинг",
        "dummy": "Константа (наиболее частый класс)",
    }
    fitted = {}
    holdout = {}

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_tr, y_tr)
    dummy_pred = dummy.predict(X_te)
    holdout["dummy"] = {
        "accuracy": float(accuracy_score(y_te, dummy_pred)),
        "precision": float(precision_score(y_te, dummy_pred, zero_division=0)),
        "recall": float(recall_score(y_te, dummy_pred, zero_division=0)),
        "f1": float(f1_score(y_te, dummy_pred, zero_division=0)),
        "roc_auc": 0.5,
    }

    for key, est in stacking_estimators():
        model = clone(est)
        model.fit(X_tr, y_tr)
        fitted[key] = model
        pred = model.predict(X_te)
        score = positive_scores(model, X_te)
        holdout[key] = binary_metrics(y_te, pred, score)
        print(key, holdout[key])

    stack = StackingClassifier(
        estimators=stacking_estimators(),
        final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        cv=5,
        passthrough=False,
        n_jobs=1,
    )
    stack.fit(X_tr, y_tr)
    pred = stack.predict(X_te)
    score = positive_scores(stack, X_te)
    holdout["stacking"] = binary_metrics(y_te, pred, score)
    print("stacking", holdout["stacking"])
    cm = confusion_matrix(y_te, pred).tolist()

    # Кросс-валидация на всей обучающей выборке (препроцессор внутри фолда).
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = {key: [] for key in ("logreg", "tree", "knn", "nb", "stacking")}
    X_all = X_df.reset_index(drop=True)
    for train_idx, test_idx in skf.split(X_all, y):
        fold_prep = TitanicPreprocessor().fit(X_all.iloc[train_idx])
        X_fit = fold_prep.transform(X_all.iloc[train_idx])
        X_val = fold_prep.transform(X_all.iloc[test_idx])
        y_fit, y_val = y[train_idx], y[test_idx]
        models = dict(stacking_estimators())
        models["stacking"] = StackingClassifier(
            estimators=stacking_estimators(),
            final_estimator=LogisticRegression(
                max_iter=2000, random_state=RANDOM_STATE
            ),
            cv=5,
            n_jobs=1,
        )
        for key, model in models.items():
            model.fit(X_fit, y_fit)
            cv_rows[key].append(accuracy_score(y_val, model.predict(X_val)))
    cv_acc = {key: float(np.mean(vals)) for key, vals in cv_rows.items()}
    print("cv", cv_acc)

    # Модель для файла без меток: обучение на всех размеченных данных.
    full_prep = TitanicPreprocessor().fit(X_df)
    X_full = full_prep.transform(X_df)
    stack_full = StackingClassifier(
        estimators=stacking_estimators(),
        final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        cv=5,
        n_jobs=1,
    )
    stack_full.fit(X_full, y)
    test_pred = stack_full.predict(full_prep.transform(test))
    pred_df = pd.DataFrame(
        {"PassengerId": test["PassengerId"], "Survived": test_pred.astype(int)}
    )
    pred_path = os.path.join(HERE, "titanic_predictions.csv")
    pred_df.to_csv(pred_path, index=False)

    # Графики по отложенной выборке.
    order = ["dummy", "nb", "knn", "tree", "logreg", "stacking"]
    labels = [names[k] for k in order]
    accs = [holdout[k]["accuracy"] for k in order]
    f1s = [holdout[k]["f1"] for k in order]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.bar(x - 0.18, accs, width=0.36, label="Accuracy", color="#0072B2")
    ax.bar(x + 0.18, f1s, width=0.36, label="F1 (класс «выжил»)", color="#E69F00")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Titanic: модели на отложенной выборке")
    ax.grid(True, axis="y", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_lab4_stack_bars.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["не выжил", "выжил"])
    ax.set_yticklabels(["не выжил", "выжил"])
    ax.set_xlabel("Прогноз")
    ax.set_ylabel("Истина")
    ax.set_title("Матрица ошибок стекинга")
    for i in range(2):
        for j in range(2):
            value = cm[i][j]
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color="white" if value > 60 else "black",
                fontsize=12,
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_lab4_stack_cm.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    for key, color in (("logreg", "#0072B2"), ("tree", "#E69F00"), ("stacking", "#009E73")):
        model = stack if key == "stacking" else fitted[key]
        s = positive_scores(model, X_te)
        fpr, tpr, _ = roc_curve(y_te, s)
        ax.plot(
            fpr,
            tpr,
            color=color,
            label=f"{names[key]} (AUC = {holdout[key]['roc_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Случайный уровень")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("ROC на отложенной выборке")
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_lab4_stack_roc.png"), dpi=160)
    plt.close(fig)

    return {
        "n_train": int(len(train)),
        "n_test_file": int(len(test)),
        "n_holdout": int(len(y_te)),
        "survived_train": int(y.sum()),
        "died_train": int((y == 0).sum()),
        "test_has_target": "Survived" in test.columns,
        "test_pred_survived": int(test_pred.sum()),
        "test_pred_died": int((test_pred == 0).sum()),
        "features": prep.feature_names_,
        "names": names,
        "holdout": holdout,
        "cv_accuracy": cv_acc,
        "confusion_matrix": cm,
        "meta_coef": [float(c) for c in stack.final_estimator_.coef_.ravel()],
        "meta_features": [name for name, _ in stacking_estimators()],
    }


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    glass = run_glass()
    vehicle = run_vehicle()
    titanic = run_titanic()
    payload = {"glass": glass, "vehicle": vehicle, "titanic": titanic}
    out = os.path.join(HERE, "results_lab4.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
