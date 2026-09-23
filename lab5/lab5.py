# -*- coding: utf-8 -*-
"""Лабораторная работа 5. Линейная регрессия.

Запуск из папки работы:
    python lab5.py

Считает девять заданий, сохраняет рисунки в figs/ и собирает отчёт
lab5_SafinaDA.docx. Титульный лист берётся из отчёта по лабораторной №1.
"""

import os
import subprocess
import warnings
from itertools import combinations

os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

warnings.filterwarnings("ignore", category=UserWarning)

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figs")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

REPO_URL = "https://github.com/vnvid-imnida/AI-Systems-Lab-Works"
COLORS = ["#1f4e79", "#c45911", "#548235", "#7030a0", "#833c0c"]


def load(name, **kwargs):
    return pd.read_csv(os.path.join(BASE, name), **kwargs)


def savefig(fig, name):
    path = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def ols_fit(X, y, sample_weight=None):
    model = LinearRegression()
    model.fit(X, y, sample_weight=sample_weight)
    pred = model.predict(X)
    return model, pred


def subset_metrics(y, pred, k):
    n = len(y)
    rss = float(np.sum((y - pred) ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    p = k + 1
    r2 = 0.0 if tss == 0 else 1.0 - rss / tss
    adj = 1.0 - (rss / (n - p)) / (tss / (n - 1))
    bic = n * np.log(rss / n) + np.log(n) * p
    return {"rss": rss, "r2": r2, "adj": adj, "bic": bic, "p": p}


def equation(intercept, coefs, names, target="y"):
    parts = [f"{intercept:.3f}"]
    for coef, name in zip(coefs, names):
        sign = "+" if coef >= 0 else "−"
        parts.append(f" {sign} {abs(coef):.3f}·{name}")
    return target + " = " + "".join(parts)


# ---------------------------------------------------------------------------
# Задания
# ---------------------------------------------------------------------------

def task1():
    df = load("reglab1.txt", sep="\t")
    columns = list(df.columns)
    rows = []
    for target in columns:
        preds = [c for c in columns if c != target]
        model, pred = ols_fit(df[preds].values, df[target].values)
        metrics = subset_metrics(df[target].values, pred, len(preds))
        rows.append(
            {
                "target": target,
                "preds": preds,
                "intercept": float(model.intercept_),
                "coefs": [float(c) for c in model.coef_],
                "r2": metrics["r2"],
                "adj": metrics["adj"],
                "rss": metrics["rss"],
                "equation": equation(
                    model.intercept_, model.coef_, preds, target
                ),
            }
        )
    best = max(rows, key=lambda row: row["adj"])

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ordered = sorted(rows, key=lambda row: row["r2"])
    labels = [f"{row['target']} ~ {', '.join(row['preds'])}" for row in ordered]
    values = [row["r2"] for row in ordered]
    bars = ax.barh(labels, values, color=COLORS[0], height=0.55)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("R²")
    ax.grid(axis="x", alpha=0.3)
    for bar, value in zip(bars, values):
        ax.text(
            value + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=9,
        )
    path = savefig(fig, "task1_r2.png")
    return {
        "n": len(df),
        "describe": df.describe(),
        "rows": rows,
        "best": best,
        "path": path,
    }


def task2():
    df = load("reglab.txt", sep="\t")
    features = ["x1", "x2", "x3", "x4"]
    y = df["y"].values
    rows = []
    for k in range(0, 5):
        for comb in combinations(features, k):
            names = list(comb)
            if k == 0:
                pred = np.full(len(y), y.mean())
                intercept, coefs = float(y.mean()), []
            else:
                model, pred = ols_fit(df[names].values, y)
                intercept = float(model.intercept_)
                coefs = [float(c) for c in model.coef_]
            metrics = subset_metrics(y, pred, k)
            rows.append(
                {
                    "k": k,
                    "names": names,
                    "label": ", ".join(names) if names else "—",
                    "intercept": intercept,
                    "coefs": coefs,
                    **metrics,
                }
            )
    best_by_k = []
    for k in range(0, 5):
        group = [row for row in rows if row["k"] == k]
        best_by_k.append(min(group, key=lambda row: row["rss"]))
    admissible = [row for row in best_by_k if row["k"] < 4]
    by_adj = max(admissible, key=lambda row: row["adj"])
    by_bic = min(admissible, key=lambda row: row["bic"])
    full = best_by_k[-1]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5))
    ks = [row["k"] for row in best_by_k]
    axes[0].plot(ks, [row["rss"] for row in best_by_k], marker="o", color=COLORS[0])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("RSS")
    axes[1].plot(ks, [row["adj"] for row in best_by_k], marker="o", color=COLORS[1])
    axes[1].set_ylabel("Скорректированный R²")
    axes[2].plot(ks, [row["bic"] for row in best_by_k], marker="o", color=COLORS[2])
    axes[2].set_ylabel("BIC")
    for ax in axes:
        ax.set_xlabel("Число признаков k")
        ax.set_xticks(ks)
        ax.grid(alpha=0.3)
        ax.axvline(by_bic["k"], color="#888888", ls="--", lw=1)
    path = savefig(fig, "task2_criteria.png")
    return {
        "n": len(df),
        "y_min": float(y.min()),
        "y_max": float(y.max()),
        "rows": rows,
        "best_by_k": best_by_k,
        "by_adj": by_adj,
        "by_bic": by_bic,
        "full": full,
        "path": path,
    }


def task3():
    df = load("cygage.txt", sep="\t")
    X = df[["Depth"]].values
    y = df["calAge"].values
    w = df["Weight"].values
    ols, pred_ols = ols_fit(X, y)
    wls, pred_wls = ols_fit(X, y, sample_weight=w)
    models = []
    for name, model, pred in (
        ("МНК", ols, pred_ols),
        ("Взвешенный МНК", wls, pred_wls),
    ):
        models.append(
            {
                "name": name,
                "intercept": float(model.intercept_),
                "slope": float(model.coef_[0]),
                "r2": float(r2_score(y, pred)),
                "wr2": float(r2_score(y, pred, sample_weight=w)),
                "rmse": float(mean_squared_error(y, pred) ** 0.5),
            }
        )
    grid = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    sizes = 40 + 220 * w
    ax.scatter(X[:, 0], y, s=sizes, color=COLORS[0], alpha=0.85, zorder=3)
    ax.plot(grid[:, 0], ols.predict(grid), color=COLORS[1], lw=2, label="МНК")
    ax.plot(
        grid[:, 0],
        wls.predict(grid),
        color=COLORS[2],
        lw=2,
        ls="--",
        label="Взвешенный МНК",
    )
    ax.set_xlabel("Глубина залегания")
    ax.set_ylabel("Возраст отложений")
    ax.grid(alpha=0.3)
    ax.legend()
    path = savefig(fig, "task3_fit.png")
    return {"n": len(df), "models": models, "path": path, "weights": sorted(set(w))}


def task4():
    df = load("longley.csv")
    features = ["GNP.deflator", "GNP", "Unemployed", "Armed.Forces", "Year"]
    labels = {
        "GNP.deflator": "Дефлятор ВНП",
        "GNP": "ВНП",
        "Unemployed": "Безработные",
        "Armed.Forces": "Вооружённые силы",
        "Year": "Год",
    }
    y = df["Employed"].values
    X = df[features].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=42)
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)
    ols = LinearRegression().fit(Ztr, ytr)
    ols_train = float(mean_squared_error(ytr, ols.predict(Ztr)))
    ols_test = float(mean_squared_error(yte, ols.predict(Zte)))
    lambdas = 10 ** (-3 + 0.2 * np.arange(26))
    train_mse, test_mse, coefs = [], [], []
    for lam in lambdas:
        model = Ridge(alpha=float(lam)).fit(Ztr, ytr)
        train_mse.append(float(mean_squared_error(ytr, model.predict(Ztr))))
        test_mse.append(float(mean_squared_error(yte, model.predict(Zte))))
        coefs.append([float(c) for c in model.coef_])
    train_mse = np.array(train_mse)
    test_mse = np.array(test_mse)
    show_idx = [0, 5, 10, 15, 20, 25]
    shown = []
    for index in show_idx:
        shown.append(
            {
                "lam": float(lambdas[index]),
                "train": float(train_mse[index]),
                "test": float(test_mse[index]),
                "coefs": coefs[index],
            }
        )
    corr = df[features + ["Employed"]].corr()

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.semilogx(lambdas, train_mse, color=COLORS[0], lw=2, label="Гребневая, обучение")
    ax.semilogx(lambdas, test_mse, color=COLORS[1], lw=2, label="Гребневая, тест")
    ax.axhline(ols_train, color=COLORS[0], ls="--", lw=1, label="МНК, обучение")
    ax.axhline(ols_test, color=COLORS[1], ls="--", lw=1, label="МНК, тест")
    ax.set_xlabel("λ")
    ax.set_ylabel("Средний квадрат ошибки")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    path = savefig(fig, "task4_lambda.png")
    return {
        "n": len(df),
        "features": features,
        "labels": labels,
        "corr": corr,
        "cond": float(np.linalg.cond(Ztr)),
        "y_std": float(y.std(ddof=1)),
        "ols_train": ols_train,
        "ols_test": ols_test,
        "ols_coefs": [float(c) for c in ols.coef_],
        "ols_r2_test": float(r2_score(yte, ols.predict(Zte))),
        "lambdas": lambdas,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "shown": shown,
        "best_index": int(np.argmin(test_mse)),
        "path": path,
    }


def task5():
    df = load("eustock.csv")
    names = {
        "DAX": "DAX (Германия)",
        "SMI": "SMI (Швейцария)",
        "CAC": "CAC (Франция)",
        "FTSE": "FTSE (Великобритания)",
    }
    t = np.arange(len(df))
    T = t.reshape(-1, 1)
    series = []
    long_y = []
    long_t = []
    long_dummies = []
    markets = list(df.columns)
    for index, col in enumerate(markets):
        y = df[col].values.astype(float)
        model, pred = ols_fit(T, y)
        log_model = LinearRegression().fit(T, np.log(y))
        y0 = float(model.predict([[0]])[0])
        y1 = float(model.predict([[len(df) - 1]])[0])
        series.append(
            {
                "code": col,
                "name": names[col],
                "slope": float(model.coef_[0]),
                "intercept": float(model.intercept_),
                "r2": float(model.score(T, y)),
                "log_pct": float((np.exp(log_model.coef_[0]) - 1) * 100),
                "rel_pct": float((y1 - y0) / y0 * 100),
                "start": float(y[0]),
                "end": float(y[-1]),
            }
        )
        dummy = np.zeros((len(df), len(markets) - 1))
        if index > 0:
            dummy[:, index - 1] = 1.0
        long_y.append(y)
        long_t.append(t)
        long_dummies.append(dummy)
    Y = np.concatenate(long_y)
    TT = np.concatenate(long_t).reshape(-1, 1)
    D = np.vstack(long_dummies)
    common = LinearRegression().fit(np.column_stack([TT, D]), Y)
    separate_X = []
    for index in range(len(markets)):
        block = np.zeros((len(df), len(markets)))
        block[:, index] = t
        dummy = np.zeros((len(df), len(markets) - 1))
        if index > 0:
            dummy[:, index - 1] = 1.0
        separate_X.append(np.column_stack([block, dummy]))
    full = LinearRegression().fit(np.vstack(separate_X), Y)

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for color, col in zip(COLORS, markets):
        ax.plot(t, df[col].values, color=color, lw=1.2, label=col)
    ax.set_xlabel("Номер торгового дня")
    ax.set_ylabel("Котировка на закрытии")
    ax.grid(alpha=0.3)
    ax.legend()
    path = savefig(fig, "task5_series.png")
    return {
        "n": len(df),
        "series": series,
        "common_slope": float(common.coef_[0]),
        "common_r2": float(common.score(np.column_stack([TT, D]), Y)),
        "full_r2": float(full.score(np.vstack(separate_X), Y)),
        "path": path,
    }


def task6():
    df = load("JohnsonJohnson.csv")
    parts = df["index"].str.extract(r"(\d{4})\s+Q(\d)")
    df["year"] = parts[0].astype(int)
    df["q"] = parts[1].astype(int)
    roman = {1: "I", 2: "II", 3: "III", 4: "IV"}
    quarters = []
    rss_sep = 0.0
    for q in range(1, 5):
        sub = df[df["q"] == q]
        X = sub[["year"]].values
        y = sub["value"].values
        model, pred = ols_fit(X, y)
        rss_sep += float(np.sum((y - pred) ** 2))
        quarters.append(
            {
                "q": q,
                "name": roman[q],
                "n": len(sub),
                "slope": float(model.coef_[0]),
                "intercept": float(model.intercept_),
                "r2": float(model.score(X, y)),
                "forecast": float(model.predict([[2016]])[0]),
                "last": float(y[-1]),
                "year": sub["year"].values,
                "value": y,
            }
        )
    year = df["year"].values
    q = df["q"].values
    dummies = np.column_stack([(q == k).astype(float) for k in (2, 3, 4)])
    X = np.column_stack([year, dummies])
    common = LinearRegression().fit(X, df["value"].values)
    rss_common = float(np.sum((df["value"].values - common.predict(X)) ** 2))
    joint_forecasts = []
    for quarter in range(1, 5):
        row = [2016, 0, 0, 0]
        if quarter > 1:
            row[quarter - 1] = 1
        joint_forecasts.append(float(common.predict([row])[0]))

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for color, quarter in zip(COLORS, quarters):
        ax.plot(
            quarter["year"],
            quarter["value"],
            marker="o",
            ms=3.5,
            lw=1.4,
            color=color,
            label=f"{quarter['name']} квартал",
        )
        grid = np.array([quarter["year"].min(), quarter["year"].max()])
        ax.plot(
            grid,
            quarter["intercept"] + quarter["slope"] * grid,
            color=color,
            ls="--",
            lw=1,
        )
    ax.set_xlabel("Год")
    ax.set_ylabel("Квартальная прибыль")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    path = savefig(fig, "task6_series.png")
    return {
        "n": len(df),
        "quarters": quarters,
        "mean_forecast": float(np.mean([row["forecast"] for row in quarters])),
        "common_slope": float(common.coef_[0]),
        "common_r2": float(common.score(X, df["value"].values)),
        "rss_sep": rss_sep,
        "rss_common": rss_common,
        "joint_mean": float(np.mean(joint_forecasts)),
        "path": path,
    }


def task7():
    df = load("cars.csv")
    X = df[["speed"]].values
    y = df["dist"].values
    model, pred = ols_fit(X, y)
    pred40 = float(model.predict([[40]])[0])
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.scatter(X[:, 0], y, color=COLORS[0], zorder=3, label="Наблюдения")
    x_obs = np.linspace(X.min(), X.max(), 50)
    x_ext = np.linspace(X.max(), 40, 20)
    ax.plot(
        x_obs,
        model.predict(x_obs.reshape(-1, 1)),
        color=COLORS[1],
        lw=2,
        label="МНК на диапазоне данных",
    )
    ax.plot(
        x_ext,
        model.predict(x_ext.reshape(-1, 1)),
        color=COLORS[1],
        lw=2,
        ls="--",
        label="Экстраполяция",
    )
    ax.scatter([40], [pred40], color=COLORS[3], s=40, zorder=4)
    ax.annotate(
        f"40 миль/ч\n{pred40:.1f} фута",
        xy=(40, pred40),
        xytext=(30, pred40 + 18),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "#444444"},
    )
    ax.set_xlabel("Скорость, мили в час")
    ax.set_ylabel("Тормозной путь, футы")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    path = savefig(fig, "task7_cars.png")
    return {
        "n": len(df),
        "speed_min": int(df["speed"].min()),
        "speed_max": int(df["speed"].max()),
        "dist_min": int(df["dist"].min()),
        "dist_max": int(df["dist"].max()),
        "intercept": float(model.intercept_),
        "slope": float(model.coef_[0]),
        "r2": float(r2_score(y, pred)),
        "pred40": pred40,
        "path": path,
    }


def task8():
    df = load("svmdata6.txt", sep="\t")
    X = df[["X"]].values
    y = df["Y"].values
    eps = np.linspace(0, 1.5, 31)
    mses, n_sv = [], []
    for value in eps:
        model = SVR(kernel="rbf", C=1.0, epsilon=float(value)).fit(X, y)
        pred = model.predict(X)
        mses.append(float(mean_squared_error(y, pred)))
        n_sv.append(int(model.support_.size))
    mses = np.array(mses)
    n_sv = np.array(n_sv)
    best = int(np.argmin(mses))
    zero_sv = np.where(n_sv == 0)[0]
    plateau = int(zero_sv[0]) if len(zero_sv) else None
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(eps, mses, color=COLORS[0], lw=2, marker="o", ms=3.5)
    ax.scatter([eps[best]], [mses[best]], color=COLORS[1], zorder=3)
    ax.set_xlabel("ε")
    ax.set_ylabel("Средний квадрат ошибки на обучении")
    ax.grid(alpha=0.3)
    path = savefig(fig, "task8_epsilon.png")
    return {
        "n": len(df),
        "x_min": float(X.min()),
        "x_max": float(X.max()),
        "y_min": float(y.min()),
        "y_max": float(y.max()),
        "y_var": float(np.var(y)),
        "eps": eps,
        "mses": mses,
        "n_sv": n_sv,
        "best": best,
        "plateau": plateau,
        "path": path,
    }


def task9():
    df = load("nsw74psid1.csv")
    features = [c for c in df.columns if c != "re78"]
    y = df["re78"].values
    X = df[features].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    tree_search = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        {"max_depth": list(range(1, 16))},
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    tree_search.fit(Xtr, ytr)
    tree = tree_search.best_estimator_
    linear = LinearRegression().fit(Xtr, ytr)
    scaler = StandardScaler().fit(Xtr)
    linear_std = LinearRegression().fit(scaler.transform(Xtr), ytr)
    svr = TransformedTargetRegressor(
        regressor=Pipeline(
            [("scaler", StandardScaler()), ("svr", SVR(kernel="rbf"))]
        ),
        transformer=StandardScaler(),
    )
    svr_search = GridSearchCV(
        svr,
        {
            "regressor__svr__C": [0.3, 1, 3, 10],
            "regressor__svr__epsilon": [0.05, 0.1, 0.2],
        },
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    svr_search.fit(Xtr, ytr)
    fitted = {
        "Дерево": tree_search,
        "Линейная регрессия": linear,
        "SVM-регрессия": svr_search,
    }
    rows = []
    for name, model in fitted.items():
        pred_tr = model.predict(Xtr)
        pred_te = model.predict(Xte)
        rows.append(
            {
                "name": name,
                "r2_train": float(r2_score(ytr, pred_tr)),
                "r2_test": float(r2_score(yte, pred_te)),
                "rmse": float(mean_squared_error(yte, pred_te) ** 0.5),
                "mae": float(mean_absolute_error(yte, pred_te)),
            }
        )
    baseline = np.full_like(yte, ytr.mean(), dtype=float)
    importances = [float(v) for v in tree.feature_importances_]
    std_coefs = [float(v) for v in linear_std.coef_]
    order = sorted(range(len(features)), key=lambda i: abs(std_coefs[i]), reverse=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labels = [row["name"] for row in rows]
    rmse = [row["rmse"] for row in rows]
    bars = ax.bar(labels, rmse, color=[COLORS[1], COLORS[0], COLORS[2]], width=0.62)
    ax.set_ylabel("RMSE на тестовой выборке")
    ax.grid(axis="y", alpha=0.3)
    for bar, value in zip(bars, rmse):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 80,
            f"{value:.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    path = savefig(fig, "task9_rmse.png")
    return {
        "n": len(df),
        "n_train": len(ytr),
        "n_test": len(yte),
        "zero_share": float(np.mean(y == 0)),
        "y_mean": float(y.mean()),
        "y_std": float(y.std(ddof=1)),
        "rows": rows,
        "baseline_rmse": float(mean_squared_error(yte, baseline) ** 0.5),
        "depth": int(tree_search.best_params_["max_depth"]),
        "tree_cv": float(tree_search.best_score_),
        "svr_params": svr_search.best_params_,
        "features": features,
        "importances": importances,
        "std_coefs": std_coefs,
        "order": order,
        "path": path,
    }


# ---------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------

def set_run_font(run, size=14, bold=False, italic=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attr), "Times New Roman")


def add_hyperlink(paragraph, url):
    relation_id = paragraph.part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relation_id)
    hyperlink.set(qn("w:history"), "1")
    new_run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rstyle = OxmlElement("w:rStyle")
    rstyle.set(qn("w:val"), "Hyperlink")
    rpr.append(rstyle)
    fonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        fonts.set(qn(attr), "Times New Roman")
    rpr.append(fonts)
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "28")
    rpr.append(size)
    size_cs = OxmlElement("w:szCs")
    size_cs.set(qn("w:val"), "28")
    rpr.append(size_cs)
    new_run.append(rpr)
    text = OxmlElement("w:t")
    text.text = url
    new_run.append(text)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_body(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.first_line_indent = Cm(1.25)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(12)
    run = paragraph.add_run(text)
    set_run_font(run, 14)
    return paragraph


def add_heading_text(doc, text, level):
    paragraph = doc.add_heading(text, level=level)
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.space_before = Pt(12)
    paragraph.paragraph_format.space_after = Pt(6)
    for run in paragraph.runs:
        set_run_font(run, 14, bold=True)
    return paragraph


def add_caption(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(12)
    run = paragraph.add_run(text)
    set_run_font(run, 12)
    return paragraph


def add_picture(doc, path, width=15.5):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run()
    run.add_picture(path, width=Cm(width))


def shade_header(cell):
    tc = cell._tc
    tcpr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F2F2F2")
    shd.set(qn("w:val"), "clear")
    tcpr.append(shd)


def fill_cell(cell, text, bold=False, size=11, align="center"):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = (
        WD_ALIGN_PARAGRAPH.CENTER if align == "center" else WD_ALIGN_PARAGRAPH.LEFT
    )
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.first_line_indent = Cm(0)
    run = paragraph.add_run(text)
    set_run_font(run, size, bold)


def add_table(doc, headers, rows, alignments=None, font_size=11, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.autofit = False
    for index, header in enumerate(headers):
        fill_cell(table.rows[0].cells[index], header, bold=True, size=font_size)
        shade_header(table.rows[0].cells[index])
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            align = "center"
            if alignments and alignments[index] == "left":
                align = "left"
            fill_cell(cells[index], value, size=font_size, align=align)
    if widths:
        table.autofit = False
        total = sum(widths)
        tbl = table._tbl
        tbl_pr = tbl.tblPr
        tbl_w = tbl_pr.find(qn("w:tblW"))
        if tbl_w is None:
            tbl_w = OxmlElement("w:tblW")
            tbl_pr.append(tbl_w)
        tbl_w.set(qn("w:w"), str(int(total * 567)))
        tbl_w.set(qn("w:type"), "dxa")
        grid = tbl.find(qn("w:tblGrid"))
        for index, child in enumerate(list(grid)):
            child.set(qn("w:w"), str(int(widths[index] * 567)))
        for row in table.rows:
            for index, cell in enumerate(row.cells):
                cell.width = Cm(widths[index])
    return table


def fmt(value, digits=3):
    return f"{value:.{digits}f}"


def content_width_twips(doc):
    section = doc.sections[0]
    width = section.page_width - section.left_margin - section.right_margin
    return str(int(width / 635))


def prepare_toc_styles(doc):
    """Пунктир и шрифт оглавления, как в отчёте по лабораторной №1."""
    styles = doc.styles.element
    tab_pos = content_width_twips(doc)
    for style_id, left in (("TOC1", None), ("TOC2", "420")):
        style = None
        for node in styles.findall(qn("w:style")):
            if node.get(qn("w:styleId")) == style_id:
                style = node
                break
        if style is None:
            continue
        ppr = style.find(qn("w:pPr"))
        if ppr is None:
            ppr = OxmlElement("w:pPr")
            style.append(ppr)
        tabs = ppr.find(qn("w:tabs"))
        if tabs is None:
            tabs = OxmlElement("w:tabs")
            ppr.append(tabs)
        for child in list(tabs):
            tabs.remove(child)
        tab = OxmlElement("w:tab")
        tab.set(qn("w:val"), "right")
        tab.set(qn("w:leader"), "dot")
        tab.set(qn("w:pos"), tab_pos)
        tabs.append(tab)
        if left:
            indent = ppr.find(qn("w:ind"))
            if indent is None:
                indent = OxmlElement("w:ind")
                ppr.append(indent)
            indent.set(qn("w:left"), left)
        rpr = style.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            style.append(rpr)
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.append(fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(attr), "Times New Roman")
        for tag, value in (("w:sz", "22"), ("w:szCs", "22")):
            node = rpr.find(qn(tag))
            if node is None:
                node = OxmlElement(tag)
                rpr.append(node)
            node.set(qn("w:val"), value)
        color = rpr.find(qn("w:color"))
        if color is None:
            color = OxmlElement("w:color")
            rpr.append(color)
        color.set(qn("w:val"), "000000")


def add_table_of_contents(doc):
    prepare_toc_styles(doc)
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title.paragraph_format.first_line_indent = Cm(0)
    title.paragraph_format.space_before = Pt(0)
    title.paragraph_format.space_after = Pt(12)
    title_pr = title._p.get_or_add_pPr()
    title_style = OxmlElement("w:pStyle")
    title_style.set(qn("w:val"), "TOC1")
    title_pr.append(title_style)
    run = title.add_run("Оглавление")
    set_run_font(run, 14, bold=True)

    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    begin.set(qn("w:dirty"), "true")
    run._r.append(begin)
    instruction = OxmlElement("w:instrText")
    instruction.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    instruction.text = r' TOC \o "1-2" \h \z \u '
    run._r.append(instruction)
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    run._r.append(separate)
    placeholder = paragraph.add_run("Оглавление")
    set_run_font(placeholder, 14)
    end = paragraph.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    end._r.append(fld_end)

    doc.add_page_break()
    settings = doc.settings.element
    update = settings.find(qn("w:updateFields"))
    if update is None:
        update = OxmlElement("w:updateFields")
        settings.append(update)
    update.set(qn("w:val"), "true")


def refresh_word_fields(path):
    """Word проставляет номера страниц в оглавлении."""
    script = r"""
$path = $env:LAB5_DOC
$word = $null
$doc = $null
try {
  $word = New-Object -ComObject Word.Application
  $word.Visible = $false
  $word.DisplayAlerts = 0
  $doc = $word.Documents.Open($path, $false, $false)
  $null = $doc.Fields.Update()
  for ($i = 1; $i -le $doc.TablesOfContents.Count; $i++) {
    $toc = $doc.TablesOfContents.Item($i)
    $toc.Update()
    $toc.UpdatePageNumbers()
  }
  $doc.Save()
  $doc.Close()
  $word.Quit()
  Write-Output "toc-ok"
} catch {
  if ($doc -ne $null) { $doc.Close($false) }
  if ($word -ne $null) { $word.Quit() }
  Write-Output $_.Exception.Message
  exit 1
}
"""
    env = os.environ.copy()
    env["LAB5_DOC"] = path
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    output = (completed.stdout or "") + (completed.stderr or "")
    if completed.returncode != 0 or "toc-ok" not in output:
        raise RuntimeError(output.strip() or "Не удалось обновить оглавление в Word")


def open_with_example_title():
    """Титульный лист берётся из отчёта по лабораторной №1 без перевёрстки."""
    example = os.path.join(os.path.dirname(BASE), "Лаба 1", "lab1_SafinaDA.docx")
    doc = Document(example)
    body = doc.element.body
    passed_break = False
    for child in list(body):
        if child.tag == qn("w:sectPr"):
            continue
        if not passed_break:
            for node in child.findall(".//" + qn("w:t")):
                if node.text:
                    node.text = node.text.replace(
                        "ЛАБОРАТОРНАЯ РАБОТА №1", "ЛАБОРАТОРНАЯ РАБОТА №5"
                    )
                    node.text = node.text.replace(
                        "«Классификация»", "«Линейная регрессия»"
                    )
            for br in child.findall(".//" + qn("w:br")):
                if br.get(qn("w:type")) == "page":
                    passed_break = True
            continue
        body.remove(child)
    if not passed_break:
        raise RuntimeError("В примере не найден разрыв страницы титульного листа")
    referenced = doc.element.xml
    for section in doc.sections:
        referenced += section.header._element.xml
        referenced += section.footer._element.xml
    for rel in list(doc.part.rels.values()):
        if "image" in rel.reltype and f'"{rel.rId}"' not in referenced:
            doc.part.drop_rel(rel.rId)
    return doc


def build_report(result):
    doc = open_with_example_title()
    add_table_of_contents(doc)
    t1 = result["task1"]
    add_heading_text(
        doc,
        "Задание 1. Выбор зависимой переменной в линейной регрессии",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "По набору reglab1.txt построить линейные регрессии с разными "
        "зависимыми переменными и выбрать наиболее подходящую модель.",
    )
    add_heading_text(doc, "Описание данных", 2)
    desc = t1["describe"]
    add_body(
        doc,
        f"Файл содержит {t1['n']} наблюдений и три столбца: z, x и y. "
        f"Переменная z меняется от {desc.loc['min', 'z']:.2f} до "
        f"{desc.loc['max', 'z']:.2f} (среднее {desc.loc['mean', 'z']:.2f}). "
        f"Признаки x и y лежат на отрезке от 0 до 1: средние равны "
        f"{desc.loc['mean', 'x']:.2f} и {desc.loc['mean', 'y']:.2f}. "
        "Масштабы столбцов различаются, поэтому сравнивать модели по "
        "остаточной сумме квадратов нельзя.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "Для каждого столбца построена обычная линейная регрессия методом "
        "наименьших квадратов: выбранный столбец считается откликом, два "
        "остальных — признаками. Свободный член включён. Качество сравнивается "
        "по коэффициенту детерминации R² и по скорректированному R². Оба "
        "показателя безразмерны и показывают долю дисперсии отклика, которую "
        "объясняет модель. Остаточная сумма квадратов и RMSE зависят от масштаба "
        "отклика и для выбора модели не используются.",
    )
    add_heading_text(doc, "Результаты", 2)
    best = t1["best"]
    others = [row for row in t1["rows"] if row["target"] != best["target"]]
    add_body(
        doc,
        "Оцененные уравнения: "
        + "; ".join(row["equation"] for row in t1["rows"])
        + f". Наибольший R² у модели с зависимой переменной {best['target']}: "
        f"{fmt(best['r2'])} (скорректированный {fmt(best['adj'])}). "
        f"У моделей с откликом {others[0]['target']} и {others[1]['target']} "
        f"коэффициенты детерминации равны {fmt(others[0]['r2'])} и "
        f"{fmt(others[1]['r2'])}.",
    )
    add_table(
        doc,
        ["Модель", "R²", "Скорректированный R²"],
        [
            [
                f"{row['target']} ~ {', '.join(row['preds'])}",
                fmt(row["r2"], 4),
                fmt(row["adj"], 4),
            ]
            for row in t1["rows"]
        ],
        alignments=["left", "center", "center"],
        widths=[7.0, 4.2, 4.8],
    )
    add_caption(doc, "Табл. 1. Качество регрессий с разными зависимыми переменными")
    add_picture(doc, t1["path"], 14.5)
    add_caption(doc, "Рис. 1. Коэффициент детерминации трёх моделей")
    add_body(
        doc,
        f"Уравнение {best['equation']} проходит почти через начало координат: "
        "оба коэффициента положительны и близки по величине, а x и y заданы "
        "в одном масштабе. Обратные регрессии описывают ту же линейную связь, "
        "но шум в них проецируется на другие оси, поэтому доля объяснённой "
        f"дисперсии ниже. Наиболее подходящей принята модель с откликом "
        f"{best['target']}.",
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        f"Из трёх возможных назначений зависимой переменной лучшее качество "
        f"даёт регрессия {best['target']} по двум оставшимся столбцам: "
        f"R² = {fmt(best['r2'])}. Сравнение выполнено по R², а не по RSS, "
        "потому что столбцы измерены в разных масштабах.",
    )

    t2 = result["task2"]
    add_heading_text(
        doc,
        "Задание 2. Сокращение числа признаков перебором подмножеств",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "Для данных reglab.txt реализовать перебор подмножеств: для каждого "
        "k от 0 до d найти набор признаков мощности k с минимальной остаточной "
        "суммой квадратов RSS и по этому перебору выбрать сокращённый набор. "
        "Полный набор из четырёх признаков условием задания исключается.",
    )
    add_heading_text(doc, "Описание данных", 2)
    add_body(
        doc,
        f"В файле {t2['n']} наблюдений. Отклик y принимает значения от "
        f"{fmt(t2['y_min'], 2)} до {fmt(t2['y_max'], 2)}. Признаки — x1, x2, "
        "x3 и x4, то есть d = 4.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "Для каждого k ∈ {0, 1, 2, 3, 4} просмотрены все сочетания из четырёх "
        "признаков. При k = 0 модель состоит из одного свободного члена. "
        "Для остальных сочетаний оценена линейная регрессия со свободным членом, "
        "и среди наборов одной мощности оставлен набор с минимальной RSS. "
        "Сама RSS для выбора k не годится: при добавлении признака она не растёт, "
        "поэтому минимум всегда оказывается у полного набора.",
    )
    add_body(
        doc,
        "Среди наборов с k < 4 сравнивались скорректированный R² (чем больше, "
        "тем лучше) и байесовский информационный критерий "
        "BIC = n·ln(RSS/n) + ln(n)·p, где p = k + 1 учитывает свободный член "
        "(чем меньше, тем лучше). Число параметров в штрафе BIC растёт "
        "логарифмом объёма выборки, поэтому лишний признак остаётся в модели "
        "только при заметном падении RSS.",
    )
    add_heading_text(doc, "Результаты", 2)
    table_rows = []
    for row in sorted(t2["rows"], key=lambda item: (item["k"], item["rss"])):
        table_rows.append(
            [
                str(row["k"]),
                row["label"],
                fmt(row["rss"], 3),
                fmt(row["r2"], 4),
                fmt(row["adj"], 4),
                fmt(row["bic"], 1),
            ]
        )
    add_table(
        doc,
        ["k", "Признаки", "RSS", "R²", "R² скорр.", "BIC"],
        table_rows,
        alignments=["center", "left", "center", "center", "center", "center"],
        font_size=10,
        widths=[1.4, 3.6, 2.4, 2.2, 2.6, 2.8],
    )
    add_caption(
        doc,
        "Табл. 2. Все подмножества признаков. Внутри одного k строки упорядочены по RSS",
    )
    add_picture(doc, t2["path"], 16.0)
    add_caption(
        doc,
        "Рис. 2. RSS, скорректированный R² и BIC лучшего подмножества каждой мощности. "
        "Пунктир — выбранное k",
    )
    chosen = t2["by_bic"]
    k1 = t2["best_by_k"][1]
    k2 = t2["best_by_k"][2]
    full = t2["full"]
    same = chosen["label"] == t2["by_adj"]["label"]
    if same:
        agree = (
            "Скорректированный R² и BIC среди допустимых наборов выбирают "
            f"одно и то же подмножество: {chosen['label']} (k = {chosen['k']})."
        )
    else:
        agree = (
            f"Скорректированный R² выбирает {t2['by_adj']['label']}, "
            f"BIC — {chosen['label']}. За основной принят набор BIC, "
            "поскольку штраф этого критерия прямо задан через число параметров."
        )
    add_body(
        doc,
        f"Лучший одиночный признак — {k1['label']}: R² = {fmt(k1['r2'], 3)}. "
        f"Добавление второго признака поднимает R² до {fmt(k2['r2'], 4)} "
        f"и снижает RSS с {fmt(k1['rss'], 1)} до {fmt(k2['rss'], 3)}. "
        f"Третий признак уменьшает RSS ещё с {fmt(k2['rss'], 3)} до "
        f"{fmt(chosen['rss'], 3)}, четвёртый — до {fmt(full['rss'], 3)}. "
        f"Полный набор имеет и наибольший скорректированный R² ({fmt(full['adj'], 4)}), "
        f"и наименьший BIC ({fmt(full['bic'], 1)}), но четыре признака не сокращают "
        "исходный список, поэтому он из выбора исключён. " + agree,
    )
    add_body(
        doc,
        "Уравнение выбранной модели: "
        + equation(chosen["intercept"], chosen["coefs"], chosen["names"])
        + f". Скорректированный R² = {fmt(chosen['adj'], 4)}, "
        f"BIC = {fmt(chosen['bic'], 1)}. Пара x1 и x2 уже объясняет почти всю "
        "дисперсию, однако относительное снижение RSS при добавлении x3 "
        "достаточно велико, чтобы BIC предпочёл три признака двум. "
        f"Переход к четырём признакам снижает RSS ещё до {fmt(full['rss'], 3)} "
        "и тоже уменьшает BIC, но полный набор не сокращает исходный список.",
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        f"Оптимальное сокращённое подмножество — {{{chosen['label']}}}. "
        "Оно лучшее по скорректированному R² и по BIC среди наборов мощности "
        "меньше четырёх. Решающий шаг алгоритма — переход от одного признака "
        "к двум; третий признак сохраняется, потому что всё ещё уменьшает RSS "
        "сильнее, чем это штрафует BIC.",
    )

    t3 = result["task3"]
    add_heading_text(
        doc,
        "Задание 3. Взвешенная регрессия возраста отложений от глубины",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "По файлу cygage.txt оценить зависимость возраста отложений от глубины "
        "залегания с весами наблюдений, сравнить её с обычным МНК и оценить "
        "качество.",
    )
    add_heading_text(doc, "Описание данных", 2)
    add_body(
        doc,
        f"Набор содержит {t3['n']} наблюдений и столбцы calAge (возраст), "
        "Depth (глубина) и Weight (вес наблюдения). Веса принимают значения "
        + ", ".join(fmt(w, 1) for w in t3["weights"])
        + ". Больший вес означает более надёжное наблюдение: точка с весом 1 "
        "влияет на оценку сильнее, чем точка с весом 0.1. В выборке есть "
        "опорное наблюдение нулевого возраста на нулевой глубине с весом 1.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "Построены две модели calAge = a + b·Depth. Обычный МНК минимизирует "
        "сумму квадратов остатков. Взвешенный МНК минимизирует сумму "
        "wᵢ(yᵢ − ŷᵢ)² с весами из столбца Weight. Кроме обычного R² посчитан "
        "взвешенный R² с теми же весами: он показывает, насколько хорошо линия "
        "попадает в надёжные наблюдения.",
    )
    add_heading_text(doc, "Результаты", 2)
    ols_m, wls_m = t3["models"]
    add_table(
        doc,
        ["Модель", "Свободный член", "Наклон", "R²", "Взвешенный R²", "RMSE"],
        [
            [
                row["name"],
                fmt(row["intercept"], 1),
                fmt(row["slope"], 2),
                fmt(row["r2"]),
                fmt(row["wr2"]),
                fmt(row["rmse"], 1),
            ]
            for row in t3["models"]
        ],
        font_size=10,
        widths=[3.6, 2.6, 2.0, 1.8, 2.8, 2.0],
    )
    add_caption(doc, "Табл. 3. Обычная и взвешенная регрессии возраста от глубины")
    add_picture(doc, t3["path"], 14.5)
    add_caption(
        doc,
        "Рис. 3. Возраст и глубина. Размер точки пропорционален весу наблюдения",
    )
    add_body(
        doc,
        f"Наклон почти не меняется: {fmt(ols_m['slope'], 2)} года на единицу "
        f"глубины у МНК и {fmt(wls_m['slope'], 2)} у взвешенной модели. "
        f"Свободный член снижается с {fmt(ols_m['intercept'], 0)} до "
        f"{fmt(wls_m['intercept'], 0)}. Так происходит из-за наблюдения "
        "(глубина 0, возраст 0) с весом 1: взвешенная прямая сильнее "
        "подтягивается к началу координат. Обычный R² при этом чуть падает, "
        f"с {fmt(ols_m['r2'])} до {fmt(wls_m['r2'])}, зато взвешенный R² "
        f"растёт с {fmt(ols_m['wr2'])} до {fmt(wls_m['wr2'])}. "
        f"RMSE, в котором все точки взяты с равным весом, равен "
        f"{fmt(ols_m['rmse'], 0)} у МНК и {fmt(wls_m['rmse'], 0)} у взвешенной "
        "модели: вторая слабее описывает малонадёжные точки, и именно это "
        "увеличивает обычный RMSE.",
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        f"Обе модели показывают тесную связь возраста с глубиной. Для поставленной "
        f"задачи подходит взвешенная регрессия: взвешенный R² = {fmt(wls_m['wr2'])}, "
        f"наклон {fmt(wls_m['slope'], 2)}. Веса меняют в основном свободный член, "
        "а оценку скорости роста возраста с глубиной оставляют около 21–22 лет "
        "на единицу глубины.",
    )

    t4 = result["task4"]
    add_heading_text(
        doc,
        "Задание 4. Гребневая регрессия на данных Лонгли",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "По файлу longley.csv, исключив Population, построить линейную регрессию "
        "отклика Employed и гребневую регрессию для "
        "λ = 10^(−3+0,2i), i = 0, …, 25. Сравнить ошибку на обучающей и тестовой "
        "выборках и объяснить результат.",
    )
    add_heading_text(doc, "Описание данных", 2)
    corr = t4["corr"]
    add_body(
        doc,
        f"Ряд Лонгли содержит {t4['n']} годовых наблюдений с 1947 по 1962 год. "
        "После исключения населения в модель входят дефлятор ВНП, ВНП, число "
        "безработных, численность вооружённых сил и год. Отклик — численность "
        f"занятых Employed (стандартное отклонение {fmt(t4['y_std'], 2)}). "
        f"Признаки сильно связаны между собой: корреляция ВНП и года равна "
        f"{fmt(corr.loc['GNP', 'Year'], 2)}, дефлятора и года — "
        f"{fmt(corr.loc['GNP.deflator', 'Year'], 2)}. С Employed корреляции ВНП "
        f"и года равны {fmt(corr.loc['GNP', 'Employed'], 2)} и "
        f"{fmt(corr.loc['Year', 'Employed'], 2)}.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "Наблюдения случайно разделены пополам (по 8 объектов) функцией "
        "train_test_split с random_state = 42. Признаки стандартизованы по "
        "обучающей выборке: из каждого столбца вычтено обучающее среднее и "
        "результат поделён на обучающее стандартное отклонение. Без этого штраф "
        "гребневой регрессии по-разному давил бы признаки разного масштаба. "
        "Отклик не стандартизовался, чтобы ошибка осталась в исходных единицах Employed.",
    )
    add_body(
        doc,
        "Гребневая регрессия минимизирует RSS + λ‖β‖². Свободный член не "
        "штрафуется, параметр λ совпадает с alpha реализации sklearn.ridge.Ridge. "
        "Обычный МНК соответствует λ = 0 и на сетку не попадает: сетка начинается "
        "с 10⁻³. Ошибка — средний квадрат отклонения прогноза от факта, отдельно "
        "на обучении и на тесте. Число обусловленности стандартизованной "
        f"обучающей матрицы равно {fmt(t4['cond'], 1)}.",
    )
    add_heading_text(doc, "Результаты", 2)
    error_rows = [
        [
            "0 (МНК)",
            fmt(t4["ols_train"], 3),
            fmt(t4["ols_test"], 3),
            fmt(t4["ols_train"] ** 0.5, 3),
            fmt(t4["ols_test"] ** 0.5, 3),
        ]
    ]
    for row in t4["shown"]:
        error_rows.append(
            [
                fmt(row["lam"], 3),
                fmt(row["train"], 3),
                fmt(row["test"], 3),
                fmt(row["train"] ** 0.5, 3),
                fmt(row["test"] ** 0.5, 3),
            ]
        )
    add_table(
        doc,
        ["λ", "MSE, обучение", "MSE, тест", "RMSE, обучение", "RMSE, тест"],
        error_rows,
        font_size=10,
        widths=[2.4, 3.2, 3.0, 3.4, 3.0],
    )
    add_caption(
        doc,
        "Табл. 4. Ошибка МНК и гребневой регрессии на выбранных значениях λ",
    )
    add_picture(doc, t4["path"], 15.2)
    add_caption(
        doc,
        "Рис. 4. Средний квадрат ошибки гребневой регрессии в зависимости от λ. "
        "Горизонтальные линии — ошибка МНК",
    )
    coef_pick = [t4["shown"][0], t4["shown"][3], t4["shown"][5]]
    coef_headers = ["Признак", "МНК", "λ = 0.001", "λ = 1", "λ = 100"]
    coef_rows = []
    for index, feature in enumerate(t4["features"]):
        coef_rows.append(
            [
                t4["labels"][feature],
                fmt(t4["ols_coefs"][index], 2),
                fmt(coef_pick[0]["coefs"][index], 2),
                fmt(coef_pick[1]["coefs"][index], 2),
                fmt(coef_pick[2]["coefs"][index], 2),
            ]
        )
    add_table(
        doc,
        coef_headers,
        coef_rows,
        alignments=["left", "center", "center", "center", "center"],
        font_size=10,
        widths=[4.0, 2.4, 3.0, 2.6, 2.8],
    )
    add_caption(
        doc,
        "Табл. 5. Коэффициенты при стандартизованных признаках. "
        "Свободный член не штрафуется и в таблицу не входит",
    )
    best_i = t4["best_index"]
    add_body(
        doc,
        f"На обучении МНК достигает MSE = {fmt(t4['ols_train'], 3)} "
        f"(RMSE = {fmt(t4['ols_train'] ** 0.5, 3)}). На тесте MSE = "
        f"{fmt(t4['ols_test'], 3)} (RMSE = {fmt(t4['ols_test'] ** 0.5, 3)}, "
        f"R² = {fmt(t4['ols_r2_test'])}). Это меньше стандартного отклонения "
        f"Employed ({fmt(t4['y_std'], 2)}), то есть прогноз в абсолютных "
        "единицах точный, хотя разрыв между обучением и тестом заметен: "
        "восемь точек и пять связанных признаков оставляют модели мало запаса.",
    )
    add_body(
        doc,
        "Коэффициенты МНК это подтверждают. ВНП и год коррелируют почти "
        f"единицей и оба положительно связаны с Employed, но коэффициент года "
        f"равен {fmt(t4['ols_coefs'][4], 2)}, а коэффициент ВНП — "
        f"{fmt(t4['ols_coefs'][1], 2)}. Противоположные знаки при почти "
        "одинаковых столбцах — типичный след мультиколлинеарности: модель "
        "компенсирует один признак другим.",
    )
    add_body(
        doc,
        f"На сетке λ тестовая ошибка минимальна в левом конце, при "
        f"λ = {fmt(float(t4['lambdas'][best_i]), 3)}: MSE = "
        f"{fmt(float(t4['test_mse'][best_i]), 3)}. Это уже хуже МНК "
        f"({fmt(t4['ols_test'], 3)}). Дальше обе кривые растут, и при λ = 100 "
        f"тестовая MSE достигает {fmt(float(t4['test_mse'][-1]), 2)}. "
        "Сжатие коэффициентов видно в табл. 5: к λ = 100 все они близки к нулю. "
        "Штраф убирает как раз ту комбинацию больших коэффициентов разного знака, "
        "которой МНК пользуется на коллинеарных признаках. Смещение от этого "
        "штрафа на выбранном разбиении больше, чем выигрыш от снижения разброса "
        "оценки. При восьми тестовых точках сама величина ошибки шумная, но "
        "направление кривых однозначное: с ростом λ ошибка не падает.",
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        "Мультиколлинеарность в ряде Лонгли есть, однако на случайном разбиении "
        "пополам гребневая регрессия не улучшает тестовую ошибку ни при одном "
        "λ из заданной сетки. Лучшей остаётся обычная линейная регрессия. "
        "Рост λ монотонно увеличивает и обучающую, и тестовую MSE, потому что "
        "общий временной тренд в признаках для Employed содержательный, и "
        "его сжатие добавляет смещение.",
    )

    t5 = result["task5"]
    add_heading_text(
        doc,
        "Задание 5. Динамика европейских фондовых индексов",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "По ежедневным котировкам закрытия из eustock.csv построить общий график "
        "четырёх бирж, оценить линейный тренд каждой биржи отдельно и совместную "
        "модель, затем численно указать биржу с наибольшей динамикой.",
    )
    add_heading_text(doc, "Описание данных", 2)
    add_body(
        doc,
        f"Файл содержит {t5['n']} торговых дней и четыре индекса: DAX (Германия), "
        "SMI (Швейцария), CAC (Франция) и FTSE (Великобритания). Дат в файле нет, "
        "поэтому время задано порядковым номером наблюдения. Уровни индексов "
        "различаются, поэтому рядом с наклоном в пунктах посчитан относительный "
        "темп.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "Для каждой биржи оценена модель «котировка = a + b·t». Число b — "
        "изменение индекса в пунктах за один торговый день; оно и принято за "
        "численную меру динамики. Дополнительно оценена регрессия логарифма "
        "котировки на t: коэффициент переведён в процент за день и не зависит "
        "от того, что один индекс номинирован выше другого. Совместная модель "
        "построена на длинной таблице всех четырёх рядов. В ограниченном варианте "
        "у бирж общий наклон и свой уровень. В полном варианте у каждой биржи "
        "свой наклон; такая модель повторяет четыре отдельные регрессии.",
    )
    add_heading_text(doc, "Результаты", 2)
    add_picture(doc, t5["path"], 16.0)
    add_caption(doc, "Рис. 5. Котировки закрытия четырёх бирж")
    by_slope = sorted(t5["series"], key=lambda row: row["slope"], reverse=True)
    by_log = sorted(t5["series"], key=lambda row: row["log_pct"], reverse=True)
    add_table(
        doc,
        ["Биржа", "Наклон, пунктов/день", "R²", "Темп ln(котировки), %/день"],
        [
            [row["name"], fmt(row["slope"], 3), fmt(row["r2"]), fmt(row["log_pct"], 4)]
            for row in by_slope
        ],
        alignments=["left", "center", "center", "center"],
        font_size=10,
        widths=[5.2, 3.8, 2.2, 4.6],
    )
    add_caption(
        doc,
        "Табл. 6. Линейная динамика бирж. Строки упорядочены по наклону в пунктах",
    )
    leader, last = by_slope[0], by_slope[-1]
    by_code = {row["code"]: row for row in t5["series"]}
    add_body(
        doc,
        f"Наибольший наклон у {leader['name']}: {fmt(leader['slope'], 3)} пункта "
        f"за торговый день при R² = {fmt(leader['r2'])}. Наименьший у "
        f"{last['name']}: {fmt(last['slope'], 3)} пункта в день, R² = {fmt(last['r2'])}. "
        f"По логарифмическому темпу порядок на краях тот же: "
        f"{by_log[0]['code']} растёт на {fmt(by_log[0]['log_pct'], 4)}% в день, "
        f"{by_log[-1]['code']} — на {fmt(by_log[-1]['log_pct'], 4)}% в день. "
        f"DAX и FTSE в пунктах близки ({fmt(by_code['DAX']['slope'], 3)} и "
        f"{fmt(by_code['FTSE']['slope'], 3)}), но относительный темп DAX выше "
        f"({fmt(by_code['DAX']['log_pct'], 4)}% против "
        f"{fmt(by_code['FTSE']['log_pct'], 4)}% в день). "
        "Вывод о лидере от этого не меняется.",
    )
    add_body(
        doc,
        f"Совместная модель с общим наклоном даёт {fmt(t5['common_slope'], 3)} "
        f"пункта в день и R² = {fmt(t5['common_r2'])}. Модель со своим наклоном "
        f"у каждой биржи повышает R² до {fmt(t5['full_r2'])}. Общий наклон "
        "усредняет заведомо разную скорость роста и занижает динамику SMI. "
        "Численное сравнение поэтому проведено по отдельным коэффициентам, "
        "а не по виду кривых на рис. 5.",
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        f"Наибольшая динамика у биржи {leader['code']}. Она лидирует и по "
        f"приросту в пунктах ({fmt(leader['slope'], 3)} за день), и по "
        f"логарифмическому темпу ({fmt(leader['log_pct'], 4)}% за день). "
        f"Наименьшая динамика у {last['code']}.",
    )

    t6 = result["task6"]
    add_heading_text(
        doc,
        "Задание 6. Квартальная прибыль Johnson & Johnson",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "По ряду JohnsonJohnson.csv сравнить динамику квартальной прибыли, "
        "построить отдельные и совместную линейные регрессии и дать прогноз "
        "на 2016 год по каждому кварталу и в среднем за год.",
    )
    add_heading_text(doc, "Описание данных", 2)
    add_body(
        doc,
        f"Файл содержит {t6['n']} наблюдения: квартальную прибыль с I квартала "
        "1960 года по IV квартал 1980 года, по 21 году на каждый квартал. "
        "В начале ряда прибыль меньше 1, в 1980 году она составляет примерно "
        "от 12 до 16 в зависимости от квартала. IV квартал на всём промежутке "
        "ниже трёх остальных.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "На одном графике построены четыре квартальных ряда и пунктиром — "
        "их линейные тренды на 1960–1980 годах. Для каждого квартала оценена "
        "модель «прибыль = a + b·год». Коэффициент b — прирост прибыли за год, "
        "то есть динамика доходности. Совместная модель использует все 84 точки, "
        "общий наклон и отдельные свободные члены кварталов. Прогноз на 2016 год "
        "получен подстановкой года в квартальные уравнения. Средний прогноз за "
        "год — среднее арифметическое четырёх квартальных прогнозов. 2016 год "
        "лежит далеко за пределами наблюдений, поэтому числа ниже — ответ "
        "линейной модели, а не оценка фактической прибыли компании.",
    )
    add_heading_text(doc, "Результаты", 2)
    add_picture(doc, t6["path"], 15.5)
    add_caption(
        doc,
        "Рис. 6. Квартальная прибыль Johnson & Johnson и линейные тренды",
    )
    by_q = sorted(t6["quarters"], key=lambda row: row["q"])
    forecast_rows = [
        [
            row["name"],
            fmt(row["slope"], 3),
            fmt(row["r2"], 3),
            fmt(row["forecast"], 2),
        ]
        for row in by_q
    ]
    forecast_rows.append(["Среднее за год", "—", "—", fmt(t6["mean_forecast"], 2)])
    add_table(
        doc,
        ["Квартал", "Наклон, единиц/год", "R²", "Прогноз на 2016 год"],
        forecast_rows,
        widths=[3.6, 4.0, 3.0, 4.4],
    )
    add_caption(
        doc,
        "Табл. 7. Динамика квартальной прибыли и линейный прогноз на 2016 год",
    )
    fastest = max(t6["quarters"], key=lambda row: row["slope"])
    slowest = min(t6["quarters"], key=lambda row: row["slope"])
    add_body(
        doc,
        f"Наибольший наклон у {fastest['name']} квартала: {fmt(fastest['slope'], 3)} "
        f"при R² = {fmt(fastest['r2'])}. Наименьший у {slowest['name']} квартала: "
        f"{fmt(slowest['slope'], 3)} при R² = {fmt(slowest['r2'])}. "
        "I и II кварталы близки к III (наклоны около 0,69). Линейный тренд "
        "внутри 1960–1980 годов объясняет от 84% до 93% дисперсии квартального ряда.",
    )
    add_body(
        doc,
        f"Совместная модель с общим наклоном даёт {fmt(t6['common_slope'], 3)} "
        f"единицы в год и R² = {fmt(t6['common_r2'])}. Сумма RSS четырёх "
        f"отдельных моделей равна {fmt(t6['rss_sep'], 1)}, RSS совместной модели — "
        f"{fmt(t6['rss_common'], 1)}. Отдельные наклоны нужны в первую очередь "
        f"из-за более медленного {slowest['name']} квартала. Средние прогнозы "
        f"на 2016 год совпадают и равны {fmt(t6['mean_forecast'], 2)}: годы во "
        "всех кварталах одни и те же, поэтому общий наклон равен среднему "
        "квартальных наклонов. По кварталам прогнозы различаются, поэтому в ответ "
        "взяты отдельные модели. На рис. 6 прямые в начале периода "
        "уходят ниже нуля, хотя фактическая прибыль положительна, а к 1980 году "
        "снова оказываются ниже наблюдений. Ряд растёт с ускорением, и линейная "
        "модель эту скорость усредняет. Продолжение до 2016 года, около 29–38 "
        "по кварталам, уже не переносит видимую кривизну.",
    )
    add_heading_text(doc, "Выводы", 2)
    forecasts = ", ".join(
        f"{row['name']} — {fmt(row['forecast'], 2)}" for row in by_q
    )
    add_body(
        doc,
        f"Наибольшая динамика доходности — в {fastest['name']} квартале, "
        f"наименьшая — в {slowest['name']}. Прогноз линейной модели на 2016 год: "
        f"{forecasts}. Средняя прибыль по году — {fmt(t6['mean_forecast'], 2)}.",
    )

    t7 = result["task7"]
    add_heading_text(
        doc,
        "Задание 7. Тормозной путь автомобиля",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "По данным cars.csv построить регрессию тормозного пути от скорости, "
        "показать её на графике и оценить путь при скорости 40 миль в час.",
    )
    add_heading_text(doc, "Описание данных", 2)
    add_body(
        doc,
        f"Файл содержит {t7['n']} измерений 1920-х годов. Скорость задана в милях "
        f"в час и лежит от {t7['speed_min']} до {t7['speed_max']}, тормозной путь — "
        f"в футах и лежит от {t7['dist_min']} до {t7['dist_max']}. Скорость 40 миль "
        "в час в выборке не встречается.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "Оценена линейная модель dist = a + b·speed по всем 50 наблюдениям. "
        "Прогноз при 40 милях в час получен подстановкой скорости в это уравнение. "
        "На графике прямая на диапазоне наблюдений показана сплошной линией, "
        "продолжение до 40 миль в час — пунктиром.",
    )
    add_heading_text(doc, "Результаты", 2)
    add_picture(doc, t7["path"], 14.8)
    add_caption(
        doc,
        "Рис. 7. Тормозной путь и скорость. Пунктир — экстраполяция до 40 миль в час",
    )
    add_body(
        doc,
        f"Уравнение модели: dist = {fmt(t7['intercept'], 2)} + {fmt(t7['slope'], 2)}·speed. "
        f"Коэффициент детерминации R² = {fmt(t7['r2'])}: скорость объясняет около "
        f"двух третей разброса тормозного пути. При скорости 40 миль в час модель "
        f"даёт {fmt(t7['pred40'], 1)} фута. Свободный член отрицательный "
        f"({fmt(t7['intercept'], 1)} фута), поэтому прямую не следует читать как "
        "физический закон при нулевой скорости. Наклон содержателен внутри "
        "наблюдаемых скоростей: около 3,9 фута дополнительного пути на каждую "
        "милю в час. Значение 40 миль в час находится за правой границей выборки "
        f"({t7['speed_max']} миль в час), и ответ является экстраполяцией.",
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        f"Линейная модель оценивает тормозной путь при 40 милях в час в "
        f"{fmt(t7['pred40'], 1)} фута. R² = {fmt(t7['r2'])}. Результат относится "
        "к продолжению прямой за пределы 4–25 миль в час, на которых собраны измерения.",
    )

    t8 = result["task8"]
    add_heading_text(
        doc,
        "Задание 8. SVM-регрессия и ширина ε-трубки",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "На данных svmdata6.txt построить SVR с ядром RBF и C = 1 и проследить, "
        "как средний квадрат ошибки на обучающей выборке зависит от ε.",
    )
    add_heading_text(doc, "Описание данных", 2)
    add_body(
        doc,
        f"Файл содержит {t8['n']} точку. Признак X меняется от {fmt(t8['x_min'], 1)} "
        f"до {fmt(t8['x_max'], 1)}, отклик Y — от {fmt(t8['y_min'], 2)} до "
        f"{fmt(t8['y_max'], 2)}. Дисперсия Y равна {fmt(t8['y_var'])}. "
        "Отдельной тестовой выборки задание не предусматривает: ошибка считается "
        "на тех же точках, по которым обучается модель.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "Использован sklearn.svm.SVR с ядром rbf и C = 1. Параметр ε задаёт "
        "полуширину трубки, внутри которой остаток не штрафуется. Сетка ε — "
        "31 значение от 0 до 1,5. Для каждого значения модель обучена на всех "
        "точках, после чего посчитаны средний квадрат ошибки и число опорных "
        "векторов. SVR минимизирует ε-нечувствительную функцию потерь с штрафом "
        "на норму весов, а не средний квадрат ошибки, поэтому кривая MSE не "
        "обязана быть монотонной.",
    )
    add_heading_text(doc, "Результаты", 2)
    add_picture(doc, t8["path"], 14.8)
    add_caption(
        doc,
        "Рис. 8. Средний квадрат ошибки SVR на обучающей выборке в зависимости от ε",
    )
    best = t8["best"]
    eps_best = float(t8["eps"][best])
    mse_best = float(t8["mses"][best])
    mse0 = float(t8["mses"][0])
    sv0 = int(t8["n_sv"][0])
    sv_best = int(t8["n_sv"][best])
    if t8["plateau"] is None:
        plateau_text = "На рассмотренной сетке модель не вырождается в константу."
    else:
        p = t8["plateau"]
        plateau_text = (
            f"Начиная с ε = {fmt(float(t8['eps'][p]), 2)} опорных векторов не "
            f"остаётся, прогноз становится константой, и MSE выходит на полку "
            f"{fmt(float(t8['mses'][p]))}. Это значение близко к дисперсии Y "
            f"({fmt(t8['y_var'])}): константа почти не объясняет отклик."
        )
    add_body(
        doc,
        f"Минимум обучающей MSE на сетке равен {fmt(mse_best, 4)} при "
        f"ε = {fmt(eps_best, 2)}. При ε = 0 ошибка чуть выше, {fmt(mse0, 4)}, "
        f"и опорными являются все {sv0} точек. При ε = {fmt(eps_best, 2)} "
        f"опорных векторов уже {sv_best}: небольшая трубка снимает штраф с "
        "мелких остатков, и при фиксированном C = 1 модель тратит запас "
        "гибкости на форму кривой. Дальше рост ε расширяет трубку, число опорных "
        "векторов падает, и средний квадрат ошибки растёт. " + plateau_text,
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        "Параметр ε управляет тем, какие остатки модель согласна игнорировать. "
        "Слишком узкая трубка при C = 1 не даёт наименьшей MSE на обучении. "
        "После минимума дальнейшее увеличение ε ухудшает квадратичную точность "
        "и в пределе сводит SVR к константе.",
    )

    t9 = result["task9"]
    add_heading_text(
        doc,
        "Задание 9. Сравнение дерева, линейной регрессии и SVM для re78",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "По файлу nsw74psid1.csv построить регрессионное дерево, линейную "
        "регрессию и SVM-регрессию для заработка re78, сравнить качество и "
        "выбрать модель.",
    )
    add_heading_text(doc, "Описание данных", 2)
    add_body(
        doc,
        f"Набор содержит {t9['n']} наблюдений. Отклик re78 — заработок 1978 года "
        f"(среднее {fmt(t9['y_mean'], 0)}, стандартное отклонение "
        f"{fmt(t9['y_std'], 0)}). Нулевой заработок имеют "
        f"{fmt(100 * t9['zero_share'], 1)}% объектов. Признаки: участие в программе "
        "(trt), возраст, число лет обучения, индикаторы black, hisp, marr и nodeg, "
        "а также заработки re74 и re75.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        f"Выборка разделена на обучение и тест в отношении 70/30 "
        f"({t9['n_train']} и {t9['n_test']} объектов, random_state = 42). "
        "Глубина дерева выбиралась на обучении пятикратной кросс-валидацией "
        "по R² среди значений от 1 до 15. Линейная модель — обычный МНК со "
        "свободным членом. Для SVM использован SVR с ядром RBF. Признаки и "
        "отклик стандартизовались внутри конвейера, чтобы ε и штраф C не "
        "зависели от масштаба заработка. По сетке C ∈ {0,3; 1; 3; 10} и "
        "ε ∈ {0,05; 0,1; 0,2} параметры выбраны трёхкратной кросс-валидацией "
        "по RMSE. Итоговое сравнение — R², RMSE и MAE на одной и той же "
        "тестовой выборке, в долларах исходного отклика.",
    )
    add_heading_text(doc, "Результаты", 2)
    add_table(
        doc,
        ["Модель", "R², обучение", "R², тест", "RMSE, тест", "MAE, тест"],
        [
            [
                row["name"],
                fmt(row["r2_train"]),
                fmt(row["r2_test"]),
                fmt(row["rmse"], 0),
                fmt(row["mae"], 0),
            ]
            for row in t9["rows"]
        ],
        alignments=["left", "center", "center", "center", "center"],
        font_size=10,
        widths=[4.4, 2.8, 2.6, 2.8, 2.6],
    )
    add_caption(doc, "Табл. 8. Качество трёх регрессий для заработка re78")
    add_picture(doc, t9["path"], 14.2)
    add_caption(doc, "Рис. 9. Тестовая RMSE трёх моделей")
    winner = min(t9["rows"], key=lambda row: row["rmse"])
    by_name = {row["name"]: row for row in t9["rows"]}
    svr_c = t9["svr_params"]["regressor__svr__C"]
    svr_eps = t9["svr_params"]["regressor__svr__epsilon"]
    coef_rows = []
    for index in t9["order"]:
        coef_rows.append(
            [
                t9["features"][index],
                fmt(t9["std_coefs"][index], 0),
                fmt(100 * t9["importances"][index], 1) + "%",
            ]
        )
    add_table(
        doc,
        ["Признак", "Коэффициент МНК на 1 СКО", "Важность в дереве"],
        coef_rows,
        alignments=["left", "center", "center"],
        font_size=10,
        widths=[4.0, 6.0, 5.0],
    )
    add_caption(
        doc,
        "Табл. 9. Вклад признаков. Коэффициент МНК показывает изменение re78 "
        "при росте признака на одно обучающее стандартное отклонение",
    )
    top = t9["order"][0]
    add_body(
        doc,
        f"Кросс-валидация выбирает дерево глубины {t9['depth']} "
        f"(средний R² на проверках {fmt(t9['tree_cv'])}). Для SVR выбраны "
        f"C = {svr_c} и ε = {svr_eps} в единицах стандартизованного отклика. "
        f"На тесте лучшая RMSE у модели «{winner['name']}»: "
        f"{fmt(winner['rmse'], 0)} при R² = {fmt(winner['r2_test'])}. "
        f"Линейная регрессия и SVR почти совпадают "
        f"(RMSE {fmt(by_name['Линейная регрессия']['rmse'], 0)} и "
        f"{fmt(by_name['SVM-регрессия']['rmse'], 0)}). Дерево хуже: "
        f"RMSE {fmt(by_name['Дерево']['rmse'], 0)}. Константный прогноз "
        f"средним обучающей выборки даёт RMSE {fmt(t9['baseline_rmse'], 0)}, "
        "так что все три модели лучше наивного ориентира.",
    )
    add_body(
        doc,
        f"И дерево, и линейная модель опираются на прошлые заработки. "
        f"Наибольший стандартизованный коэффициент у {t9['features'][top]} "
        f"({fmt(t9['std_coefs'][top], 0)} долларов на одно стандартное отклонение). "
        f"В дереве важность re75 равна {fmt(100 * t9['importances'][t9['features'].index('re75')], 1)}%, "
        f"re74 — {fmt(100 * t9['importances'][t9['features'].index('re74')], 1)}%, "
        "остальные признаки не используются. Ступенчатое разбиение глубины 3 "
        "грубее прямой, поэтому дерево проигрывает. SVR на обучении достигает "
        f"R² = {fmt(by_name['SVM-регрессия']['r2_train'])} против "
        f"{fmt(by_name['Линейная регрессия']['r2_train'])} у МНК, но на тесте "
        "этот запас не сохраняется. Линейная модель при этом почти не расходится "
        "между обучением и тестом.",
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        "Оптимальной выбрана линейная регрессия. На тестовой выборке её RMSE "
        "и R² не хуже, чем у настроенной SVM-регрессии, а модель проще и не "
        "показывает дополнительного подгона под обучение. Регрессионное дерево "
        "глубины 3 использует только re74 и re75 и уступает обеим гладким моделям. "
        "Доля объяснённой дисперсии около 0,58 ожидаема: в отклике много нулей "
        "и крупный индивидуальный разброс, который признаки 1974–1975 годов "
        "не закрывают.",
    )

    add_heading_text(doc, "Приложение", 1)
    source = doc.add_paragraph()
    source.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    source.paragraph_format.first_line_indent = Cm(1.25)
    source.paragraph_format.space_before = Pt(12)
    source.paragraph_format.space_after = Pt(12)
    run = source.add_run(
        "Исходный код решения всех заданий размещён аналогично предыдущим "
        "лабораторным работам в том же репозитории:"
    )
    set_run_font(run, 14)

    link = doc.add_paragraph()
    link.paragraph_format.first_line_indent = Cm(1.25)
    link.paragraph_format.space_before = Pt(12)
    link.paragraph_format.space_after = Pt(12)
    break_run = link.add_run()
    set_run_font(break_run, 14)
    break_run.add_break()
    add_hyperlink(link, REPO_URL)

    trailing = doc.add_paragraph()
    trailing.paragraph_format.first_line_indent = Cm(1.25)
    trailing.paragraph_format.space_before = Pt(12)
    trailing.paragraph_format.space_after = Pt(12)
    out = os.path.join(BASE, "lab5_SafinaDA.docx")
    doc.save(out)
    return out


def main():
    print("Задание 1...")
    task1_result = task1()
    print("Задание 2...")
    task2_result = task2()
    print("Задание 3...")
    task3_result = task3()
    print("Задание 4...")
    task4_result = task4()
    print("Задание 5...")
    task5_result = task5()
    print("Задание 6...")
    task6_result = task6()
    print("Задание 7...")
    task7_result = task7()
    print("Задание 8...")
    task8_result = task8()
    print("Задание 9...")
    task9_result = task9()
    print("Отчёт...")
    path = build_report(
        {
            "task1": task1_result,
            "task2": task2_result,
            "task3": task3_result,
            "task4": task4_result,
            "task5": task5_result,
            "task6": task6_result,
            "task7": task7_result,
            "task8": task8_result,
            "task9": task9_result,
        }
    )
    print(path)
    print("Оглавление...")
    refresh_word_fields(path)
    print(path)


if __name__ == "__main__":
    main()
