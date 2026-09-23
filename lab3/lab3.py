# -*- coding: utf-8 -*-
"""Лабораторная работа 3. Кластеризация.

Запуск из папки работы:
    python lab3.py

Считает четыре задания, сохраняет рисунки в figs/ и собирает отчёт
lab3_SafinaDA.docx.
"""

import os
import warnings

os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import load_sample_image
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figs")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

STATES = [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado",
    "Connecticut", "Delaware", "Florida", "Georgia", "Hawaii", "Idaho",
    "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana",
    "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota",
    "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
    "New Hampshire", "New Jersey", "New Mexico", "New York",
    "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon",
    "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota",
    "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
    "West Virginia", "Wisconsin", "Wyoming",
]

K_RANGE = range(2, 9)
ITER_GRID = [1, 2, 3, 5, 10, 20, 50, 300]
N_RANDOM_STARTS = 40


def load_points(name):
    path = os.path.join(BASE, name)
    return pd.read_csv(path, sep="\t", header=None).values.astype(float)


def internal_metrics(X, labels):
    """Метрики по точкам, не отмеченным как шум (метка -1)."""
    mask = labels != -1
    kept = labels[mask]
    n_clusters = len(set(kept))
    noise = float(np.mean(labels == -1))
    if n_clusters < 2 or mask.sum() < n_clusters + 1:
        return {
            "silhouette": None,
            "calinski": None,
            "davies": None,
            "n_clusters": int(n_clusters),
            "noise": noise,
        }
    return {
        "silhouette": float(silhouette_score(X[mask], kept)),
        "calinski": float(calinski_harabasz_score(X[mask], kept)),
        "davies": float(davies_bouldin_score(X[mask], kept)),
        "n_clusters": int(n_clusters),
        "noise": noise,
    }


def scan_k(X, method):
    rows = []
    for k in K_RANGE:
        if method == "kmeans":
            labels = KMeans(
                n_clusters=k, n_init=10, random_state=42
            ).fit_predict(X)
            inertia = float(
                KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_
            )
        else:
            labels = AgglomerativeClustering(
                n_clusters=k, linkage="ward"
            ).fit_predict(X)
            inertia = None
        metrics = internal_metrics(X, labels)
        metrics.update({"k": k, "inertia": inertia, "labels": labels})
        rows.append(metrics)
    return rows


def select_k(rows):
    """Максимум silhouette.

    Если другое k уступает лучшему меньше чем на 0.05 и при этом лучше
    и по Calinski–Harabasz, и по Davies–Bouldin, берётся оно.
    """
    best = max(rows, key=lambda row: row["silhouette"])
    rivals = [
        row
        for row in rows
        if row["k"] != best["k"]
        and best["silhouette"] - row["silhouette"] <= 0.05
        and row["calinski"] > best["calinski"]
        and row["davies"] < best["davies"]
    ]
    if not rivals:
        return best
    return min(rivals, key=lambda row: (row["davies"], -row["calinski"]))


def k_distance_knee(X, min_samples):
    distances = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0]
    kd = np.sort(distances[:, -1])
    x = np.linspace(0.0, 1.0, len(kd))
    span = kd[-1] - kd[0]
    y = (kd - kd[0]) / span if span > 0 else np.zeros_like(kd)
    deviation = np.abs(y - x)
    index = int(np.argmax(deviation))
    return float(kd[index]), kd


def task1():
    frame = pd.read_csv(os.path.join(BASE, "pluton.csv"))
    X = frame.values.astype(float)
    variance_share = X.var(axis=0) / X.var(axis=0).sum()

    raw_ref = KMeans(n_clusters=3, n_init=20, random_state=42).fit(X)
    scaler = StandardScaler().fit(X)
    X_std = scaler.transform(X)
    std_ref = KMeans(n_clusters=3, n_init=20, random_state=42).fit(X_std)
    same_partition = float(adjusted_rand_score(raw_ref.labels_, std_ref.labels_))

    centers = scaler.inverse_transform(std_ref.cluster_centers_)
    order = np.argsort(-centers[:, 1])
    groups = []
    for label in order:
        groups.append(
            {
                "n": int(np.sum(std_ref.labels_ == label)),
                "raw": centers[label],
                "std": std_ref.cluster_centers_[label],
            }
        )

    pca = PCA(n_components=2, random_state=42).fit(X_std)
    xy = pca.transform(X_std)
    label_of_row = np.empty(len(X), dtype=int)
    for new_label, old_label in enumerate(order):
        label_of_row[std_ref.labels_ == old_label] = new_label

    iter_rows = []
    for max_iter in ITER_GRID:
        record = {"max_iter": max_iter}
        for key, base, reference in (
            ("raw", X, raw_ref.labels_),
            ("std", X_std, std_ref.labels_),
        ):
            agreements = []
            for seed in range(N_RANDOM_STARTS):
                labels = KMeans(
                    n_clusters=3,
                    max_iter=max_iter,
                    n_init=1,
                    init="random",
                    random_state=seed,
                ).fit_predict(base)
                agreements.append(adjusted_rand_score(reference, labels))
            agreements = np.asarray(agreements)
            record[f"ari_{key}"] = float(agreements.mean())
            record[f"exact_{key}"] = float(np.mean(agreements > 0.99))
        iter_rows.append(record)

    converged = {}
    for key, base in (("raw", X), ("std", X_std)):
        model = KMeans(
            n_clusters=3, n_init=10, max_iter=300, random_state=42
        ).fit(base)
        converged[key] = int(model.n_iter_)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    xs = [row["max_iter"] for row in iter_rows]
    pos = np.arange(len(xs))
    axes[0].plot(pos, [row["ari_raw"] for row in iter_rows], "o-", label="без стандартизации")
    axes[0].plot(pos, [row["ari_std"] for row in iter_rows], "s-", label="со стандартизацией")
    axes[0].set_xticks(pos)
    axes[0].set_xticklabels(xs)
    axes[0].set_xlabel("max_iter")
    axes[0].set_ylabel("Средний ARI с эталонным разбиением")
    axes[0].set_ylim(0.5, 1.02)
    axes[0].grid(True, alpha=0.4)
    axes[0].legend()
    axes[1].plot(pos, [100 * row["exact_raw"] for row in iter_rows], "o-", label="без стандартизации")
    axes[1].plot(pos, [100 * row["exact_std"] for row in iter_rows], "s-", label="со стандартизацией")
    axes[1].set_xticks(pos)
    axes[1].set_xticklabels(xs)
    axes[1].set_xlabel("max_iter")
    axes[1].set_ylabel("Доля стартов, совпавших с эталоном, %")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.4)
    axes[1].legend()
    fig.tight_layout()
    path_iter = os.path.join(FIG, "task1_iters.png")
    fig.savefig(path_iter, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for cluster_id, name in enumerate(("Кластер 1", "Кластер 2", "Кластер 3")):
        mask = label_of_row == cluster_id
        ax.scatter(xy[mask, 0], xy[mask, 1], s=36, label=f"{name} (n={mask.sum()})")
    ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path_pca = os.path.join(FIG, "task1_pca.png")
    fig.savefig(path_pca, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    positions = np.arange(4)
    width = 0.24
    isotopes = list(frame.columns)
    for index, group in enumerate(groups):
        ax.bar(positions + (index - 1) * width, group["std"], width=width, label=f"Кластер {index + 1}")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels(isotopes)
    ax.set_ylabel("Среднее после стандартизации")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path_centers = os.path.join(FIG, "task1_centers.png")
    fig.savefig(path_centers, dpi=150)
    plt.close(fig)

    return {
        "n": len(X),
        "columns": isotopes,
        "variance_share": variance_share,
        "same_partition": same_partition,
        "groups": groups,
        "iter_rows": iter_rows,
        "converged": converged,
        "pca_ratio": pca.explained_variance_ratio_,
        "path_iter": path_iter,
        "path_pca": path_pca,
        "path_centers": path_centers,
        "silhouette_std": float(silhouette_score(X_std, std_ref.labels_)),
        "silhouette_raw": float(silhouette_score(X, raw_ref.labels_)),
    }


def task2():
    datasets = {}
    sil_fig, sil_axes = plt.subplots(1, 3, figsize=(11.2, 3.6), sharey=True)
    part_fig, part_axes = plt.subplots(3, 3, figsize=(11.2, 10.2))
    dist_fig, dist_axes = plt.subplots(1, 3, figsize=(11.2, 3.5))

    for index, name in enumerate(("clustering_1.csv", "clustering_2.csv", "clustering_3.csv")):
        X = load_points(name)
        kmeans_rows = scan_k(X, "kmeans")
        ward_rows = scan_k(X, "ward")
        chosen_kmeans = select_k(kmeans_rows)
        chosen_ward = select_k(ward_rows)

        min_samples = 10
        eps, kd = k_distance_knee(X, min_samples)
        db_labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        db_metrics = internal_metrics(X, db_labels)
        db_metrics.update({"eps": eps, "min_samples": min_samples, "labels": db_labels})

        sil_axes[index].plot(
            [row["k"] for row in kmeans_rows],
            [row["silhouette"] for row in kmeans_rows],
            "o-",
            label="k-means",
        )
        sil_axes[index].plot(
            [row["k"] for row in ward_rows],
            [row["silhouette"] for row in ward_rows],
            "s-",
            label="Ward",
        )
        sil_axes[index].axvline(chosen_kmeans["k"], color="C0", linestyle=":", alpha=0.8)
        sil_axes[index].set_title(name.replace(".csv", ""))
        sil_axes[index].set_xlabel("k")
        sil_axes[index].set_xticks(list(K_RANGE))
        sil_axes[index].grid(True, alpha=0.35)
        if index == 0:
            sil_axes[index].set_ylabel("Silhouette")
            sil_axes[index].legend()

        panels = [
            (chosen_kmeans["labels"], f"k-means, k={chosen_kmeans['k']}"),
            (db_labels, f"DBSCAN, кластеров={db_metrics['n_clusters']}"),
            (chosen_ward["labels"], f"Ward, k={chosen_ward['k']}"),
        ]
        for column, (labels, title) in enumerate(panels):
            ax = part_axes[index, column]
            noise = labels == -1
            for cluster_id in sorted(set(labels) - {-1}):
                mask = labels == cluster_id
                ax.scatter(
                    X[mask, 0],
                    X[mask, 1],
                    s=7,
                    color=plt.cm.tab10(cluster_id % 10),
                    linewidths=0,
                )
            if noise.any():
                ax.scatter(
                    X[noise, 0],
                    X[noise, 1],
                    s=12,
                    c="0.35",
                    marker="x",
                    linewidths=0.7,
                )
            ax.set_title(f"{name.replace('.csv', '')}: {title}", fontsize=9)
            ax.set_aspect("equal", adjustable="datalim")
            ax.tick_params(labelsize=8)

        dist_axes[index].plot(kd, color="C0")
        dist_axes[index].axhline(eps, color="C3", linestyle="--", label=f"eps = {eps:.3f}")
        dist_axes[index].set_title(name.replace(".csv", ""))
        dist_axes[index].set_xlabel("Объекты по возрастанию расстояния")
        dist_axes[index].grid(True, alpha=0.35)
        dist_axes[index].legend(fontsize=8)
        if index == 0:
            dist_axes[index].set_ylabel("Расстояние до 10-го соседа")

        datasets[name] = {
            "n": len(X),
            "kmeans_rows": [{k: v for k, v in row.items() if k != "labels"} for row in kmeans_rows],
            "ward_rows": [{k: v for k, v in row.items() if k != "labels"} for row in ward_rows],
            "kmeans": {k: v for k, v in chosen_kmeans.items() if k != "labels"},
            "ward": {k: v for k, v in chosen_ward.items() if k != "labels"},
            "dbscan": {k: v for k, v in db_metrics.items() if k != "labels"},
        }

    sil_fig.tight_layout()
    part_fig.tight_layout()
    dist_fig.tight_layout()
    path_sil = os.path.join(FIG, "task2_silhouette.png")
    path_part = os.path.join(FIG, "task2_partitions.png")
    path_dist = os.path.join(FIG, "task2_kdistance.png")
    sil_fig.savefig(path_sil, dpi=150)
    part_fig.savefig(path_part, dpi=140)
    dist_fig.savefig(path_dist, dpi=150)
    plt.close(sil_fig)
    plt.close(part_fig)
    plt.close(dist_fig)
    return {
        "datasets": datasets,
        "path_sil": path_sil,
        "path_part": path_part,
        "path_dist": path_dist,
    }


def task3():
    image = load_sample_image("flower.jpg")
    height, width, _ = image.shape
    pixels = image.reshape(-1, 3).astype(float)
    original_colors = int(np.unique(pixels.astype(np.uint8), axis=0).shape[0])
    rng = np.random.RandomState(42)
    sample = pixels[rng.choice(len(pixels), size=25000, replace=False)]

    compressed = {}
    palette_sizes = [8, 16, 32, 64]
    for n_colors in palette_sizes:
        model = KMeans(n_clusters=n_colors, n_init=5, random_state=42)
        model.fit(sample)
        labels = model.predict(pixels)
        rebuilt = np.clip(model.cluster_centers_[labels], 0, 255).astype(np.uint8)
        compressed[n_colors] = rebuilt.reshape(height, width, 3)

    fig, axes = plt.subplots(1, 5, figsize=(12.4, 3.3))
    axes[0].imshow(image)
    axes[0].set_title("Исходное")
    for ax, n_colors in zip(axes[1:], palette_sizes):
        ax.imshow(compressed[n_colors])
        ax.set_title(f"n = {n_colors}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    path = os.path.join(FIG, "task3_palette.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return {
        "shape": (height, width),
        "original_colors": original_colors,
        "palette_sizes": palette_sizes,
        "path": path,
    }


def task4():
    votes = pd.read_csv(os.path.join(BASE, "votes.csv"))
    years = [int(column[1:]) for column in votes.columns]
    raw = votes.values.astype(float)
    imputed = votes.copy()
    for column in imputed.columns:
        imputed[column] = imputed[column].fillna(imputed[column].median())
    X = StandardScaler().fit_transform(imputed.values)
    linked = linkage(X, method="ward")
    # Порог окраски: четыре ветви. Z[-3, 2] — высота слияния 4 кластеров в 3.
    color_threshold = float(linked[-3, 2])
    labels = fcluster(linked, t=4, criterion="maxclust")

    groups = []
    for cluster_id in sorted(set(labels)):
        mask = labels == cluster_id
        members = [STATES[i] for i in np.where(mask)[0]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            profile = np.nanmean(raw[mask], axis=0)
            mean = float(np.nanmean(raw[mask]))
            early = float(np.nanmean(raw[mask][:, :10]))
            late = float(np.nanmean(raw[mask][:, -8:]))
        groups.append(
            {
                "members": members,
                "n": int(mask.sum()),
                "mean": mean,
                "early": early,
                "late": late,
                "profile": profile,
            }
        )
    groups.sort(key=lambda group: group["mean"])
    names = []
    for group in groups:
        member_set = set(group["members"])
        if {"Alabama", "Mississippi", "Louisiana"} <= member_set:
            names.append("Глубокий Юг")
        elif {"Vermont", "Kansas", "Nebraska"} <= member_set:
            names.append("Исторически республиканские")
        elif "Arkansas" in member_set and "Alabama" not in member_set:
            names.append("Пограничный Юг")
        else:
            names.append("Остальные штаты")
    for group, name in zip(groups, names):
        group["name"] = name

    sil_by_k = {}
    for k in range(2, 7):
        cut = fcluster(linked, t=k, criterion="maxclust")
        sil_by_k[k] = float(silhouette_score(X, cut))

    fig, ax = plt.subplots(figsize=(8.4, 11.2))
    dendrogram(
        linked,
        labels=STATES,
        orientation="right",
        leaf_font_size=8,
        color_threshold=color_threshold,
        ax=ax,
    )
    ax.set_xlabel("Расстояние Уорда")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    path_tree = os.path.join(FIG, "task4_dendrogram.png")
    fig.savefig(path_tree, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for group in groups:
        ax.plot(years, group["profile"], marker="o", markersize=3, label=group["name"])
    ax.set_xlabel("Год выборов")
    ax.set_ylabel("Доля голосов за республиканцев, %")
    ax.set_ylim(0, 85)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    path_profile = os.path.join(FIG, "task4_profiles.png")
    fig.savefig(path_profile, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_missing": int(votes.isna().sum().sum()),
        "groups": groups,
        "sil_by_k": sil_by_k,
        "path_tree": path_tree,
        "path_profile": path_profile,
    }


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
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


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
                        "ЛАБОРАТОРНАЯ РАБОТА №1", "ЛАБОРАТОРНАЯ РАБОТА №3"
                    )
                    node.text = node.text.replace("«Классификация»", "«Кластеризация»")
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

    t1 = result["task1"]
    add_heading_text(
        doc,
        "Задание 1. Кластеризация изотопного состава плутония методом k-means",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "Разбить 45 образцов из файла pluton.csv на 3 кластера методом k-means "
        "и сравнить качество разбиения при разном максимальном числе итераций "
        "и при наличии либо отсутствии стандартизации признаков.",
    )
    add_heading_text(doc, "Описание данных", 2)
    shares = ", ".join(
        f"{name} — {100 * share:.1f}%"
        for name, share in zip(t1["columns"], t1["variance_share"])
    )
    add_body(
        doc,
        "Набор содержит 45 наблюдений и 4 признака: массовые доли изотопов "
        "Pu238, Pu239, Pu240 и Pu241. Масштабы признаков различаются. "
        f"Pu239 меняется примерно от 59 до 80, Pu238 — от 0.10 до 1.64. "
        f"Доли дисперсии: {shares}. Без приведения к одному масштабу "
        "алгоритм почти не учитывает Pu238.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "Использованы Python и библиотека scikit-learn. Число кластеров "
        "фиксировано: k = 3. Стандартизация — StandardScaler (вычитание "
        "среднего и деление на стандартное отклонение). Эталонное разбиение "
        "для каждого варианта признаков получено алгоритмом k-means++ при "
        "n_init = 20 и max_iter = 300.",
    )
    add_body(
        doc,
        "Зависимость от числа итераций оценивалась отдельно от удачного "
        "стартового приближения. Для каждого max_iter из набора "
        f"{', '.join(str(v) for v in ITER_GRID)} выполнено {N_RANDOM_STARTS} "
        "запусков со случайными начальными центрами и n_init = 1. Совпадение "
        "с эталоном измерялось индексом Adjusted Rand (ARI). Дополнительно "
        "считалась доля запусков с ARI > 0.99. Сравнивать инерцию и silhouette "
        "между исходными и стандартизованными признаками напрямую нельзя: "
        "после масштабирования меняются расстояния. ARI сравнивает только метки "
        "и поэтому пригоден для обоих вариантов.",
    )
    add_heading_text(doc, "Результаты", 2)
    add_body(
        doc,
        f"Эталонные разбиения с масштабированием и без него совпали: "
        f"ARI = {t1['same_partition']:.3f}. При инициализации k-means++ "
        f"и n_init = 10 алгоритм останавливается за {t1['converged']['raw']} "
        f"итерации без стандартизации и за {t1['converged']['std']} итераций "
        "после неё. Дальнейшее увеличение max_iter это разбиение не меняет. "
        "Случайный старт ведёт себя иначе: качество растёт примерно до "
        "10 итераций и затем выходит на полку. Стандартизация заметно повышает "
        "долю удачных стартов.",
    )

    iter_table = []
    for row in t1["iter_rows"]:
        iter_table.append(
            [
                str(row["max_iter"]),
                fmt(row["ari_raw"]),
                f"{100 * row['exact_raw']:.0f}%",
                fmt(row["ari_std"]),
                f"{100 * row['exact_std']:.0f}%",
            ]
        )
    add_table(
        doc,
        [
            "max_iter",
            "ARI без стандартизации",
            "Точное совпадение",
            "ARI со стандартизацией",
            "Точное совпадение",
        ],
        iter_table,
        font_size=10,
    )
    add_caption(
        doc,
        "Табл. 1. Средний ARI и доля стартов, совпавших с эталоном, "
        "при случайной инициализации (40 запусков)",
    )
    add_picture(doc, t1["path_iter"], 16.0)
    add_caption(
        doc,
        "Рис. 1. Зависимость согласия с эталонным разбиением от max_iter",
    )
    last = t1["iter_rows"][-1]
    add_body(
        doc,
        f"При max_iter = 300 средний ARI равен {last['ari_raw']:.3f} без "
        f"стандартизации и {last['ari_std']:.3f} со стандартизацией. "
        f"Эталон достигается в {100 * last['exact_raw']:.0f}% случайных "
        f"стартов без масштаба и в {100 * last['exact_std']:.0f}% стартов "
        "после масштаба. При max_iter = 1 эти доли составляют "
        f"{100 * t1['iter_rows'][0]['exact_raw']:.0f}% и "
        f"{100 * t1['iter_rows'][0]['exact_std']:.0f}%. Таким образом, "
        "и число итераций, и стандартизация влияют на то, насколько часто "
        "алгоритм находит одно и то же устойчивое разбиение. Состав этого "
        "разбиения от масштаба не зависит.",
    )

    center_rows = []
    for index, group in enumerate(t1["groups"], start=1):
        center_rows.append(
            [
                str(index),
                str(group["n"]),
                *[f"{value:.2f}" for value in group["raw"]],
            ]
        )
    add_table(
        doc,
        ["Кластер", "n", "Pu238", "Pu239", "Pu240", "Pu241"],
        center_rows,
    )
    add_caption(doc, "Табл. 2. Средний изотопный состав кластеров, %")
    add_picture(doc, t1["path_centers"], 14.5)
    add_caption(
        doc,
        "Рис. 2. Центры кластеров в стандартизованных координатах",
    )
    add_picture(doc, t1["path_pca"], 12.5)
    add_caption(
        doc,
        "Рис. 3. Образцы в координатах первых двух главных компонент "
        f"(вместе {100 * t1['pca_ratio'].sum():.1f}% дисперсии стандартизованных данных)",
    )
    g1, g2, g3 = t1["groups"]
    add_body(
        doc,
        f"Кластер 1 ({g1['n']} образцов) содержит много Pu239 "
        f"({g1['raw'][1]:.1f}%) и мало Pu238 и Pu241. Это состав с низкой "
        f"глубиной выгорания. Кластер 3 ({g3['n']} образцов) противоположен: "
        f"Pu239 снижен до {g3['raw'][1]:.1f}%, а Pu240, Pu241 и Pu238 повышены. "
        f"Кластер 2 ({g2['n']} образцов) занимает промежуточное положение по "
        f"Pu239 ({g2['raw'][1]:.1f}%), но выделяется низкой долей Pu240 "
        f"({g2['raw'][2]:.1f}%) при уже высоком Pu241. "
        f"Silhouette этого разбиения равен {t1['silhouette_raw']:.3f} "
        f"в исходном пространстве и {t1['silhouette_std']:.3f} после стандартизации.",
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        "Три группы изотопного состава устойчивы: при достаточном числе "
        "случайных стартов k-means находит одно и то же разбиение и с "
        "масштабированием, и без него. Ограничение max_iter существенно, "
        "пока оно меньше числа итераций до сходимости. На этих данных рост "
        "качества прекращается к 10 итерациям. Стандартизация не меняет "
        "найденные группы, но сильно повышает вероятность попасть в них "
        "из случайного начального приближения, потому что Pu239 перестаёт "
        "подавлять остальные изотопы за счёт своей дисперсии.",
    )

    t2 = result["task2"]
    add_heading_text(
        doc,
        "Задание 2. Сравнение k-means, DBSCAN и иерархической кластеризации",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "Разбить объекты из clustering_1.csv, clustering_2.csv и clustering_3.csv "
        "методами k-means, DBSCAN и иерархической кластеризации, выбрать число "
        "кластеров там, где оно является параметром, оценить разбиения метриками "
        "и визуально и сопоставить эти две оценки.",
    )
    add_heading_text(doc, "Описание данных", 2)
    sizes = ", ".join(
        f"{name.replace('.csv', '')} — {info['n']}"
        for name, info in t2["datasets"].items()
    )
    add_body(
        doc,
        "Каждый файл содержит двумерные точки без заголовка, столбцы разделены "
        f"табуляцией. Объёмы выборок: {sizes}. Обе координаты имеют один "
        "геометрический смысл и сопоставимый диапазон, поэтому кластеризация "
        "выполнялась в исходных координатах. Стандартизация здесь растянула бы "
        "фигуры и исказила расстояния, по которым устроены эти наборы.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "Для k-means (k-means++, n_init = 10) и иерархического метода Уорда "
        "число кластеров перебиралось от 2 до 8. Основной критерий — максимум "
        "silhouette. Если другое k уступало лучшему не больше чем на 0.05 и "
        "одновременно было лучше по индексу Калински–Харабаша (чем больше, тем "
        "лучше) и по индексу Дэвиса–Болдина (чем меньше, тем лучше), выбиралось "
        "оно. Так снимается ситуация, когда silhouette почти одинаков у грубого "
        "и у более дробного разбиения.",
    )
    add_body(
        doc,
        "Для DBSCAN число кластеров не задаётся. Принят min_samples = 10 "
        "(несколько раз больше размерности, чтобы пара близких точек не "
        "становилась кластером). Параметр eps взят в точке наибольшего "
        "отклонения графика расстояний до 10-го соседа от прямой, соединяющей "
        "его концы. Это автоматический аналог выбора «локтя» на k-distance plot. "
        "Silhouette, Калински–Харабаш и Дэвис–Болдин для DBSCAN считались только "
        "по точкам, не помеченным как шум.",
    )
    add_heading_text(doc, "Результаты", 2)
    add_picture(doc, t2["path_sil"], 16.0)
    add_caption(
        doc,
        "Рис. 4. Silhouette в зависимости от числа кластеров. Пунктир — выбранное k",
    )
    add_picture(doc, t2["path_dist"], 16.0)
    add_caption(
        doc,
        "Рис. 5. Расстояние до 10-го ближайшего соседа и выбранное значение eps",
    )

    summary = []
    for name, info in t2["datasets"].items():
        short = name.replace(".csv", "").replace("clustering_", "")
        for method, block in (
            ("k-means", info["kmeans"]),
            ("DBSCAN", info["dbscan"]),
            ("Ward", info["ward"]),
        ):
            if method == "DBSCAN":
                clusters = str(block["n_clusters"])
                noise = f"{100 * block['noise']:.1f}%"
            else:
                clusters = str(block["k"])
                noise = "0%"
            summary.append(
                [
                    short,
                    method,
                    clusters,
                    noise,
                    fmt(block["silhouette"]),
                    fmt(block["calinski"], 0),
                    fmt(block["davies"]),
                ]
            )
    add_table(
        doc,
        ["Набор", "Метод", "Кластеры", "Шум", "Silhouette", "CH", "DB"],
        summary,
        font_size=10,
    )
    add_caption(
        doc,
        "Табл. 3. Метрики выбранных разбиений. CH — индекс Калински–Харабаша, "
        "DB — индекс Дэвиса–Болдина",
    )
    add_picture(doc, t2["path_part"], 16.0)
    add_caption(
        doc,
        "Рис. 6. Разбиения трёх наборов. Серые крестики на панели DBSCAN — точки шума",
    )

    d1 = t2["datasets"]["clustering_1.csv"]
    d2 = t2["datasets"]["clustering_2.csv"]
    d3 = t2["datasets"]["clustering_3.csv"]
    add_body(
        doc,
        f"Набор clustering_1 — два перекрывающихся облака без пустого зазора. "
        f"И k-means, и Уорд выбирают k = {d1['kmeans']['k']}: silhouette "
        f"{d1['kmeans']['silhouette']:.3f} и {d1['ward']['silhouette']:.3f}. "
        f"DBSCAN при eps = {d1['dbscan']['eps']:.3f} получает "
        f"{d1['dbscan']['n_clusters']} кластер и "
        f"{100 * d1['dbscan']['noise']:.1f}% шума: плотность меняется плавно, "
        "и порог связности объединяет почти все точки. Визуально грубое деление "
        "на нижнее левое и верхнее правое облака совпадает с k = 2. Более "
        "дробные разрезы проходят по непрерывной массе точек и метриками не "
        "поддерживаются.",
    )
    add_body(
        doc,
        f"Набор clustering_2 состоит из трёх отделённых прямоугольных сгустков. "
        f"k-means и Уорд дают максимум silhouette при k = {d2['kmeans']['k']} "
        f"({d2['kmeans']['silhouette']:.3f} и {d2['ward']['silhouette']:.3f}). "
        f"DBSCAN при eps = {d2['dbscan']['eps']:.3f} находит те же "
        f"{d2['dbscan']['n_clusters']} области, шум "
        f"{100 * d2['dbscan']['noise']:.1f}%. Silhouette DBSCAN равен "
        f"{d2['dbscan']['silhouette']:.3f}. Метрики и рисунок здесь согласованы, "
        "разница между методами практически отсутствует.",
    )
    add_body(
        doc,
        f"Набор clustering_3 устроен иначе: есть вытянутые плотные полосы и "
        f"отдельные компактные сгустки, между которыми есть зазоры. По правилу "
        f"выбора k для k-means принято k = {d3['kmeans']['k']} "
        f"(silhouette {d3['kmeans']['silhouette']:.3f}), для Уорда — "
        f"k = {d3['ward']['k']} (silhouette {d3['ward']['silhouette']:.3f}). "
        f"Формальный максимум silhouette у обоих методов приходится на k = 2 "
        f"({d3['kmeans_rows'][0]['silhouette']:.3f} у k-means), но k = 2 лишь "
        "рассекает облако пополам, а индексы CH и DB лучше у более дробного "
        "разбиения. На рисунке k-means и Уорд всё равно режут вытянутые полосы "
        "на округлые куски: оба метода уменьшают внутрикластерный разброс и "
        "предпочитают компактные области.",
    )
    add_body(
        doc,
        f"DBSCAN на clustering_3 при eps = {d3['dbscan']['eps']:.3f} выделяет "
        f"{d3['dbscan']['n_clusters']} областей при доле шума "
        f"{100 * d3['dbscan']['noise']:.1f}%. Границы проходят по пустым "
        "промежуткам: отдельно читаются левая вертикальная полоса, куски "
        "верхней полосы там, где в ней есть разрыв, нижний центральный сгусток "
        "и правая группа. k-means и Уорд в тех же местах проводят границу сквозь "
        "плотную полосу и делят её на округлые части. Silhouette у DBSCAN при "
        f"этом низкий — {fmt(d3['dbscan']['silhouette'])}, индекс CH тоже "
        f"ниже, чем у k-means ({fmt(d3['dbscan']['calinski'], 0)} против "
        f"{fmt(d3['kmeans']['calinski'], 0)}). Причина в самих метриках: они "
        "поощряют компактные, примерно выпуклые кластеры и штрафуют вытянутую "
        "форму, даже если разрез совпадает с разрывом плотности.",
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        "На первом и втором наборах визуальная оценка совпадает с метриками. "
        "Лучший результат на перекрывающихся облаках дают k-means и метод Уорда "
        "при k = 2; DBSCAN не находит зазора, которого нет. На втором наборе "
        "все три метода восстанавливают одни и те же три кластера. На третьем "
        "наборе оценки расходятся: по silhouette и CH лучше k-means, а по "
        "рисунку лучше DBSCAN, потому что он не разрезает плотные вытянутые "
        "области. Единого победителя нет. k-means и Уорд уместны для компактных "
        "отделённых групп, DBSCAN — когда группы невыпуклые и число кластеров "
        "заранее неизвестно. Внутренние метрики на невыпуклых кластерах нужно "
        "проверять рисунком.",
    )

    t3 = result["task3"]
    add_heading_text(doc, "Задание 3. Сжатие цветовой палитры изображения", 1)
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "Сократить палитру цветного изображения: выделить n кластеров в "
        "пространстве цветов пикселей и заменить цвет каждого пикселя центром "
        "его кластера. Сравнить исходное изображение и изображения с палитрой "
        "из 8, 16, 32 и 64 цветов.",
    )
    add_heading_text(doc, "Описание данных", 2)
    h, w = t3["shape"]
    add_body(
        doc,
        f"Взято изображение flower.jpg из примеров scikit-learn: цветок, "
        f"{h}×{w} пикселей, три канала RGB. Каждый пиксель — точка в "
        f"трёхмерном пространстве цветов. В исходном изображении "
        f"{t3['original_colors']} различных цветов.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "Значения каналов оставлены в диапазоне 0…255. Обучать k-means на всех "
        f"{h * w} пикселях при нескольких n избыточно для оценки центров, "
        "поэтому модель (k-means++, n_init = 5, random_state = 42) обучалась "
        "на случайной подвыборке 25 000 пикселей. Затем каждый пиксель исходного "
        "изображения отнесён к ближайшему центру, и его цвет заменён этим центром. "
        "Число цветов в результате равно числу найденных кластеров.",
    )
    add_heading_text(doc, "Результаты", 2)
    add_picture(doc, t3["path"], 16.0)
    add_caption(
        doc,
        "Рис. 7. Исходное изображение и результат квантования палитры "
        "при n = 8, 16, 32 и 64",
    )
    add_body(
        doc,
        f"При n = 8 палитра сжимается с {t3['original_colors']} цветов до 8. "
        "Крупные области — лепестки, фон, листья — сохраняются, но появляются "
        "полосы постеризации и пропадают мелкие оттенки. При n = 16 изображение "
        "уже узнаваемо в деталях. При n = 32 и особенно при n = 64 отличие от "
        "оригинала на этом масштабе почти незаметно: соседние оттенки, которые "
        "глаз не разделяет, собраны в один центр. Сжатие именно в этом и состоит. "
        "Хранится не произвольный цвет пикселя, а номер одного из n центров.",
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        "k-means в пространстве RGB даёт управляемое сокращение палитры. "
        "Для этого изображения разумный компромисс между объёмом палитры и "
        "сохранением вида — 16–32 цвета. Восемь цветов уже дают заметные "
        "контуры постеризации, 64 цвета визуально близки к исходнику.",
    )

    t4 = result["task4"]
    add_heading_text(
        doc,
        "Задание 4. Дендрограмма голосования за республиканцев по штатам США",
        1,
    )
    add_heading_text(doc, "Цель работы", 2)
    add_body(
        doc,
        "Построить дендрограмму штатов по доле голосов, поданных за "
        "республиканцев на президентских выборах 1856–1976 годов, и "
        "проинтерпретировать полученные ветви.",
    )
    add_heading_text(doc, "Описание данных", 2)
    add_body(
        doc,
        "Файл votes.csv содержит 50 строк (штаты в алфавитном порядке, от "
        "Alabama до Wyoming) и 31 столбец — выборы с шагом 4 года, с X1856 "
        f"по X1976. Пропусков {t4['n_missing']}: их больше в ранних столбцах, "
        "потому что часть территорий ещё не была штатами. У Alaska и Hawaii "
        "наблюдения начинаются только с 1960 года.",
    )
    add_heading_text(doc, "Методика эксперимента", 2)
    add_body(
        doc,
        "Пропуски в каждом столбце заменены медианой этого года, чтобы "
        "отсутствие выборов не выглядело как экстремальная доля голосов. "
        "Затем столбцы стандартизованы: иначе выборы с большим разбросом "
        "между штатами получили бы больший вес. Иерархическая кластеризация "
        "выполнена методом Уорда, расстояние — евклидово. Дендрограмма "
        "окрашена так, чтобы были видны четыре верхние ветви. Средние профили "
        "по годам посчитаны по исходным данным, без подставленных медиан, "
        "чтобы импутация не сглаживала кривые.",
    )
    add_heading_text(doc, "Результаты", 2)
    sil_text = ", ".join(
        f"k = {k}: {value:.3f}" for k, value in t4["sil_by_k"].items()
    )
    add_body(
        doc,
        f"Silhouette по стандартизованным рядам: {sil_text}. Самое отчётливое "
        "деление — на две части. Ветви внутри крупной группы слабее, их стоит "
        "читать как оттенки одного профиля, а не как равноправные типы.",
    )
    add_picture(doc, t4["path_tree"], 15.2)
    add_caption(
        doc,
        "Рис. 8. Дендрограмма штатов (метод Уорда). Цветом выделены четыре ветви",
    )

    table_rows = []
    for group in t4["groups"]:
        table_rows.append(
            [
                group["name"],
                str(group["n"]),
                f"{group['mean']:.1f}",
                f"{group['early']:.1f}",
                f"{group['late']:.1f}",
                ", ".join(group["members"]),
            ]
        )
    add_table(
        doc,
        ["Ветвь", "n", "Среднее", "1856–1892", "1948–1976", "Штаты"],
        table_rows,
        alignments=["left", "center", "center", "center", "center", "left"],
        font_size=9,
        widths=[3.3, 1.1, 1.6, 2.0, 2.0, 6.5],
    )
    add_caption(
        doc,
        "Табл. 4. Четыре ветви дендрограммы. Средние — доля голосов за "
        "республиканцев, %, по исходным наблюдениям",
    )
    add_picture(doc, t4["path_profile"], 16.0)
    add_caption(
        doc,
        "Рис. 9. Средняя доля голосов за республиканцев по годам для четырёх ветвей",
    )

    by_name = {group["name"]: group for group in t4["groups"]}
    deep = by_name["Глубокий Юг"]
    border = by_name["Пограничный Юг"]
    rep = by_name["Исторически республиканские"]
    rest = by_name["Остальные штаты"]
    add_body(
        doc,
        f"Первой от остального дерева отделяется группа «{deep['name']}» "
        f"({deep['n']} штатов: {', '.join(deep['members'])}). Средняя доля "
        f"голосов за республиканцев здесь {deep['mean']:.1f}% против "
        f"{rest['mean']:.1f}% у основной массы штатов. Это бывший «твёрдый Юг»: "
        "на протяжении большей части рассматриваемого периода он голосовал "
        "за демократов. На кривой видны провалы около 1912 и 1932–1936 годов "
        "и резкие пики 1964 и 1972 годов: в эти выборы Юг уже массово голосовал "
        f"за республиканцев. К 1948–1976 году среднее поднимается до "
        f"{deep['late']:.1f}%, но группа в целом остаётся ниже остальных. "
        "За 1856–1864 годы наблюдений по этой ветви нет, поэтому линия "
        "начинается с 1868 года.",
    )
    add_body(
        doc,
        f"Рядом расположена ветвь «{border['name']}» ({border['n']} штатов, "
        f"среднее {border['mean']:.1f}%). В неё входят {', '.join(border['members'])}. "
        f"В 1856–1892 годах среднее равно {border['early']:.1f}%, в 1948–1976 — "
        f"{border['late']:.1f}%. В 1856 году по тем штатам этой ветви, где "
        "голосование уже есть, доля республиканцев близка к нулю: партия только "
        "появилась и на Юге почти не получила голосов. Дальше это переходная "
        "зона между глубоким Югом и остальной страной. Разрыв с общенациональной "
        "кривой меньше, чем у первой группы.",
    )
    add_body(
        doc,
        f"Небольшая ветвь «{rep['name']}» ({', '.join(rep['members'])}) имеет "
        f"самое высокое среднее — {rep['mean']:.1f}%, причём в ранний период "
        f"оно достигает {rep['early']:.1f}% и к 1948–1976 снижается до "
        f"{rep['late']:.1f}%. Vermont, Kansas и Nebraska долго были опорой "
        "республиканской партии; Massachusetts и Rhode Island в эти десятилетия "
        "тоже чаще голосовали за республиканцев, чем страна в среднем. "
        f"Остальные {rest['n']} штатов образуют широкую ветвь со средним "
        f"около {rest['mean']:.1f}% и без столь же длинной собственной истории "
        "на дендрограмме. Alaska и Hawaii попали в эту ветвь при большом числе "
        "восстановленных ранних значений, поэтому их положение менее надёжно, "
        "чем у штатов с полным рядом.",
    )
    add_heading_text(doc, "Выводы", 2)
    add_body(
        doc,
        "Дендрограмма в первую очередь отделяет Юг, где доля голосов за "
        "республиканцев долго была низкой. Внутри остальной страны выделяются "
        "пограничные южные штаты с промежуточным профилем и небольшая группа "
        "штатов с исторически высоким республиканским голосованием. К последним "
        "десятилетиям ряда кривые сближаются: региональный разрыв середины "
        "XIX — начала XX века сильнее, чем разрыв 1950–1970-х годов. Деление "
        "на четыре ветви наглядно, но по silhouette надёжно поддержано главным "
        "образом деление «глубокий Юг — все остальные».",
    )

    add_heading_text(doc, "Приложение", 1)
    source = doc.add_paragraph()
    source.paragraph_format.first_line_indent = Cm(1.25)
    source.paragraph_format.space_before = Pt(12)
    source.paragraph_format.space_after = Pt(12)
    run = source.add_run("Исходный код решения всех заданий:")
    set_run_font(run, 14)

    link = doc.add_paragraph()
    link.paragraph_format.first_line_indent = Cm(1.25)
    link.paragraph_format.space_before = Pt(12)
    link.paragraph_format.space_after = Pt(12)
    break_run = link.add_run()
    set_run_font(break_run, 14)
    break_run.add_break()
    add_hyperlink(link, "https://github.com/vnvid-imnida/AI-Systems-Lab-Works")

    trailing = doc.add_paragraph()
    trailing.paragraph_format.first_line_indent = Cm(1.25)
    trailing.paragraph_format.space_before = Pt(12)
    trailing.paragraph_format.space_after = Pt(12)
    out = os.path.join(BASE, "lab3_SafinaDA.docx")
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
    print("Отчёт...")
    path = build_report(
        {
            "task1": task1_result,
            "task2": task2_result,
            "task3": task3_result,
            "task4": task4_result,
        }
    )
    print(path)


if __name__ == "__main__":
    main()
