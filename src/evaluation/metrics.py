"""Métriques d'évaluation pour l'analyse de sentiment."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, matthews_corrcoef
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def compute_metrics(y_true, y_pred, labels=None):
    """Calcule accuracy, F1, precision, recall, matrice de confusion."""
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    # métriques globales  - on calcule tout d'un coup c'est plus simple
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    precision_macro = precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # métriques par classe
    f1_per_class = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    precision_per_class = precision_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)

    per_class = {}
    for i, label in enumerate(labels):
        per_class[label] = {
            "precision": round(precision_per_class[i], 4),
            "recall": round(recall_per_class[i], 4),
            "f1": round(f1_per_class[i], 4),
        }

    return {
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_macro, 4),
        "recall_macro": round(recall_macro, 4),
        "precision_macro": round(precision_macro, 4),
        "mcc": round(mcc, 4),
        "confusion_matrix": cm,
        "per_class": per_class,
        "labels": labels,
    }


def compute_bootstrap_ci(y_true, y_pred, n_iter=1000, confidence=0.95):
    """Intervalles de confiance bootstrap sur le F1 macro."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n = len(y_true)
    scores = []

    for _ in range(n_iter):
        idx = np.random.choice(n, size=n, replace=True)
        score = f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)
        scores.append(score)

    alpha = (1 - confidence) / 2
    lower = np.percentile(scores, alpha * 100)
    upper = np.percentile(scores, (1 - alpha) * 100)
    return round(lower, 4), round(upper, 4)


def mcnemar_test(y_true, y_pred_a, y_pred_b):
    """Test de McNemar  - est-ce que la différence entre 2 modèles est significative ?"""
    from scipy.stats import chi2

    correct_a = np.array(y_true) == np.array(y_pred_a)
    correct_b = np.array(y_true) == np.array(y_pred_b)

    # b : A correct, B incorrect
    # c : A incorrect, B correct
    b = np.sum(correct_a & ~correct_b)
    c = np.sum(~correct_a & correct_b)

    if b + c == 0:
        return 1.0  # pas de différence

    # correction de continuité
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - chi2.cdf(stat, df=1)
    return round(p_value, 4)


def compute_metrics_by_group(df, group_col="difficulty"):
    """Métriques par sous-groupe (easy/hard, par catégorie, etc.)."""
    results = {}
    groups = df[group_col].unique()

    for group in groups:
        if pd.isna(group) or group == "":
            continue
        subset = df[df[group_col] == group]
        if len(subset) < 2:
            continue

        metrics = compute_metrics(
            subset["label"].tolist(),
            subset["predicted"].tolist()
        )
        # on simplifie pour le résumé
        results[group] = {
            "n": len(subset),
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "recall_macro": metrics["recall_macro"],
            "precision_macro": metrics["precision_macro"],
        }

    return results


def plot_confusion_matrix(cm, labels, model_name, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Vrai label")
    ax.set_title(f"Matrice de confusion  - {model_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {save_path}")


def generate_metrics_summary(model_names, predictions_dir="data/processed",
                              output_dir="results"):
    """Génère le tableau récap et les plots pour tous les modèles."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "confusion_matrices"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)

    labels = ["positive", "negative", "neutral"]
    all_results = []

    for model in model_names:
        path = os.path.join(predictions_dir, f"predictions_{model}.csv")
        if not os.path.exists(path):
            print(f"SKIP {model} : fichier {path} introuvable")
            continue

        df = pd.read_csv(path)
        print(f"\n=== {model.upper()} ===")

        # métriques globales
        metrics = compute_metrics(df["label"].tolist(), df["predicted"].tolist(), labels)
        ci_low, ci_high = compute_bootstrap_ci(df["label"].tolist(), df["predicted"].tolist())

        print(f"  Accuracy : {metrics['accuracy']:.3f}")
        print(f"  F1 macro : {metrics['f1_macro']:.3f} [{ci_low:.3f}, {ci_high:.3f}]")
        print(f"  Recall macro : {metrics['recall_macro']:.3f}")
        print(f"  MCC : {metrics['mcc']:.3f}")

        # métriques par classe
        for cls, vals in metrics["per_class"].items():
            print(f"  {cls}: P={vals['precision']:.3f} R={vals['recall']:.3f} F1={vals['f1']:.3f}")

        # matrice de confusion
        cm_path = os.path.join(output_dir, "confusion_matrices", f"{model}_cm.png")
        plot_confusion_matrix(metrics["confusion_matrix"], labels, model, cm_path)

        # métriques par difficulté
        by_diff = compute_metrics_by_group(df, "difficulty")
        f1_easy = by_diff.get("easy", {}).get("f1_macro", None)
        f1_hard = by_diff.get("hard", {}).get("f1_macro", None)
        delta = round(f1_easy - f1_hard, 4) if f1_easy and f1_hard else None

        if f1_easy and f1_hard:
            print(f"  F1 easy: {f1_easy:.3f} | F1 hard: {f1_hard:.3f} | Delta: {delta:+.3f}")

        # métriques par catégorie
        df_hard = df[df["category"].fillna("") != ""]
        by_cat = compute_metrics_by_group(df_hard, "category") if len(df_hard) > 0 else {}

        # on stocke tout pour le CSV
        row = {
            "model": model,
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "f1_macro_ci_low": ci_low,
            "f1_macro_ci_high": ci_high,
            "recall_macro": metrics["recall_macro"],
            "precision_macro": metrics["precision_macro"],
            "mcc": metrics["mcc"],
            "f1_easy": f1_easy,
            "f1_hard": f1_hard,
            "delta_easy_hard": delta,
        }
        # F1 par classe
        for cls in labels:
            row[f"f1_{cls}"] = metrics["per_class"].get(cls, {}).get("f1", None)
        # F1 par catégorie
        for cat, cat_metrics in by_cat.items():
            row[f"f1_{cat}"] = cat_metrics["f1_macro"]

        all_results.append(row)

    # sauvegarde du tableau récap
    summary_df = pd.DataFrame(all_results)
    summary_path = os.path.join(output_dir, "metrics_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nTableau récap sauvegardé : {summary_path}")

    # --- Plots comparatifs ---
    _plot_model_comparison(summary_df, output_dir)
    _plot_accuracy_by_difficulty(summary_df, output_dir)
    _plot_f1_by_category(summary_df, output_dir)

    # test de McNemar entre chaque paire
    if len(model_names) >= 2:
        _run_mcnemar_tests(model_names, predictions_dir)

    return summary_df


def _plot_model_comparison(summary_df, output_dir):
    metrics_cols = ["accuracy", "f1_macro", "recall_macro"]
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(summary_df))
    width = 0.25

    for i, col in enumerate(metrics_cols):
        vals = summary_df[col].values
        bars = ax.bar(x + i * width, vals, width, label=col.replace("_", " ").title())
        # on affiche les valeurs sur les barres
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Modèle")
    ax.set_ylabel("Score")
    ax.set_title("Comparaison des modèles  - Métriques globales")
    ax.set_xticks(x + width)
    ax.set_xticklabels(summary_df["model"].values)
    ax.legend()
    ax.set_ylim(0, 1.15)
    plt.tight_layout()

    path = os.path.join(output_dir, "plots", "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")


def _plot_accuracy_by_difficulty(summary_df, output_dir):
    if "f1_easy" not in summary_df.columns:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(summary_df))
    width = 0.35

    ax.bar(x - width / 2, summary_df["f1_easy"], width, label="Easy", color="#4CAF50")
    ax.bar(x + width / 2, summary_df["f1_hard"], width, label="Hard", color="#F44336")

    ax.set_xlabel("Modèle")
    ax.set_ylabel("F1 macro")
    ax.set_title("F1 macro par difficulté  - Easy vs Hard")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["model"].values)
    ax.legend()
    ax.set_ylim(0, 1.1)
    plt.tight_layout()

    path = os.path.join(output_dir, "plots", "accuracy_by_difficulty.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")


def _plot_f1_by_category(summary_df, output_dir):
    cat_cols = [c for c in summary_df.columns if c.startswith("f1_") and
                c not in ("f1_macro", "f1_easy", "f1_hard",
                          "f1_positive", "f1_negative", "f1_neutral",
                          "f1_macro_ci_low", "f1_macro_ci_high")]
    if not cat_cols:
        return

    categories = [c.replace("f1_", "") for c in cat_cols]
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(categories))
    width = 0.25

    for i, (_, row) in enumerate(summary_df.iterrows()):
        vals = [row.get(c, 0) for c in cat_cols]
        ax.bar(x + i * width, vals, width, label=row["model"])

    ax.set_xlabel("Catégorie")
    ax.set_ylabel("F1 macro")
    ax.set_title("F1 macro par catégorie de difficulté")
    ax.set_xticks(x + width)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.set_ylim(0, 1.1)
    plt.tight_layout()

    path = os.path.join(output_dir, "plots", "f1_by_category.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")


def _run_mcnemar_tests(model_names, predictions_dir):
    print("\n--- Tests de McNemar (significativité) ---")
    # on charge toutes les prédictions
    preds = {}
    for model in model_names:
        path = os.path.join(predictions_dir, f"predictions_{model}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            preds[model] = df["predicted"].tolist()

    y_true = pd.read_csv(os.path.join(predictions_dir, f"predictions_{model_names[0]}.csv"))["label"].tolist()

    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            a, b = model_names[i], model_names[j]
            if a in preds and b in preds:
                p = mcnemar_test(y_true, preds[a], preds[b])
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
                print(f"  {a} vs {b} : p={p:.4f} {sig}")
