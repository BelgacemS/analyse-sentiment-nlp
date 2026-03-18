"""Analyse qualitative des erreurs par modèle."""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def extract_errors(df, model_name=None):
    """Extrait les erreurs d'un modèle."""
    errors = df[df["label"] != df["predicted"]].copy()
    if model_name:
        errors["model"] = model_name

    # on catégorise le type d'erreur
    errors["error_type"] = errors.apply(_classify_error, axis=1)

    print(f"  {len(errors)} erreurs sur {len(df)} exemples ({len(errors)/len(df):.1%})")
    return errors


def _classify_error(row):
    true, pred = row["label"], row["predicted"]
    if true == "positive" and pred == "negative":
        return "pos→neg"
    elif true == "negative" and pred == "positive":
        return "neg→pos"
    elif true == "neutral":
        return f"neu→{pred[:3]}"
    elif pred == "neutral":
        return f"{true[:3]}→neu"
    return f"{true[:3]}→{pred[:3]}"


def find_common_errors(predictions_dict):
    """Erreurs communes = exemples où TOUS les modèles se trompent."""
    error_sets = {}
    for model, df in predictions_dict.items():
        wrong_idx = set(df[df["label"] != df["predicted"]].index)
        error_sets[model] = wrong_idx

    # intersection = erreurs communes
    common = set.intersection(*error_sets.values())

    # on récupère les détails depuis le premier modèle
    first_model = list(predictions_dict.keys())[0]
    first_df = predictions_dict[first_model]
    common_df = first_df.loc[list(common)].copy()

    # c'est un peu moche mais ça marche  - on colle les preds de chaque modèle
    for model, df in predictions_dict.items():
        common_df[f"pred_{model}"] = df.loc[list(common), "predicted"].values
        common_df[f"conf_{model}"] = df.loc[list(common), "confidence"].values

    print(f"\n{len(common)} erreurs communes aux {len(predictions_dict)} modèles")
    return common_df


def find_model_specific_errors(predictions_dict):
    """Erreurs spécifiques : un modèle se trompe, les autres non."""
    error_sets = {}
    for model, df in predictions_dict.items():
        wrong_idx = set(df[df["label"] != df["predicted"]].index)
        error_sets[model] = wrong_idx

    specific = {}
    for model in predictions_dict:
        # erreurs de ce modèle qui ne sont PAS dans les erreurs des autres
        others = set.union(*[error_sets[m] for m in error_sets if m != model])
        only_this = error_sets[model] - others
        specific[model] = predictions_dict[model].loc[list(only_this)].copy()
        print(f"  {model} : {len(only_this)} erreurs spécifiques")

    return specific


def find_hardest_examples(predictions_dict, top_n=20):
    """Top-N exemples les plus trompeurs (haute confiance + mauvaise prédiction)."""
    rows = []

    for model, df in predictions_dict.items():
        errors = df[df["label"] != df["predicted"]].copy()
        for _, row in errors.iterrows():
            rows.append({
                "text": row["text"],
                "label": row["label"],
                "predicted": row["predicted"],
                "confidence": row["confidence"],
                "difficulty": row.get("difficulty", ""),
                "category": row.get("category", ""),
                "model": model,
                # score de "tromperie" : plus la confiance est haute, plus c'est intéressant
                "deception_score": row["confidence"],
            })

    hardest = pd.DataFrame(rows)
    hardest = hardest.sort_values("deception_score", ascending=False).head(top_n)
    return hardest.reset_index(drop=True)


def categorize_error_reasons(errors_df):
    """Ajoute une colonne 'reason' selon la catégorie de difficulté."""
    reason_map = {
        "irony": "Ironie non détectée  - mots positifs utilisés dans un contexte négatif",
        "sarcasm": "Sarcasme non capté  - le modèle prend le texte au premier degré",
        "negation": "Négation mal gérée  - 'pas mauvais' interprété comme 'mauvais'",
        "slang": "Argot/informel  - vocabulaire hors distribution du modèle",
    }

    errors_df = errors_df.copy()
    errors_df["reason"] = errors_df["category"].map(reason_map)
    # pour les easy : erreur "simple"
    errors_df.loc[errors_df["difficulty"] == "easy", "reason"] = "Erreur basique  - classification incorrecte malgré signal clair"
    errors_df["reason"] = errors_df["reason"].fillna("Autre / non catégorisé")

    return errors_df


def run_error_analysis(model_names, predictions_dir="data/processed",
                        output_dir="results/error_analysis"):
    """Lance l'analyse d'erreurs complète."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "model_specific_errors"), exist_ok=True)

    # chargement des prédictions
    predictions = {}
    for model in model_names:
        path = os.path.join(predictions_dir, f"predictions_{model}.csv")
        if not os.path.exists(path):
            print(f"SKIP {model} : {path} introuvable")
            continue
        predictions[model] = pd.read_csv(path)

    if len(predictions) == 0:
        print("Aucune prédiction trouvée, on arrête là")
        return

    # --- 1. Erreurs par modèle ---
    print("=== Erreurs par modèle ===")
    all_errors = []
    for model, df in predictions.items():
        print(f"\n{model.upper()} :")
        errors = extract_errors(df, model)
        errors = categorize_error_reasons(errors)
        all_errors.append(errors)

        # stats par type d'erreur
        print(f"  Types d'erreur :")
        for err_type, count in errors["error_type"].value_counts().items():
            print(f"    {err_type} : {count}")

    # --- 2. Erreurs communes ---
    print("\n=== Erreurs communes ===")
    common = find_common_errors(predictions)
    if len(common) > 0:
        common_out = common[["text", "label", "difficulty", "category"] +
                            [c for c in common.columns if c.startswith("pred_") or c.startswith("conf_")]]
        common_out.to_csv(os.path.join(output_dir, "common_errors.csv"), index=False)
        print(f"  Sauvegardé : {output_dir}/common_errors.csv")

        # on regarde si les erreurs communes sont surtout sur du hard
        if "difficulty" in common.columns:
            hard_ratio = (common["difficulty"] == "hard").mean()
            print(f"  {hard_ratio:.0%} des erreurs communes sont sur des exemples 'hard'")

    # --- 3. Erreurs spécifiques ---
    print("\n=== Erreurs spécifiques à chaque modèle ===")
    specific = find_model_specific_errors(predictions)
    for model, spec_df in specific.items():
        if len(spec_df) > 0:
            path = os.path.join(output_dir, "model_specific_errors", f"{model}_errors.csv")
            spec_df[["text", "label", "predicted", "confidence", "difficulty", "category"]].to_csv(path, index=False)

    # --- 4. Exemples les plus trompeurs ---
    print("\n=== Top 20 exemples les plus trompeurs ===")
    hardest = find_hardest_examples(predictions, top_n=20)
    hardest = categorize_error_reasons(hardest)
    hardest.to_csv(os.path.join(output_dir, "hardest_examples.csv"), index=False)
    print(f"  Sauvegardé : {output_dir}/hardest_examples.csv")

    # on affiche les top 5
    for _, row in hardest.head(5).iterrows():
        print(f"  [{row['model']}] conf={row['confidence']:.2f} | "
              f"vrai={row['label']} prédit={row['predicted']}")
        print(f"    \"{row['text'][:80]}...\"")
        print(f"    Raison : {row.get('reason', '?')}")

    # --- 5. Stats par catégorie × modèle ---
    print("\n=== Taux d'erreur par catégorie × modèle ===")
    _plot_error_rate_by_category(predictions, output_dir)

    # --- 6. Tableau récap des erreurs ---
    _generate_error_summary_table(predictions, output_dir)

    return common, specific, hardest


def _plot_error_rate_by_category(predictions, output_dir):
    categories = ["irony", "sarcasm", "negation", "slang"]
    models = list(predictions.keys())

    matrix = []
    for cat in categories:
        row = []
        for model in models:
            df = predictions[model]
            subset = df[df["category"] == cat]
            if len(subset) > 0:
                err_rate = (subset["label"] != subset["predicted"]).mean()
                row.append(round(err_rate, 3))
            else:
                row.append(0)
        matrix.append(row)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=models, yticklabels=categories, ax=ax,
                vmin=0, vmax=1)
    ax.set_title("Taux d'erreur par catégorie et modèle")
    ax.set_xlabel("Modèle")
    ax.set_ylabel("Catégorie")
    plt.tight_layout()

    path = os.path.join(output_dir, "error_rate_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")


def _generate_error_summary_table(predictions, output_dir):
    rows = []
    for model, df in predictions.items():
        total_errors = (df["label"] != df["predicted"]).sum()
        easy_errors = ((df["label"] != df["predicted"]) & (df["difficulty"] == "easy")).sum()
        hard_errors = ((df["label"] != df["predicted"]) & (df["difficulty"] == "hard")).sum()

        row = {
            "model": model,
            "total_errors": total_errors,
            "total_examples": len(df),
            "error_rate": round(total_errors / len(df), 3),
            "easy_errors": easy_errors,
            "hard_errors": hard_errors,
        }
        # erreurs par catégorie
        for cat in ["irony", "sarcasm", "negation", "slang"]:
            subset = df[df["category"] == cat]
            if len(subset) > 0:
                row[f"errors_{cat}"] = ((subset["label"] != subset["predicted"]).sum())
                row[f"total_{cat}"] = len(subset)
            else:
                row[f"errors_{cat}"] = 0
                row[f"total_{cat}"] = 0

        rows.append(row)

    summary = pd.DataFrame(rows)
    path = os.path.join(output_dir, "error_summary.csv")
    summary.to_csv(path, index=False)
    print(f"\n  Résumé erreurs : {path}")
