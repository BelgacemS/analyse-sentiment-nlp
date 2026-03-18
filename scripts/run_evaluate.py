"""Évaluation comparative des modèles  - métriques, erreurs, plots."""
import sys
import os

# on ajoute la racine du projet au path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import generate_metrics_summary
from src.evaluation.error_analysis import run_error_analysis


def main():
    predictions_dir = "data/processed"
    results_dir = "results"

    # on vérifie que les prédictions existent
    model_names = ["lexical", "classical", "deep"]
    found = []
    for model in model_names:
        path = os.path.join(predictions_dir, f"predictions_{model}.csv")
        if os.path.exists(path):
            found.append(model)
        else:
            print(f"⚠ predictions_{model}.csv introuvable  - skip")

    if not found:
        print("Aucun fichier de prédictions trouvé dans data/processed/")
        print("Lance d'abord run_train.py ou pose les fichiers manuellement.")
        sys.exit(1)

    print(f"Modèles trouvés : {found}")
    print("=" * 60)

    # --- Étape 1 : Métriques ---
    print("\n" + "=" * 60)
    print("ÉTAPE 1 : Calcul des métriques")
    print("=" * 60)
    summary = generate_metrics_summary(found, predictions_dir, results_dir)

    # --- Étape 2 : Analyse d'erreurs ---
    print("\n" + "=" * 60)
    print("ÉTAPE 2 : Analyse des erreurs")
    print("=" * 60)
    run_error_analysis(found, predictions_dir, os.path.join(results_dir, "error_analysis"))

    # --- Résumé final ---
    print("\n" + "=" * 60)
    print("ÉVALUATION TERMINÉE")
    print("=" * 60)
    print(f"\nFichiers générés :")
    print(f"  - {results_dir}/metrics_summary.csv")
    print(f"  - {results_dir}/confusion_matrices/*.png")
    print(f"  - {results_dir}/plots/*.png")
    print(f"  - {results_dir}/error_analysis/*.csv")
    print(f"  - {results_dir}/error_analysis/error_rate_heatmap.png")

    # petit résumé des résultats
    if summary is not None and len(summary) > 0:
        print("\n--- Résumé rapide ---")
        best = summary.loc[summary["f1_macro"].idxmax()]
        print(f"Meilleur modèle (F1 macro) : {best['model']} ({best['f1_macro']:.3f})")
        if "delta_easy_hard" in summary.columns:
            for _, row in summary.iterrows():
                delta = row.get("delta_easy_hard", None)
                if delta is not None:
                    print(f"  {row['model']} : delta easy-hard = {delta:+.3f}")


if __name__ == "__main__":
    main()
