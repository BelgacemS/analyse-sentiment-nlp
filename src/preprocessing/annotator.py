"""Outils pour l'annotation manuelle du corpus."""

import pandas as pd
import numpy as np
import os

from src.utils import ANNOTATIONS_DIR, save_csv


def generate_annotation_file(df, nb_samples=250, output_path=None):
    """Génère un CSV pour l'annotation manuelle (~60% hard, 40% easy)."""
    if output_path is None:
        output_path = os.path.join(ANNOTATIONS_DIR, "annotation_sample.csv")

    # on veut ~60% de hard et ~40% de easy dans l'échantillon
    # (les hard sont plus intéressants à vérifier)
    hard = df[df["difficulty"] == "hard"]
    easy = df[df["difficulty"] == "easy"]

    nb_hard = min(int(nb_samples * 0.6), len(hard))
    nb_easy = min(nb_samples - nb_hard, len(easy))

    sample_hard = hard.sample(n=nb_hard, random_state=42)
    sample_easy = easy.sample(n=nb_easy, random_state=42)

    sample = pd.concat([sample_hard, sample_easy], ignore_index=True)
    # on mélange pour que l'annotateur ne voie pas le pattern
    sample = sample.sample(frac=1, random_state=123).reset_index(drop=True)

    # on construit le fichier d'annotation
    annotation = pd.DataFrame({
        "id": range(1, len(sample) + 1),
        "text": sample["text"],
        "source": sample["source"],
        "label_auto": sample["label"],
        "difficulty_auto": sample["difficulty"],
        "category_auto": sample["category"],
        # colonnes à remplir par l'annotateur
        "label_manual": "",
        "difficulty_manual": "",
        "category_manual": "",
        "notes": "",
    })

    save_csv(annotation, output_path)
    print(f"Fichier d'annotation généré : {nb_hard} hard + {nb_easy} easy = {len(annotation)} exemples")
    print(f"→ {output_path}")

    return annotation


def compute_cohen_kappa(labels_a, labels_b):
    """Kappa de Cohen entre deux annotateurs."""
    # on vire les cas où l'un des deux n'a pas annoté
    mask = (labels_a != "") & (labels_b != "")
    a = labels_a[mask]
    b = labels_b[mask]

    if len(a) == 0:
        print("Erreur: aucune annotation à comparer")
        return None

    n = len(a)
    categories = sorted(set(list(a.unique()) + list(b.unique())))

    # accord observé
    po = (a == b).sum() / n

    # accord attendu par hasard
    pe = 0
    for cat in categories:
        pe += (a == cat).sum() / n * (b == cat).sum() / n

    # kappa
    if pe == 1:
        kappa = 1.0
    else:
        kappa = (po - pe) / (1 - pe)

    return kappa


def evaluate_annotations(annotation_path, annotator_col="label_manual"):
    """Compare labels auto vs manuels + kappa inter-annotateurs."""
    df = pd.read_csv(annotation_path)

    # on garde que les lignes annotées
    annotated = df[df[annotator_col].notna() & (df[annotator_col] != "")]

    if len(annotated) == 0:
        print("Aucune annotation trouvée dans la colonne", annotator_col)
        return None

    print(f"\n=== Évaluation des annotations ({len(annotated)} exemples) ===")

    # accord auto vs manuel
    accord = (annotated["label_auto"] == annotated[annotator_col]).sum()
    pct = accord / len(annotated) * 100
    print(f"Accord auto/manuel : {accord}/{len(annotated)} ({pct:.1f}%)")

    # kappa auto vs manuel
    kappa = compute_cohen_kappa(
        annotated["label_auto"].astype(str),
        annotated[annotator_col].astype(str)
    )
    print(f"Kappa auto/manuel : {kappa:.3f}")

    # interprétation
    if kappa is not None:
        if kappa > 0.80:
            print("→ Accord presque parfait")
        elif kappa > 0.60:
            print("→ Accord substantiel")
        elif kappa > 0.40:
            print("→ Accord modéré")
        elif kappa > 0.20:
            print("→ Accord faible")
        else:
            print("→ Accord quasi nul ou négatif")

    # détail par difficulté
    for diff in ["easy", "hard"]:
        subset = annotated[annotated["difficulty_auto"] == diff]
        if len(subset) > 0:
            acc = (subset["label_auto"] == subset[annotator_col]).sum()
            print(f"  {diff}: {acc}/{len(subset)} ({acc/len(subset)*100:.1f}%)")

    # si un deuxième annotateur existe
    if "label_manual_2" in df.columns:
        annotated_2 = df[
            df["label_manual"].notna() & (df["label_manual"] != "") &
            df["label_manual_2"].notna() & (df["label_manual_2"] != "")
        ]
        if len(annotated_2) > 0:
            kappa_inter = compute_cohen_kappa(
                annotated_2["label_manual"].astype(str),
                annotated_2["label_manual_2"].astype(str)
            )
            print(f"\nKappa inter-annotateurs : {kappa_inter:.3f}")

    results = {
        "nb_annotated": len(annotated),
        "accord_pct": pct,
        "kappa": kappa,
    }
    return results
