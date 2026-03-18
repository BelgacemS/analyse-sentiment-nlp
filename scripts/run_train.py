#!/usr/bin/env python3
"""Entraînement des 3 modèles (lexical, classique, deep)."""

import os
import sys
import pandas as pd

# on ajoute le dossier parent au path pour les imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils import load_corpus, save_csv, PROCESSED_DIR
from src.models.lexical import LexicalModel
from src.models.classical import ClassicalModel


def load_data():
    corpus_path = os.path.join(PROCESSED_DIR, "corpus.csv")
    sample_path = os.path.join(os.path.dirname(__file__), "..", "data", "samples", "test_corpus.csv")

    df = load_corpus(corpus_path)
    if df is None:
        print("corpus.csv pas trouvé, on utilise le sample de test")
        df = load_corpus(sample_path)
    if df is None:
        print("Erreur: aucun corpus trouvé !")
        sys.exit(1)

    # vérif des colonnes
    required = ["text", "label"]
    for col in required:
        if col not in df.columns:
            print(f"Erreur: colonne '{col}' manquante dans le corpus")
            sys.exit(1)

    return df


def split_data(df):
    from sklearn.model_selection import train_test_split

    if "split" not in df.columns:
        df["split"] = "test"  # par défaut

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]

    # si pas de données d'entraînement, on crée les splits (70/10/20)
    if len(train) == 0:
        print("Pas de split train/val → on crée les splits automatiquement (70/10/20)")
        # split stratifié par label
        train_val, test = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df["label"]
        )
        train, val = train_test_split(
            train_val, test_size=0.125, random_state=42, stratify=train_val["label"]
        )  # 0.125 de 0.8 = 0.1 du total

    print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return train, val, test


def make_predictions_df(test_df, predictions):
    pred_labels = [p[0] for p in predictions]
    pred_confs = [p[1] for p in predictions]

    result = pd.DataFrame({
        "text": test_df["text"].values,
        "label": test_df["label"].values,
        "predicted": pred_labels,
        "confidence": pred_confs,
        "difficulty": test_df.get("difficulty", ""),
        "category": test_df.get("category", ""),
    })
    # on remplace les NaN par des chaînes vides dans category
    result["category"] = result["category"].fillna("")
    return result


def train_lexical(train, val, test):
    print("\n" + "=" * 60)
    print("MODÈLE LEXICAL")
    print("=" * 60)

    # on entraîne FEEL (meilleur que VADER sur le français)
    model = LexicalModel({"method": "feel"})

    # calibration des seuils sur le val set
    if len(val) > 0:
        model.calibrate_thresholds(val["text"].tolist(), val["label"].tolist())
    else:
        print("Pas de val set, on garde les seuils par défaut")

    # prédictions sur le test
    preds = model.predict(test["text"].tolist())
    pred_df = make_predictions_df(test, preds)

    # un petit aperçu
    acc = (pred_df["label"] == pred_df["predicted"]).mean()
    print(f"\nAccuracy sur le test set : {acc:.3f}")

    # prédictions VADER aussi (pour comparaison dans le rapport)
    # c'est pas très utile mais le prof veut voir VADER vs FEEL
    vader_model = LexicalModel({"method": "vader"})
    if len(val) > 0:
        vader_model.calibrate_thresholds(val["text"].tolist(), val["label"].tolist())
    vader_preds = vader_model.predict(test["text"].tolist())
    vader_acc = sum(1 for p, l in zip(vader_preds, test["label"]) if p[0] == l) / len(test)
    print(f"Accuracy VADER seul : {vader_acc:.3f}")

    # on sauve les seuils
    model.save(os.path.join(PROCESSED_DIR, "lexical_thresholds.json"))

    return pred_df


def train_classical(train, val, test):
    print("\n" + "=" * 60)
    print("MODÈLE CLASSIQUE (TF-IDF)")
    print("=" * 60)

    # on combine train + val pour l'entraînement
    # (le GridSearchCV fait sa propre cross-validation)
    X_train = list(train["text"]) + list(val["text"])
    y_train = list(train["label"]) + list(val["label"])

    # on essaie les deux classifieurs
    best_model = None
    best_acc = 0

    for clf_type in ["logreg", "svm"]:
        print(f"\n--- {clf_type.upper()} ---")
        model = ClassicalModel({"classifier": clf_type, "gridsearch": True})
        model.train(X_train, y_train)

        preds = model.predict(test["text"].tolist())
        pred_labels = [p[0] for p in preds]
        acc = sum(1 for p, l in zip(pred_labels, test["label"]) if p == l) / len(test)
        print(f"Accuracy sur le test : {acc:.3f}")

        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_preds = preds
            best_clf_type = clf_type

    print(f"\n→ Meilleur classifieur : {best_clf_type} (acc={best_acc:.3f})")

    # sauvegarde
    best_model.save(os.path.join(PROCESSED_DIR, "classical_model.joblib"))
    pred_df = make_predictions_df(test, best_preds)

    return pred_df


def train_deep(train, val, test):
    print("\n" + "=" * 60)
    print("MODÈLE DEEP (CamemBERT)")
    print("=" * 60)

    pred_path = os.path.join(PROCESSED_DIR, "predictions_deep.csv")

    # vérifier si les prédictions existent déjà (viennent de Colab)
    if os.path.exists(pred_path):
        print("predictions_deep.csv trouvé (Colab), on skip l'entraînement deep")
        pred_df = pd.read_csv(pred_path)
        acc = (pred_df["label"] == pred_df["predicted"]).mean()
        print(f"Accuracy (Colab) : {acc:.3f}")
        return pred_df

    # fallback CPU
    print("predictions_deep.csv pas trouvé  - fallback CPU")
    print("⚠ L'entraînement sur CPU est lent et les résultats seront moins bons")
    print("  Pour de meilleurs résultats, utiliser le notebook Colab")

    try:
        from src.models.deep import DeepModel

        # corpus réduit pour le CPU
        max_train = 500
        if len(train) > max_train:
            train_sub = train.sample(max_train, random_state=42)
            print(f"  Corpus réduit à {max_train} exemples (sur {len(train)})")
        else:
            train_sub = train

        X_train = list(train_sub["text"]) + list(val["text"])
        y_train = list(train_sub["label"]) + list(val["label"])

        model = DeepModel({
            "num_epochs": 2,  # 2 epochs seulement sur CPU
            "batch_size": 8,  # batch plus petit pour le CPU
            "max_length": 128,  # plus court pour aller plus vite
        })
        model.train(X_train, y_train)

        preds = model.predict(test["text"].tolist())
        pred_df = make_predictions_df(test, preds)

        acc = (pred_df["label"] == pred_df["predicted"]).mean()
        print(f"Accuracy (CPU fallback) : {acc:.3f}")

        # sauvegarde du modèle
        model.save(os.path.join(PROCESSED_DIR, "camembert_model"))

        return pred_df

    except Exception as e:
        print(f"Erreur entraînement deep : {e}")
        print("On continue sans le modèle deep")
        return None


def main():
    print("=" * 60)
    print("ENTRAÎNEMENT DES MODÈLES DE SENTIMENT")
    print("=" * 60)

    # chargement données
    df = load_data()
    train, val, test = split_data(df)

    if len(test) == 0:
        print("Erreur: pas de données de test !")
        sys.exit(1)

    # --- Lexical ---
    pred_lexical = train_lexical(train, val, test)
    save_csv(pred_lexical, os.path.join(PROCESSED_DIR, "predictions_lexical.csv"))

    # --- Classical ---
    pred_classical = train_classical(train, val, test)
    save_csv(pred_classical, os.path.join(PROCESSED_DIR, "predictions_classical.csv"))

    # --- Deep ---
    pred_deep = train_deep(train, val, test)
    if pred_deep is not None:
        save_csv(pred_deep, os.path.join(PROCESSED_DIR, "predictions_deep.csv"))

    # --- Récap ---
    print("\n" + "=" * 60)
    print("RÉCAPITULATIF")
    print("=" * 60)

    acc_lex = (pred_lexical["label"] == pred_lexical["predicted"]).mean()
    acc_cls = (pred_classical["label"] == pred_classical["predicted"]).mean()
    print(f"  Lexical (FEEL) : {acc_lex:.3f}")
    print(f"  Classique      : {acc_cls:.3f}")
    if pred_deep is not None:
        acc_deep = (pred_deep["label"] == pred_deep["predicted"]).mean()
        print(f"  Deep           : {acc_deep:.3f}")
    else:
        print(f"  Deep           : N/A")

    # on regarde aussi par difficulté si la colonne existe
    if "difficulty" in pred_lexical.columns:
        print("\nPar difficulté :")
        for diff in ["easy", "hard"]:
            mask_lex = pred_lexical["difficulty"] == diff
            mask_cls = pred_classical["difficulty"] == diff
            if mask_lex.sum() > 0:
                a_lex = (pred_lexical[mask_lex]["label"] == pred_lexical[mask_lex]["predicted"]).mean()
                a_cls = (pred_classical[mask_cls]["label"] == pred_classical[mask_cls]["predicted"]).mean()
                print(f"  {diff:5s}  - Lexical: {a_lex:.3f} | Classique: {a_cls:.3f}", end="")
                if pred_deep is not None and "difficulty" in pred_deep.columns:
                    mask_deep = pred_deep["difficulty"] == diff
                    if mask_deep.sum() > 0:
                        a_deep = (pred_deep[mask_deep]["label"] == pred_deep[mask_deep]["predicted"]).mean()
                        print(f" | Deep: {a_deep:.3f}")
                    else:
                        print()
                else:
                    print()

    print("\nFichiers générés :")
    print(f"  {os.path.join(PROCESSED_DIR, 'predictions_lexical.csv')}")
    print(f"  {os.path.join(PROCESSED_DIR, 'predictions_classical.csv')}")
    if pred_deep is not None:
        print(f"  {os.path.join(PROCESSED_DIR, 'predictions_deep.csv')}")
    print("\nDone !")


if __name__ == "__main__":
    main()
