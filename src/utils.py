"""Fonctions utilitaires partagées."""

import os
import pandas as pd


# chemins du projet
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
ANNOTATIONS_DIR = os.path.join(DATA_DIR, "annotations")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def load_corpus(path=None):
    """Charge le corpus depuis un CSV."""
    if path is None:
        path = os.path.join(PROCESSED_DIR, "corpus.csv")
    if not os.path.exists(path):
        print(f"Erreur: fichier pas trouvé  - {path}")
        return None
    df = pd.read_csv(path)
    # on vire les lignes vides au cas où
    df = df.dropna(subset=["text"])
    print(f"Corpus chargé : {len(df)} exemples")
    return df


def load_raw_data(path=None):
    """Charge les données brutes."""
    if path is None:
        path = os.path.join(RAW_DIR, "all_reviews.csv")
    if not os.path.exists(path):
        print(f"Erreur: fichier pas trouvé  - {path}")
        return None
    df = pd.read_csv(path)
    print(f"Données brutes chargées : {len(df)} lignes")
    return df


def save_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Sauvegardé : {path} ({len(df)} lignes)")


def get_split_counts(df):
    if "split" not in df.columns:
        print("Pas de colonne 'split' dans le DataFrame")
        return
    for split in ["train", "val", "test"]:
        n = len(df[df["split"] == split])
        print(f"  {split}: {n} exemples")
