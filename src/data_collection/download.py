"""Téléchargement des datasets."""

import os
import pandas as pd
from datasets import load_dataset


DATA_RAW = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")


def download_allocine(nb_samples=2500):
    print("Téléchargement du dataset AlloCiné...")
    ds = load_dataset("allocine")

    # on prend le train split (le plus gros)
    df = ds["train"].to_pandas()
    print(f"  Dataset complet : {len(df)} avis")

    # on équilibre pos/neg
    nb_per_class = nb_samples // 2
    df_pos = df[df["label"] == 1].sample(n=nb_per_class, random_state=42)
    df_neg = df[df["label"] == 0].sample(n=nb_per_class, random_state=42)
    df = pd.concat([df_pos, df_neg]).sample(frac=1, random_state=42).reset_index(drop=True)

    # on convertit les labels en rating : 0 → 1, 1 → 5
    df["rating"] = df["label"].map({0: 1, 1: 5})
    df["source"] = "allocine"

    # on garde que les colonnes utiles
    df = df.rename(columns={"review": "text"})[["text", "rating", "source"]]

    print(f"  Sous-échantillon : {len(df)} avis ({nb_per_class} pos + {nb_per_class} neg)")

    out_path = os.path.join(DATA_RAW, "allocine.csv")
    df.to_csv(out_path, index=False)
    print(f"  Sauvegardé dans {out_path}")
    return df


def download_french_books(nb_samples=1500):
    # NOTE: amazon_reviews_multi est defunct depuis 2024, on utilise
    # french_book_reviews à la place  - même principe : avis FR avec notes 1-5
    print("\nTéléchargement du dataset French Book Reviews...")
    ds = load_dataset("Abirate/french_book_reviews")

    df = ds["train"].to_pandas()
    print(f"  Dataset complet : {len(df)} avis")

    # sous-échantillonnage avec mix de notes
    if len(df) > nb_samples:
        df = df.sample(n=nb_samples, random_state=42).reset_index(drop=True)

    df["source"] = "books"

    # on renomme pour correspondre au format attendu
    df = df.rename(columns={"reader_review": "text"})
    df["rating"] = df["rating"].astype(int)
    # quelques avis ont un rating de 0, on les ramène à 1
    df.loc[df["rating"] < 1, "rating"] = 1
    df = df[["text", "rating", "source"]]

    # on vire les textes vides
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]

    print(f"  Sous-échantillon : {len(df)} avis")
    print(f"  Distribution des notes :")
    print(df["rating"].value_counts().sort_index().to_string())

    out_path = os.path.join(DATA_RAW, "french_books.csv")
    df.to_csv(out_path, index=False)
    print(f"  Sauvegardé dans {out_path}")
    return df


# à faire: ajouter un dataset de tweets FR si on en trouve un bon sur HuggingFace


def download_all():
    os.makedirs(DATA_RAW, exist_ok=True)

    print("=" * 60)
    print("TÉLÉCHARGEMENT DES DATASETS")
    print("=" * 60)

    df_allocine = download_allocine()
    df_books = download_french_books()

    print("\n" + "=" * 60)
    print("RÉSUMÉ")
    print("=" * 60)
    print(f"  AlloCiné : {len(df_allocine)} avis")
    print(f"  French Books : {len(df_books)} avis")
    print(f"  Total : {len(df_allocine) + len(df_books)} avis")

    return df_allocine, df_books


if __name__ == "__main__":
    download_all()
