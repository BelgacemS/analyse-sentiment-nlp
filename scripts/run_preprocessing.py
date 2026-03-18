"""Preprocessing  - nettoyage + construction du corpus contrasté."""

import os
import sys
import pandas as pd

# on ajoute la racine du projet au path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import RAW_DIR, PROCESSED_DIR, load_raw_data, save_csv
from src.preprocessing.cleaner import clean_dataframe
from src.preprocessing.corpus_builder import build_corpus
from src.preprocessing.annotator import generate_annotation_file


def download_allocine(nb_per_class=2000):
    print("Téléchargement du dataset allocine depuis HuggingFace...")
    from datasets import load_dataset

    ds = load_dataset("allocine")

    # on prend le train split (le plus gros)
    train = ds["train"].to_pandas()
    print(f"Dataset complet : {len(train)} avis")

    # sous-échantillonnage équilibré
    pos = train[train["label"] == 1].sample(n=nb_per_class, random_state=42)
    neg = train[train["label"] == 0].sample(n=nb_per_class, random_state=42)
    sample = pd.concat([pos, neg], ignore_index=True)

    # on reformate pour matcher le format attendu (text, rating, source)
    # allocine a des labels 0/1, on les garde comme rating
    # corpus_builder sait que pour source="allocine", 0=neg, 1=pos
    result = pd.DataFrame({
        "text": sample["review"],
        "rating": sample["label"],  # 0 ou 1
        "source": "allocine",
    })

    return result


def download_amazon_fr():
    print("Téléchargement du dataset Amazon Reviews FR...")
    from datasets import load_dataset

    try:
        ds = load_dataset("amazon_reviews_multi", "fr", trust_remote_code=True)
        train = ds["train"].to_pandas()
        print(f"Dataset Amazon FR : {len(train)} avis")

        # on veut un mix de notes, on prend ~200 par note
        samples = []
        for star in range(1, 6):
            subset = train[train["stars"] == star]
            n = min(200, len(subset))
            samples.append(subset.sample(n=n, random_state=42))

        sample = pd.concat(samples, ignore_index=True)

        result = pd.DataFrame({
            "text": sample["review_body"],
            "rating": sample["stars"],  # 1 à 5
            "source": "amazon",
        })
        return result

    except Exception as e:
        print(f"Erreur avec Amazon : {e}")
        print("On continue sans Amazon, pas grave")
        return None


def load_or_download_data():
    raw_path = os.path.join(RAW_DIR, "all_reviews.csv")

    if os.path.exists(raw_path):
        print("Données brutes trouvées, chargement...")
        return load_raw_data(raw_path)

    print("Pas de données brutes trouvées, téléchargement...")

    # on télécharge allocine (source principale)
    # on prend 2500 par classe pour compenser la perte Amazon
    allocine = download_allocine(nb_per_class=2500)

    # on essaie Amazon (optionnel, peut planter selon la version de datasets)
    amazon = download_amazon_fr()

    # fusion
    parts = [allocine]
    if amazon is not None:
        parts.append(amazon)

    df = pd.concat(parts, ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # sauvegarde
    save_csv(df, raw_path)
    print(f"Données brutes sauvegardées : {len(df)} avis")

    return df


def main():
    print("=" * 60)
    print("PREPROCESSING  - Construction du corpus contrasté")
    print("=" * 60)

    # 1. chargement des données
    print("\n--- Étape 1 : Chargement des données ---")
    df = load_or_download_data()
    if df is None:
        print("Erreur: impossible de charger les données")
        return

    # 2. nettoyage
    print("\n--- Étape 2 : Nettoyage des textes ---")
    df = clean_dataframe(df)

    # 3. construction du corpus contrasté
    print("\n--- Étape 3 : Construction du corpus ---")
    corpus = build_corpus(df, target_size=4000)

    # 4. sauvegarde du corpus
    corpus_path = os.path.join(PROCESSED_DIR, "corpus.csv")
    save_csv(corpus, corpus_path)

    # 5. génération du fichier d'annotation
    print("\n--- Étape 4 : Génération du fichier d'annotation ---")
    generate_annotation_file(corpus, nb_samples=250)

    print("\n" + "=" * 60)
    print("DONE  - Corpus prêt dans data/processed/corpus.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()
