"""Fusion des datasets bruts."""

import os
import glob
import pandas as pd


DATA_RAW = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")


def load_raw_datasets():
    dfs = []
    csv_files = glob.glob(os.path.join(DATA_RAW, "*.csv"))

    # on exclut le fichier fusionné s'il existe déjà
    csv_files = [f for f in csv_files if not f.endswith("all_reviews.csv")]

    for f in csv_files:
        df = pd.read_csv(f)
        print(f"  Chargé {os.path.basename(f)} : {len(df)} lignes")
        dfs.append(df)

    if not dfs:
        print("Erreur: aucun fichier CSV trouvé dans data/raw/")
        return None

    return pd.concat(dfs, ignore_index=True)


def deduplicate(df):
    nb_avant = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    nb_apres = len(df)
    if nb_avant != nb_apres:
        print(f"  Dédupliqué : {nb_avant} → {nb_apres} (-{nb_avant - nb_apres})")
    else:
        print(f"  Pas de doublons trouvés ({nb_apres} lignes)")
    return df


def print_stats(df):
    print("\n" + "=" * 60)
    print("STATISTIQUES DU DATASET FUSIONNÉ")
    print("=" * 60)

    print(f"\nTotal : {len(df)} avis\n")

    # par source
    print("Par source :")
    for src, count in df["source"].value_counts().items():
        print(f"  {src} : {count}")

    # distribution des ratings
    print("\nDistribution des ratings :")
    for rating, count in df["rating"].value_counts().sort_index().items():
        bar = "█" * (count // 50)
        print(f"  {int(rating)} : {count:>5} {bar}")

    # quelques exemples
    print("\nExemples aléatoires :")
    for _, row in df.sample(3, random_state=42).iterrows():
        txt = row["text"][:80] + "..." if len(str(row["text"])) > 80 else row["text"]
        print(f"  [{row['source']}] (rating={int(row['rating'])}) {txt}")


def merge_all():
    print("=" * 60)
    print("FUSION DES DATASETS")
    print("=" * 60)

    df = load_raw_datasets()
    if df is None:
        return None

    # on vérifie que les colonnes sont bonnes
    expected_cols = {"text", "rating", "source"}
    if not expected_cols.issubset(set(df.columns)):
        missing = expected_cols - set(df.columns)
        print(f"Erreur: colonnes manquantes : {missing}")
        return None

    # on garde que les colonnes du contrat
    df = df[["text", "rating", "source"]]

    # déduplique
    df = deduplicate(df)

    # on vire les lignes vides
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]

    # on s'assure que rating est un int
    df["rating"] = df["rating"].astype(int)

    # stats
    print_stats(df)

    # sauvegarde
    out_path = os.path.join(DATA_RAW, "all_reviews.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSauvegardé dans {out_path}")

    return df


if __name__ == "__main__":
    merge_all()
