"""Script principal : télécharge les datasets puis les fusionne."""

import sys
import os

# on ajoute la racine du projet au path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_collection.download import download_all
from src.data_collection.merge import merge_all


def main():
    print("=" * 60)
    print("PIPELINE DATA COLLECTION")
    print("=" * 60)
    print()

    # étape 1 : téléchargement
    download_all()

    print()

    # étape 2 : fusion
    merge_all()

    print()
    print("Pipeline terminé !")


if __name__ == "__main__":
    main()
