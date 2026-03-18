# Analyse de sentiment face à l'ironie et au sarcasme

Comparaison de 3 approches (lexicale, ML classique, deep learning) pour l'analyse de sentiment en français, avec un focus sur les cas difficiles : ironie, sarcasme, négation complexe et langage informel. L'objectif est d'analyser qualitativement pourquoi et comment chaque modèle échoue sur ces cas.

## Installation

```bash
pip install -r requirements.txt
```

## Lancer le pipeline

Les commandes dans l'ordre :

```bash
# 1. Télécharger les données (AlloCiné + French Book Reviews)
python scripts/run_download.py

# 2. Preprocessing : nettoyage + construction du corpus contrasté
python scripts/run_preprocessing.py

# 3. Entraînement des modèles (lexical + classique en local, deep en fallback CPU)
python scripts/run_train.py

# 4. Évaluation comparative + analyse d'erreurs
python scripts/run_evaluate.py

# 5. Explicabilité (SHAP + LIME)
python scripts/run_explain.py
```

## Entraînement CamemBERT (GPU recommandé)

L'entraînement de CamemBERT sur CPU est possible mais lent et donne des résultats limités. Pour de meilleurs résultats :

1. Ouvrir `notebooks/train_camembert.ipynb` dans Google Colab
2. Activer le GPU : **Runtime → Change runtime type → T4 GPU**
3. Cliquer **Exécuter tout**
4. Récupérer le fichier `predictions_deep.csv` téléchargé automatiquement
5. Le placer dans `data/processed/predictions_deep.csv`

Si ce fichier existe déjà, `run_train.py` l'utilise directement et skip l'entraînement deep.

## Dashboard interactif

```bash
streamlit run src/dashboard/app.py
```

Le dashboard permet d'explorer les résultats sur le test set :
- Vue d'ensemble des métriques
- Exploration exemple par exemple avec les prédictions des 3 modèles
- Analyse des erreurs par catégorie (ironie, sarcasme, négation, argot)
- Visualisations d'explicabilité (SHAP/LIME)

## Structure du projet

```
├── data/
│   ├── raw/                  # données brutes téléchargées
│   ├── processed/            # corpus, prédictions, modèles
│   ├── annotations/          # fichier d'annotation manuelle
│   └── samples/              # petits fichiers de test
├── src/
│   ├── data_collection/      # téléchargement et fusion des datasets
│   ├── preprocessing/        # nettoyage, construction du corpus
│   ├── models/               # lexical (FEEL), classique (TF-IDF+SVM), deep (CamemBERT)
│   ├── evaluation/           # métriques, analyse d'erreurs, explicabilité
│   ├── dashboard/            # dashboard Streamlit
│   └── utils.py
├── notebooks/
│   ├── exploration.ipynb     # exploration et stats du corpus
│   └── train_camembert.ipynb # fine-tuning CamemBERT sur Colab
├── scripts/                  # scripts du pipeline
├── tests/                    # tests unitaires
└── results/                  # métriques, plots, analyses
```

## Sources de données

- **AlloCiné** : ~2500 avis de films, labels positif/négatif ([HuggingFace](https://huggingface.co/datasets/allocine))
- **French Book Reviews** : ~1500 avis de livres, notes 1-5 ([HuggingFace](https://huggingface.co/datasets/Abirate/french_book_reviews))

## Tests

```bash
python -m pytest tests/ -v
```
