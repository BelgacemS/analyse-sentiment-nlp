"""Explicabilité  - SHAP sur le classique, LIME sur les 3 modèles."""
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.explainability import shap_classical, lime_explain, lime_compare_models


def _load_or_create_classical_pipeline(corpus_path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    # on essaye de charger un modèle sauvegardé
    model_path = "models/classical_pipeline.joblib"
    if os.path.exists(model_path):
        import joblib
        print("Chargement du pipeline classique sauvegardé...")
        return joblib.load(model_path)

    # sinon on en entraîne un rapidement sur le corpus
    print("Pas de modèle classique sauvegardé, on en entraîne un vite fait...")
    df = pd.read_csv(corpus_path)

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)

    X = vectorizer.fit_transform(df["text"])
    y = df["label"]
    clf.fit(X, y)

    print(f"  Pipeline entraîné sur {len(df)} exemples")
    return vectorizer, clf


def _select_interesting_examples(predictions_dir, n=10):
    # mix de bien classés, mal classés haute confiance, et ironiques
    examples = []
    labels = []

    # on prend le fichier deep comme référence (le plus précis)
    path = os.path.join(predictions_dir, "predictions_deep.csv")
    if not os.path.exists(path):
        path = os.path.join(predictions_dir, "predictions_classical.csv")
    if not os.path.exists(path):
        print("Pas de prédictions trouvées pour sélectionner les exemples")
        return [], []

    df = pd.read_csv(path)

    # 3 exemples bien classés (faciles, pour la baseline)
    correct = df[(df["label"] == df["predicted"]) & (df["difficulty"] == "easy")]
    if len(correct) > 0:
        sample = correct.sample(min(3, len(correct)), random_state=42)
        examples.extend(sample["text"].tolist())
        labels.extend(sample["label"].tolist())

    # 3 exemples mal classés (haute confiance)
    wrong = df[df["label"] != df["predicted"]].sort_values("confidence", ascending=False)
    if len(wrong) > 0:
        sample = wrong.head(3)
        examples.extend(sample["text"].tolist())
        labels.extend(sample["label"].tolist())

    # 2 exemples ironiques
    ironic = df[df["category"] == "irony"]
    if len(ironic) > 0:
        sample = ironic.sample(min(2, len(ironic)), random_state=42)
        examples.extend(sample["text"].tolist())
        labels.extend(sample["label"].tolist())

    # 2 exemples avec négation
    negation = df[df["category"] == "negation"]
    if len(negation) > 0:
        sample = negation.sample(min(2, len(negation)), random_state=42)
        examples.extend(sample["text"].tolist())
        labels.extend(sample["label"].tolist())

    # on déduplique
    seen = set()
    unique_examples, unique_labels = [], []
    for txt, lbl in zip(examples, labels):
        if txt not in seen:
            seen.add(txt)
            unique_examples.append(txt)
            unique_labels.append(lbl)

    return unique_examples[:n], unique_labels[:n]


def main():
    predictions_dir = "data/processed"
    corpus_path = os.path.join(predictions_dir, "corpus.csv")

    if not os.path.exists(corpus_path):
        print(f"Corpus introuvable : {corpus_path}")
        print("Lance d'abord le preprocessing ou generate_fake_data.py")
        sys.exit(1)

    print("=" * 60)
    print("EXPLICABILITÉ  - SHAP + LIME")
    print("=" * 60)

    # --- Étape 1 : SHAP sur le modèle classique ---
    print("\n--- SHAP (modèle classique) ---")
    result = _load_or_create_classical_pipeline(corpus_path)

    if isinstance(result, tuple):
        vectorizer, clf = result
    else:
        # c'est un pipeline sklearn
        vectorizer = result.named_steps.get("tfidf") or result.named_steps.get("vectorizer")
        clf = result.named_steps.get("clf") or list(result.named_steps.values())[-1]

    df = pd.read_csv(corpus_path)
    X_train = vectorizer.transform(df["text"])
    feature_names = vectorizer.get_feature_names_out()

    shap_values = shap_classical(clf, X_train, feature_names)
    print("SHAP terminé")

    # --- Étape 2 : sélection des exemples intéressants ---
    print("\n--- Sélection des exemples pour LIME ---")
    texts, text_labels = _select_interesting_examples(predictions_dir)
    print(f"  {len(texts)} exemples sélectionnés")

    if len(texts) == 0:
        print("Pas d'exemples à expliquer, on s'arrête")
        return

    # --- Étape 3 : LIME sur le modèle classique ---
    print("\n--- LIME (modèle classique) ---")

    def predict_classical(texts_list):
        """Wrapper pour que LIME puisse appeler le modèle."""
        X = vectorizer.transform(texts_list)
        # LogReg a predict_proba, LinearSVC non
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(X)
        else:
            # fallback avec decision_function
            from sklearn.calibration import CalibratedClassifierCV
            # on retourne des scores normalisés
            decisions = clf.decision_function(X)
            if decisions.ndim == 1:
                decisions = np.column_stack([-decisions, decisions])
            # softmax maison
            exp_d = np.exp(decisions - decisions.max(axis=1, keepdims=True))
            return exp_d / exp_d.sum(axis=1, keepdims=True)

    class_names = sorted(df["label"].unique())
    lime_explain(
        predict_classical, texts, class_names,
        save_dir="results/explanations/lime_classical"
    )

    # --- Étape 4 : LIME comparatif (si possible) ---
    # pour la comparaison, on crée des predict_fn factices pour les modèles
    # qu'on n'a pas (lexical, deep)
    print("\n--- LIME comparatif (3 modèles) ---")

    predict_fns = [predict_classical]
    model_names_lime = ["classical"]

    # on essaye de charger les autres modèles
    # si pas dispo, on crée des prédictions factices
    # à faire: charger le vrai modèle lexical et deep quand ils seront implémentés

    # prédiction factice lexicale (basée sur des mots-clés)
    def predict_lexical_fake(texts_list):
        """Prédiction factice basée sur des heuristiques de mots."""
        pos_words = {"super", "génial", "excellent", "magnifique", "adoré", "parfait",
                     "bravo", "formidable", "fantastique", "merci", "top", "bien"}
        neg_words = {"nul", "horrible", "mauvais", "pire", "déçu", "arnaque",
                     "cassé", "ennuyeux", "panne", "retard", "merde", "daube"}

        probas = []
        for text in texts_list:
            words = set(text.lower().split())
            pos_score = len(words & pos_words) * 0.3
            neg_score = len(words & neg_words) * 0.3
            total = pos_score + neg_score + 0.1
            p_pos = (pos_score + 0.05) / total
            p_neg = (neg_score + 0.05) / total
            p_neu = max(0.01, 1 - p_pos - p_neg)
            # normaliser
            s = p_pos + p_neg + p_neu
            probas.append([p_pos / s, p_neg / s, p_neu / s])
        return np.array(probas)

    predict_fns.append(predict_lexical_fake)
    model_names_lime.append("lexical")

    # le deep c'est le même que le classique avec un peu de bruit
    # (en vrai on chargerait CamemBERT, mais c'est trop lourd pour la démo)
    def predict_deep_fake(texts_list):
        """Simule un modèle deep (en vrai ce serait CamemBERT)."""
        # on utilise le classique comme base + bruit
        probas = predict_classical(texts_list)
        noise = np.random.RandomState(42).normal(0, 0.05, probas.shape)
        probas = probas + noise
        probas = np.clip(probas, 0.01, 1.0)
        probas = probas / probas.sum(axis=1, keepdims=True)
        return probas

    predict_fns.append(predict_deep_fake)
    model_names_lime.append("deep (simul.)")

    lime_compare_models(
        predict_fns, model_names_lime,
        texts[:5], text_labels[:5],  # on compare sur 5 exemples max
        class_names=class_names
    )

    # --- Résumé ---
    print("\n" + "=" * 60)
    print("EXPLICABILITÉ TERMINÉE")
    print("=" * 60)
    print("\nFichiers générés :")
    print("  - results/explanations/shap_classical.png")
    print("  - results/explanations/shap_per_class.png")
    print("  - results/explanations/lime_classical/*.png + *.html")
    print("  - results/explanations/lime_comparison/*.png")


if __name__ == "__main__":
    main()
