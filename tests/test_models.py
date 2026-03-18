"""Tests modèles."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import tempfile
from src.models.lexical import LexicalModel
from src.models.classical import ClassicalModel


# === Tests LexicalModel ===

class TestLexicalModel:
    def test_predict_format(self):
        # on vérifie que predict retourne une liste de (label, confidence)
        model = LexicalModel({"method": "feel"})
        textes = ["ce film est excellent", "c'est vraiment nul"]
        res = model.predict(textes)
        assert len(res) == 2
        for label, conf in res:
            assert label in ("positive", "negative", "neutral")
            assert 0 <= conf <= 1

    def test_feel_positif(self):
        # un texte très positif doit etre détecté positif par FEEL
        model = LexicalModel({"method": "feel"})
        res = model.predict(["excellent magnifique superbe formidable"])
        label, conf = res[0]
        assert label == "positive"

    def test_feel_negatif(self):
        model = LexicalModel({"method": "feel"})
        res = model.predict(["horrible nul catastrophique lamentable"])
        label, conf = res[0]
        assert label == "negative"

    def test_save_load(self):
        # on vérifie que save/load marche
        model = LexicalModel({"method": "feel"})
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            model.save(path)
            model2 = LexicalModel()
            model2.load(path)
            assert model2.method == "feel"
        finally:
            os.unlink(path)

    def test_train_ne_plante_pas(self):
        # train fait pas grand chose pour le lexical, mais ça doit pas planter
        model = LexicalModel({"method": "feel"})
        model.train(["texte un", "texte deux"], ["positive", "negative"])
        assert model.trained


# === Tests ClassicalModel ===

class TestClassicalModel:
    # données factices un peu plus grosses pour que TF-IDF marche
    # il faut assez d'exemples pour le min_df=2 et le GridSearchCV
    train_texts = [
        "ce film est vraiment excellent et magnifique",
        "super film j'ai adoré du début à la fin",
        "magnifique histoire touchante et très bien réalisée",
        "un chef d'oeuvre incroyable bravo aux acteurs",
        "j'ai adoré ce film superbe et émouvant",
        "film excellent que je recommande vivement à tous",
        "très beau film magnifique réalisation et jeu d'acteur",
        "un film nul et ennuyeux du début à la fin",
        "horrible je regrette d'avoir regardé cette catastrophe",
        "le pire film que j'ai vu c'est lamentable",
        "nul à chier c'est une arnaque totale",
        "catastrophique film horrible et sans intérêt aucun",
        "je déteste ce film pitoyable et médiocre",
        "un navet insupportable avec des acteurs médiocres",
    ]
    train_labels = [
        "positive", "positive", "positive", "positive",
        "positive", "positive", "positive",
        "negative", "negative", "negative", "negative",
        "negative", "negative", "negative",
    ]

    def test_train_predict(self):
        # on entraîne sur un petit jeu et on vérifie qu'on peut prédire
        model = ClassicalModel({"classifier": "logreg", "gridsearch": False})
        model.train(self.train_texts, self.train_labels)
        assert model.trained

        res = model.predict(["ce film est magnifique", "c'est nul"])
        assert len(res) == 2
        for label, conf in res:
            assert label in ("positive", "negative", "neutral")
            assert 0 <= conf <= 1

    def test_save_load(self):
        model = ClassicalModel({"classifier": "logreg", "gridsearch": False})
        model.train(self.train_texts, self.train_labels)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
            path = f.name
        try:
            model.save(path)
            model2 = ClassicalModel()
            model2.load(path)
            assert model2.trained
            # on vérifie que le modèle chargé peut prédire
            res = model2.predict(["un bon film"])
            assert len(res) == 1
        finally:
            os.unlink(path)

    def test_predict_format_coherent(self):
        # le format doit être (label, confidence) comme le lexical
        model = ClassicalModel({"classifier": "logreg", "gridsearch": False})
        model.train(self.train_texts, self.train_labels)
        res = model.predict(["un film quelconque sans plus"])
        label, conf = res[0]
        assert isinstance(label, str)
        assert isinstance(conf, float)
