"""Tests preprocessing."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
from src.preprocessing.cleaner import clean_text, clean_dataframe
from src.preprocessing.corpus_builder import rating_to_label, classify_difficulty


# === Tests cleaner ===

class TestCleanText:
    def test_html_tags(self):
        # on vérifie que les balises HTML sont virées
        txt = clean_text("<b>Super</b> film &amp; très <i>bien</i>")
        assert "<b>" not in txt
        assert "<i>" not in txt
        assert "&amp;" not in txt
        assert "super" in txt
        assert "bien" in txt

    def test_urls(self):
        txt = clean_text("Regardez https://www.example.com c'est top")
        assert "https" not in txt
        assert "example" not in txt
        assert "top" in txt

    def test_emojis_remplaces(self):
        # les emojis connus doivent etre convertis en texte
        txt = clean_text("Ce film est top 😍")
        assert "adore" in txt

    def test_ponctuation_excessive(self):
        txt = clean_text("C'est nul!!!!!! Vraiment???")
        # "!!!!!!" doit devenir "!"
        assert "!!!" not in txt
        assert "???" not in txt

    def test_texte_vide_ou_non_string(self):
        # si c'est pas un string, on retourne ""
        assert clean_text(None) == ""
        assert clean_text(42) == ""

    def test_minuscules(self):
        txt = clean_text("SUPER FILM")
        assert txt == "super film"


class TestCleanDataframe:
    def test_filtre_textes_courts(self):
        # les textes < 10 caractères doivent etre virés
        df = pd.DataFrame({
            "text": ["ab", "Ce film est vraiment excellent je recommande"]
        })
        res = clean_dataframe(df)
        assert len(res) == 1
        assert "excellent" in res.iloc[0]["text"]

    def test_filtre_textes_longs(self):
        # les textes > 1000 caractères doivent etre virés
        long_txt = "a " * 600  # ~1200 caractères
        normal = "Ce film est vraiment bien fait et intéressant"
        df = pd.DataFrame({"text": [long_txt, normal]})
        res = clean_dataframe(df)
        assert len(res) == 1

    def test_doublons_supprimes(self):
        df = pd.DataFrame({
            "text": [
                "Ce film est vraiment excellent je recommande",
                "Ce film est vraiment excellent je recommande",
                "Un autre avis complètement différent ici"
            ]
        })
        res = clean_dataframe(df)
        assert len(res) == 2


# === Tests corpus_builder ===

class TestRatingToLabel:
    def test_negatif(self):
        assert rating_to_label(1) == "negative"
        assert rating_to_label(2) == "negative"

    def test_neutre(self):
        assert rating_to_label(3) == "neutral"

    def test_positif(self):
        assert rating_to_label(4) == "positive"
        assert rating_to_label(5) == "positive"


class TestClassifyDifficulty:
    def test_easy_basique(self):
        # un texte simple sans marqueur doit etre "easy"
        diff, cat = classify_difficulty("un film assez correct", "neutral")
        assert diff == "easy"
        assert cat == ""

    def test_ironie_detectee(self):
        # "quelle surprise" est un marqueur d'ironie
        diff, cat = classify_difficulty("quelle surprise encore un retard", "negative")
        assert diff == "hard"
        assert cat == "irony"

    def test_sarcasme_detecte(self):
        diff, cat = classify_difficulty("bravo quel service impeccable rien à dire", "negative")
        # "bravo" peut matcher ironie ou sarcasme selon l'ordre
        # mais "rien à dire" est sarcasme
        assert diff == "hard"

    def test_negation_detectee(self):
        diff, cat = classify_difficulty("c'est pas mal du tout", "positive")
        assert diff == "hard"
        assert cat == "negation"

    def test_slang_detecte(self):
        # il faut au moins 2 marqueurs de slang
        diff, cat = classify_difficulty("mdr c'est trop relou ce truc", "negative")
        assert diff == "hard"
        assert cat == "slang"
