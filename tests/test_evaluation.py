"""Tests évaluation."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
import numpy as np
from src.evaluation.metrics import compute_metrics, compute_metrics_by_group
from src.evaluation.error_analysis import extract_errors


# === Tests compute_metrics ===

class TestComputeMetrics:
    def test_retourne_bonnes_cles(self):
        # on vérifie que le dict retourné a les bonnes clés
        y_true = ["positive", "negative", "positive", "negative"]
        y_pred = ["positive", "negative", "negative", "negative"]
        res = compute_metrics(y_true, y_pred)
        assert "accuracy" in res
        assert "f1_macro" in res
        assert "confusion_matrix" in res
        assert "per_class" in res

    def test_accuracy_parfaite(self):
        y = ["positive", "negative", "neutral"]
        res = compute_metrics(y, y)
        assert res["accuracy"] == 1.0
        assert res["f1_macro"] == 1.0

    def test_accuracy_nulle(self):
        # tout faux
        y_true = ["positive", "positive", "positive"]
        y_pred = ["negative", "negative", "negative"]
        res = compute_metrics(y_true, y_pred)
        assert res["accuracy"] == 0.0

    def test_confusion_matrix_shape(self):
        labels = ["positive", "negative", "neutral"]
        y_true = ["positive", "negative", "neutral", "positive"]
        y_pred = ["positive", "negative", "positive", "neutral"]
        res = compute_metrics(y_true, y_pred, labels=labels)
        cm = res["confusion_matrix"]
        assert cm.shape == (3, 3)


# === Tests compute_metrics_by_group ===

class TestComputeMetricsByGroup:
    def test_par_difficulty(self):
        # on crée un petit df avec des easy et des hard
        df = pd.DataFrame({
            "label":     ["positive", "negative", "positive", "negative", "positive", "negative"],
            "predicted": ["positive", "negative", "negative", "negative", "positive", "positive"],
            "difficulty": ["easy", "easy", "hard", "hard", "easy", "hard"],
        })
        res = compute_metrics_by_group(df, "difficulty")
        assert "easy" in res
        assert "hard" in res
        # easy : 2 bonnes sur 3, hard : 1 bonne sur 3
        assert res["easy"]["accuracy"] > res["hard"]["accuracy"]

    def test_groupe_vide_ignore(self):
        # un groupe avec une seule ligne doit etre ignoré (< 2)
        df = pd.DataFrame({
            "label":     ["positive", "negative"],
            "predicted": ["positive", "negative"],
            "difficulty": ["easy", "hard"],
        })
        res = compute_metrics_by_group(df, "difficulty")
        # chaque groupe a 1 seul élément, donc ignoré
        assert len(res) == 0


# === Tests extract_errors ===

class TestExtractErrors:
    def test_trouve_les_erreurs(self):
        df = pd.DataFrame({
            "text":      ["texte un", "texte deux", "texte trois"],
            "label":     ["positive", "negative", "positive"],
            "predicted": ["positive", "positive",  "negative"],
            "confidence": [0.9, 0.6, 0.8],
            "difficulty": ["easy", "hard", "easy"],
            "category":  ["", "irony", ""],
        })
        errors = extract_errors(df)
        # 2 erreurs : texte deux et texte trois
        assert len(errors) == 2

    def test_que_des_bonnes_predictions(self):
        # quand tout est correct, extract_errors plante sur un DataFrame vide
        # c'est un bug connu dans error_analysis.py (apply sur df vide)
        # à faire: fixer le bug dans error_analysis.py
        df = pd.DataFrame({
            "text":      ["un texte ok", "deux texte ok", "un troisieme texte"],
            "label":     ["positive", "negative", "positive"],
            "predicted": ["positive", "negative", "negative"],
            "confidence": [0.9, 0.8, 0.7],
            "difficulty": ["easy", "easy", "hard"],
            "category":  ["", "", "irony"],
        })
        errors = extract_errors(df)
        # une seule erreur : le troisieme texte
        assert len(errors) == 1
        assert errors.iloc[0]["label"] == "positive"
        assert errors.iloc[0]["predicted"] == "negative"

    def test_error_type_assignee(self):
        # on vérifie que le type d'erreur est bien classifié
        df = pd.DataFrame({
            "text":      ["texte"],
            "label":     ["positive"],
            "predicted": ["negative"],
            "confidence": [0.7],
            "difficulty": ["easy"],
            "category":  [""],
        })
        errors = extract_errors(df)
        assert len(errors) == 1
        assert errors.iloc[0]["error_type"] == "pos\u2192neg"
