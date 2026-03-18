"""Explicabilité : SHAP sur le classique, LIME sur tous les modèles."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def shap_classical(pipeline, X_train_vec, feature_names, save_dir="results/explanations"):
    """SHAP sur le modèle classique (LinearExplainer, quasi instantané)."""
    import shap

    os.makedirs(save_dir, exist_ok=True)

    # on récupère le classifieur depuis le pipeline
    clf = pipeline
    if hasattr(pipeline, "named_steps"):
        # c'est un Pipeline sklearn
        clf = pipeline.named_steps.get("clf") or pipeline.named_steps.get("svm") or list(pipeline.named_steps.values())[-1]

    print("Calcul SHAP (LinearExplainer)...")

    # LinearExplainer attend la matrice d'entraînement en background
    explainer = shap.LinearExplainer(clf, X_train_vec)
    shap_values = explainer.shap_values(X_train_vec)

    # --- Plot 1 : feature importance globale ---
    # on prend la moyenne absolue des SHAP values par feature
    if isinstance(shap_values, list):
        # multiclass : liste de matrices (n_samples, n_features), une par classe
        mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    elif shap_values.ndim == 3:
        # multiclass : array 3D (n_samples, n_features, n_classes)
        mean_abs = np.abs(shap_values).mean(axis=(0, 2))
    else:
        mean_abs = np.abs(shap_values).mean(axis=0)

    # conversion si sparse
    if hasattr(mean_abs, "A1"):
        mean_abs = mean_abs.A1

    mean_abs = np.asarray(mean_abs).flatten()
    # sécurité : on vérifie que ça matche les features
    n_features = len(feature_names)
    if len(mean_abs) != n_features:
        print(f"  ⚠ SHAP shape mismatch: {len(mean_abs)} vs {n_features} features, on reshape")
        mean_abs = mean_abs[:n_features]

    # top 30 features
    top_idx = np.argsort(mean_abs)[-30:]
    top_features = [feature_names[i] for i in top_idx]
    top_values = mean_abs[top_idx]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(top_features)), top_values, color="#1f77b4")
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top 30 features  - SHAP (modèle classique)")
    plt.tight_layout()

    path = os.path.join(save_dir, "shap_classical.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")

    # --- Plot 2 : feature importance par classe ---
    # on convertit en liste si c'est un array 3D
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        sv_list = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
    elif isinstance(shap_values, list):
        sv_list = shap_values
    else:
        sv_list = None

    if sv_list and len(sv_list) >= 2:
        _plot_shap_per_class(sv_list, feature_names, save_dir)

    return shap_values


def _plot_shap_per_class(shap_values, feature_names, save_dir):
    class_names = ["positive", "negative", "neutral"]
    n_classes = min(len(shap_values), len(class_names))

    fig, axes = plt.subplots(1, n_classes, figsize=(6 * n_classes, 8))
    if n_classes == 1:
        axes = [axes]

    for i in range(n_classes):
        sv = shap_values[i]
        if hasattr(sv, "A"):
            sv = sv.A
        sv = np.asarray(sv)
        mean_vals = sv.mean(axis=0).flatten()

        # top 15 les plus positifs et négatifs
        top_pos = np.argsort(mean_vals)[-15:]
        top_neg = np.argsort(mean_vals)[:15]
        top_idx = np.concatenate([top_neg, top_pos])

        features = [feature_names[j] for j in top_idx]
        values = [mean_vals[j] for j in top_idx]
        colors = ["#d32f2f" if v < 0 else "#388e3c" for v in values]

        axes[i].barh(range(len(features)), values, color=colors)
        axes[i].set_yticks(range(len(features)))
        axes[i].set_yticklabels(features, fontsize=8)
        axes[i].set_title(f"Classe : {class_names[i]}")
        axes[i].axvline(x=0, color="black", linewidth=0.5)

    plt.suptitle("SHAP values par classe  - Top features", fontsize=14)
    plt.tight_layout()

    path = os.path.join(save_dir, "shap_per_class.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")


def lime_explain(predict_fn, texts, class_names=None, num_features=10,
                 save_dir="results/explanations/lime_examples"):
    """Génère des explications LIME pour une liste de textes."""
    from lime.lime_text import LimeTextExplainer

    os.makedirs(save_dir, exist_ok=True)

    if class_names is None:
        class_names = ["positive", "negative", "neutral"]

    explainer = LimeTextExplainer(class_names=class_names, random_state=42)
    explanations = []

    for i, text in enumerate(texts):
        print(f"  LIME exemple {i+1}/{len(texts)} : \"{text[:60]}...\"")
        try:
            exp = explainer.explain_instance(
                text, predict_fn,
                num_features=num_features,
                num_samples=2000  # compromis vitesse/qualité
            )
            explanations.append(exp)

            # sauvegarde du plot
            fig = exp.as_pyplot_figure()
            fig.set_size_inches(10, 6)
            plt.title(f"LIME  - \"{text[:50]}...\"", fontsize=10)
            plt.tight_layout()

            path = os.path.join(save_dir, f"lime_example_{i+1}.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()

            # sauvegarde HTML aussi (utile pour le dashboard)
            html_path = os.path.join(save_dir, f"lime_example_{i+1}.html")
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(exp.as_html())

        except Exception as e:
            print(f"    Erreur LIME : {e}")
            explanations.append(None)

    print(f"  {len([e for e in explanations if e])} explications générées")
    return explanations


def lime_compare_models(predict_fns, model_names, texts, text_labels,
                         class_names=None,
                         save_dir="results/explanations/lime_comparison"):
    """Compare les explications LIME entre modèles sur les mêmes textes."""
    from lime.lime_text import LimeTextExplainer

    os.makedirs(save_dir, exist_ok=True)

    if class_names is None:
        class_names = ["positive", "negative", "neutral"]

    explainer = LimeTextExplainer(class_names=class_names, random_state=42)
    results = []

    for t_idx, text in enumerate(texts):
        true_label = text_labels[t_idx] if t_idx < len(text_labels) else "?"
        print(f"\nExemple {t_idx+1} (vrai: {true_label}) : \"{text[:60]}...\"")

        fig, axes = plt.subplots(1, len(model_names), figsize=(7 * len(model_names), 6))
        if len(model_names) == 1:
            axes = [axes]

        for m_idx, (pred_fn, model_name) in enumerate(zip(predict_fns, model_names)):
            try:
                exp = explainer.explain_instance(text, pred_fn,
                                                  num_features=8, num_samples=2000)

                # on récupère les features et leurs poids
                # on prend la classe prédite
                probas = pred_fn([text])[0]
                pred_class = class_names[np.argmax(probas)]
                pred_conf = max(probas)

                features = exp.as_list()
                words = [f[0] for f in features]
                weights = [f[1] for f in features]
                colors = ["#d32f2f" if w < 0 else "#388e3c" for w in weights]

                axes[m_idx].barh(range(len(words)), weights, color=colors)
                axes[m_idx].set_yticks(range(len(words)))
                axes[m_idx].set_yticklabels(words, fontsize=9)
                axes[m_idx].axvline(x=0, color="black", linewidth=0.5)

                status = "✓" if pred_class == true_label else "✗"
                axes[m_idx].set_title(
                    f"{model_name} → {pred_class} ({pred_conf:.2f}) {status}",
                    fontsize=11
                )

                results.append({
                    "text": text, "true_label": true_label,
                    "model": model_name, "predicted": pred_class,
                    "confidence": round(pred_conf, 3),
                    "top_positive_word": words[0] if weights[0] > 0 else "",
                    "top_negative_word": words[0] if weights[0] < 0 else "",
                })

            except Exception as e:
                print(f"    Erreur LIME {model_name} : {e}")
                axes[m_idx].set_title(f"{model_name}  - erreur")

        plt.suptitle(f"Vrai label : {true_label}  - \"{text[:70]}...\"", fontsize=12)
        plt.tight_layout()
        path = os.path.join(save_dir, f"comparison_{t_idx+1}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  → {path}")

    # export CSV des résultats
    if results:
        res_df = pd.DataFrame(results)
        res_df.to_csv(os.path.join(save_dir, "lime_comparison.csv"), index=False)

    return results


# à faire: ajouter l'analyse des attention weights de CamemBERT si on a le temps


def plot_feature_importance_comparison(feature_importances, model_names,
                                        top_n=20, save_path="results/explanations/feature_importance.png"):
    """Compare l'importance des features entre modèles."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # on récupère l'union des top features
    all_features = set()
    for model, importances in feature_importances.items():
        sorted_feats = sorted(importances.items(), key=lambda x: abs(x[1]), reverse=True)
        all_features.update([f[0] for f in sorted_feats[:top_n]])

    features = sorted(all_features)

    fig, ax = plt.subplots(figsize=(12, max(8, len(features) * 0.3)))
    x = np.arange(len(features))
    width = 0.8 / len(model_names)

    for i, model in enumerate(model_names):
        importances = feature_importances.get(model, {})
        vals = [importances.get(f, 0) for f in features]
        ax.barh(x + i * width, vals, width, label=model)

    ax.set_yticks(x + width * (len(model_names) - 1) / 2)
    ax.set_yticklabels(features, fontsize=8)
    ax.set_xlabel("Importance")
    ax.set_title("Comparaison de l'importance des features entre modèles")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {save_path}")
