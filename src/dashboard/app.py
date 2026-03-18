"""Dashboard Streamlit  - exploration des résultats."""

import streamlit as st
import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# -- Config de la page --
st.set_page_config(
    page_title="Analyse de Sentiment  - Dashboard",
    page_icon="",
    layout="wide",
)

# -- Chemins --
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "all_predictions.csv"
RESULTS_PATH = PROJECT_ROOT / "results"
EXPLANATIONS_PATH = RESULTS_PATH / "explanations"

MODELS = ["lexical", "classical", "deep"]
MODEL_NAMES = {"lexical": "Lexical", "classical": "Classique", "deep": "Deep (CamemBERT)"}
LABEL_COLORS = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#f39c12"}


# chargement des données

@st.cache_data
def load_data(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    # on remplit les catégories vides
    df["category"] = df["category"].fillna("").astype(str)
    df["difficulty"] = df["difficulty"].fillna("unknown").astype(str)
    df["source"] = df["source"].fillna("unknown").astype(str)
    # colonnes de correction (vrai/faux par modèle)
    for m in MODELS:
        col_pred = f"pred_{m}"
        col_conf = f"conf_{m}"
        if col_pred in df.columns:
            df[f"correct_{m}"] = df[col_pred] == df["label"]
        if col_conf in df.columns:
            df[col_conf] = pd.to_numeric(df[col_conf], errors="coerce").fillna(0.0)
    return df


@st.cache_data
def generate_demo_data():
    # données fictives pour tester le dashboard sans avoir lancé le pipeline
    np.random.seed(42)
    n = 200

    textes_pos_easy = [
        "Excellent film, j'ai adoré du début à la fin !",
        "Super produit, livraison rapide, je recommande.",
        "Très bon restaurant, le service est impeccable.",
        "Film magnifique, les acteurs sont incroyables.",
        "Produit de qualité, exactement ce que je cherchais.",
    ]
    textes_neg_easy = [
        "Nul, une perte de temps totale.",
        "Produit cassé à la réception, très déçu.",
        "Le pire film que j'ai vu cette année.",
        "Service client inexistant, honteux.",
        "Qualité lamentable pour le prix.",
    ]
    textes_pos_hard = [
        "Pas mal du tout, agréablement surpris.",
        "Je m'attendais à pire, finalement c'est bien.",
        "C'est pas terrible... non je rigole, c'est génial !",
    ]
    textes_neg_hard = [
        "Quelle surprise, encore un retard de livraison...",
        "Bravo, 3 semaines pour recevoir un colis. Formidable.",
        "Super service, j'adore attendre 2h au téléphone.",
        "Comme c'est original, un produit qui casse au bout d'une semaine.",
        "Pas mal si on aime perdre son argent.",
    ]

    rows = []
    for i in range(n):
        if i < 60:
            txt = np.random.choice(textes_pos_easy)
            label = "positive"
            diff = "easy"
            cat = ""
        elif i < 120:
            txt = np.random.choice(textes_neg_easy)
            label = "negative"
            diff = "easy"
            cat = ""
        elif i < 150:
            txt = np.random.choice(textes_pos_hard)
            label = "positive"
            diff = "hard"
            cat = np.random.choice(["negation", ""])
        else:
            txt = np.random.choice(textes_neg_hard)
            label = "negative"
            diff = "hard"
            cat = np.random.choice(["irony", "sarcasm", "negation", "slang"])

        source = np.random.choice(["allocine", "amazon"], p=[0.6, 0.4])

        # on simule les prédictions avec des taux d'erreur réalistes
        preds = {}
        for m in MODELS:
            if diff == "easy":
                err_rate = {"lexical": 0.15, "classical": 0.08, "deep": 0.05}[m]
            else:
                err_rate = {"lexical": 0.45, "classical": 0.30, "deep": 0.20}[m]

            if np.random.random() < err_rate:
                wrong = "negative" if label == "positive" else "positive"
                preds[f"pred_{m}"] = wrong
                preds[f"conf_{m}"] = round(np.random.uniform(0.35, 0.65), 3)
            else:
                preds[f"pred_{m}"] = label
                preds[f"conf_{m}"] = round(np.random.uniform(0.65, 0.98), 3)

        rows.append({
            "text": txt + f" (ex. {i+1})",
            "label": label,
            "difficulty": diff,
            "category": cat,
            "source": source,
            **preds,
        })

    df = pd.DataFrame(rows)
    # même post-traitement que load_data
    df["category"] = df["category"].fillna("").astype(str)
    for m in MODELS:
        df[f"correct_{m}"] = df[f"pred_{m}"] == df["label"]
    return df


# métriques

def compute_model_metrics(df, model_name):
    col = f"pred_{model_name}"
    if col not in df.columns:
        return None
    y_true = df["label"]
    y_pred = df[col]
    labels = sorted(df["label"].unique())
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    f1_per_class = {}
    for lab in labels:
        mask_true = (y_true == lab)
        mask_pred = (y_pred == lab)
        # F1 binaire pour cette classe
        tp = ((y_true == lab) & (y_pred == lab)).sum()
        fp = ((y_true != lab) & (y_pred == lab)).sum()
        fn = ((y_true == lab) & (y_pred != lab)).sum()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_per_class[lab] = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    return {"accuracy": acc, "f1_macro": f1_macro, "f1_per_class": f1_per_class}


# vue d'ensemble

def section_overview(df):
    st.header("Vue d'ensemble")

    # -- Métriques globales dans un tableau --
    st.subheader("Métriques globales")
    labels = sorted(df["label"].unique())
    metrics_rows = []
    for m in MODELS:
        res = compute_model_metrics(df, m)
        if res is None:
            continue
        row = {
            "Modèle": MODEL_NAMES[m],
            "Accuracy": f"{res['accuracy']:.3f}",
            "F1 Macro": f"{res['f1_macro']:.3f}",
        }
        for lab in labels:
            row[f"F1 {lab}"] = f"{res['f1_per_class'].get(lab, 0):.3f}"
        metrics_rows.append(row)

    if metrics_rows:
        st.dataframe(pd.DataFrame(metrics_rows), use_container_width=True, hide_index=True)

    # -- Métriques par difficulté --
    st.subheader("Métriques par difficulté")
    difficulties = sorted(df["difficulty"].unique())
    diff_rows = []
    for diff in difficulties:
        sub = df[df["difficulty"] == diff]
        for m in MODELS:
            res = compute_model_metrics(sub, m)
            if res is None:
                continue
            diff_rows.append({
                "Difficulté": diff,
                "Modèle": MODEL_NAMES[m],
                "Accuracy": f"{res['accuracy']:.3f}",
                "F1 Macro": f"{res['f1_macro']:.3f}",
            })
    if diff_rows:
        st.dataframe(pd.DataFrame(diff_rows), use_container_width=True, hide_index=True)

    # -- Barplots comparatifs --
    st.subheader("Comparaison des modèles")
    import matplotlib.pyplot as plt

    col1, col2 = st.columns(2)

    # barplot accuracy
    with col1:
        fig, ax = plt.subplots(figsize=(5, 4))
        accs = []
        names = []
        for m in MODELS:
            res = compute_model_metrics(df, m)
            if res:
                accs.append(res["accuracy"])
                names.append(MODEL_NAMES[m])
        bars = ax.bar(names, accs, color=["#3498db", "#e67e22", "#9b59b6"])
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy par modèle")
        ax.set_ylim(0, 1)
        # on affiche la valeur au-dessus de chaque barre
        for bar, val in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{val:.3f}", ha="center", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)

    # barplot F1 macro
    with col2:
        fig, ax = plt.subplots(figsize=(5, 4))
        f1s = []
        names = []
        for m in MODELS:
            res = compute_model_metrics(df, m)
            if res:
                f1s.append(res["f1_macro"])
                names.append(MODEL_NAMES[m])
        bars = ax.bar(names, f1s, color=["#3498db", "#e67e22", "#9b59b6"])
        ax.set_ylabel("F1 Macro")
        ax.set_title("F1 Macro par modèle")
        ax.set_ylim(0, 1)
        for bar, val in zip(bars, f1s):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{val:.3f}", ha="center", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)

    # à faire: ajouter un barplot easy vs hard ici aussi
    # -- Distribution des labels --
    st.subheader("Distribution des labels (test set)")
    fig, ax = plt.subplots(figsize=(4, 4))
    label_counts = df["label"].value_counts()
    colors = [LABEL_COLORS.get(l, "#95a5a6") for l in label_counts.index]
    ax.pie(label_counts.values, labels=label_counts.index, colors=colors,
           autopct="%1.1f%%", startangle=90)
    ax.set_title("Répartition des labels")
    st.pyplot(fig)


# explorateur d'exemples

def section_explorer(df):
    st.header("Explorateur d'exemples")

    # -- Filtres dans la sidebar --
    st.sidebar.markdown("---")
    st.sidebar.subheader("Filtres")

    # filtre difficulté
    diff_options = ["tous"] + sorted(df["difficulty"].unique().tolist())
    sel_diff = st.sidebar.selectbox("Difficulté", diff_options)

    # filtre catégorie
    cats = df["category"].unique().tolist()
    cats = [c for c in cats if c != ""]
    cat_options = ["tous"] + sorted(cats)
    sel_cat = st.sidebar.selectbox("Catégorie", cat_options)

    # filtre source
    src_options = ["tous"] + sorted(df["source"].unique().tolist())
    sel_src = st.sidebar.selectbox("Source", src_options)

    # filtre résultat
    result_options = [
        "tous",
        "au moins un modèle se trompe",
        "tous les modèles se trompent",
        "seul le deep a bon",
    ]
    sel_result = st.sidebar.selectbox("Résultat", result_options)

    # -- Application des filtres --
    filtered = df.copy()
    if sel_diff != "tous":
        filtered = filtered[filtered["difficulty"] == sel_diff]
    if sel_cat != "tous":
        filtered = filtered[filtered["category"] == sel_cat]
    if sel_src != "tous":
        filtered = filtered[filtered["source"] == sel_src]

    # filtre sur les résultats
    if sel_result == "au moins un modèle se trompe":
        mask = False
        for m in MODELS:
            col = f"correct_{m}"
            if col in filtered.columns:
                mask = mask | (~filtered[col])
        filtered = filtered[mask]
    elif sel_result == "tous les modèles se trompent":
        mask = True
        for m in MODELS:
            col = f"correct_{m}"
            if col in filtered.columns:
                mask = mask & (~filtered[col])
        filtered = filtered[mask]
    elif sel_result == "seul le deep a bon":
        if "correct_deep" in filtered.columns:
            mask = filtered["correct_deep"]
            for m in ["lexical", "classical"]:
                col = f"correct_{m}"
                if col in filtered.columns:
                    mask = mask & (~filtered[col])
            filtered = filtered[mask]

    filtered = filtered.reset_index(drop=True)
    st.write(f"**{len(filtered)}** exemples après filtrage")

    if len(filtered) == 0:
        st.warning("Aucun exemple ne correspond aux filtres sélectionnés.")
        return

    # -- Tableau --
    # on prépare un df d'affichage plus lisible
    display_cols = ["text", "label", "difficulty", "category", "source"]
    for m in MODELS:
        display_cols.append(f"pred_{m}")
        display_cols.append(f"correct_{m}")
    display_cols = [c for c in display_cols if c in filtered.columns]
    st.dataframe(
        filtered[display_cols],
        use_container_width=True,
        height=300,
    )

    # -- Navigation et sélection --
    st.markdown("---")
    st.subheader("Détail d'un exemple")

    # navigation prev/next
    if "example_idx" not in st.session_state:
        st.session_state.example_idx = 0

    # on clamp l'index
    max_idx = len(filtered) - 1
    if st.session_state.example_idx > max_idx:
        st.session_state.example_idx = max_idx

    col1, col2, col3 = st.columns([1, 3, 1])
    with col1:
        if st.button("< Précédent"):
            st.session_state.example_idx = max(0, st.session_state.example_idx - 1)
    with col3:
        if st.button("Suivant >"):
            st.session_state.example_idx = min(max_idx, st.session_state.example_idx + 1)
    with col2:
        idx = st.number_input(
            "Index de l'exemple",
            min_value=0,
            max_value=max_idx,
            value=st.session_state.example_idx,
            step=1,
            key="idx_input",
        )
        st.session_state.example_idx = idx

    row = filtered.iloc[st.session_state.example_idx]

    # -- Panneau de détail --
    # texte complet
    st.markdown(f"### \"{row['text']}\"")

    # vrai label avec couleur
    label_color = LABEL_COLORS.get(row["label"], "#95a5a6")
    st.markdown(
        f"**Label réel** : <span style='background-color:{label_color}; color:white; "
        f"padding:4px 12px; border-radius:12px; font-weight:bold;'>{row['label']}</span>"
        f"&emsp; **Difficulté** : {row['difficulty']}"
        f"&emsp; **Catégorie** : {row['category'] if row['category'] else ' -'}"
        f"&emsp; **Source** : {row['source']}",
        unsafe_allow_html=True,
    )

    st.markdown("")

    # prédictions des 3 modèles côte à côte
    cols = st.columns(3)
    for i, m in enumerate(MODELS):
        col_pred = f"pred_{m}"
        col_conf = f"conf_{m}"
        col_correct = f"correct_{m}"
        with cols[i]:
            st.markdown(f"**{MODEL_NAMES[m]}**")
            if col_pred in row.index:
                pred = row[col_pred]
                conf = row.get(col_conf, 0)
                correct = row.get(col_correct, False)
                icon = "✅" if correct else "❌"
                pred_color = LABEL_COLORS.get(pred, "#95a5a6")

                st.markdown(
                    f"{icon} Prédit : <span style='color:{pred_color}; font-weight:bold;'>"
                    f"{pred}</span>",
                    unsafe_allow_html=True,
                )
                st.progress(float(conf))
                st.caption(f"Confiance : {conf:.1%}")
            else:
                st.write("Pas de prédiction")


# analyse des erreurs

def section_error_analysis(df):
    st.header("Analyse des erreurs")
    import matplotlib.pyplot as plt

    # -- Erreurs communes : tous les modèles se trompent --
    st.subheader("Exemples où TOUS les modèles se trompent")
    mask_all_wrong = True
    for m in MODELS:
        col = f"correct_{m}"
        if col in df.columns:
            mask_all_wrong = mask_all_wrong & (~df[col])
    all_wrong = df[mask_all_wrong]
    st.write(f"**{len(all_wrong)}** exemples ({len(all_wrong)/len(df)*100:.1f}% du test set)")

    if len(all_wrong) > 0:
        display = all_wrong[["text", "label", "difficulty", "category"]].head(20)
        st.dataframe(display, use_container_width=True, hide_index=True)

    # -- Erreurs spécifiques : un seul modèle a raison --
    st.subheader("Exemples où UN SEUL modèle a raison")
    for m in MODELS:
        col_correct = f"correct_{m}"
        if col_correct not in df.columns:
            continue
        # ce modèle a raison, les autres ont tort
        mask = df[col_correct].copy()
        for other in MODELS:
            if other != m:
                other_col = f"correct_{other}"
                if other_col in df.columns:
                    mask = mask & (~df[other_col])
        only_this = df[mask]
        with st.expander(f"{MODEL_NAMES[m]} seul correct  - {len(only_this)} exemples"):
            if len(only_this) > 0:
                st.dataframe(
                    only_this[["text", "label", "difficulty", "category"]].head(15),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.write("Aucun exemple.")

    # -- Taux d'erreur par catégorie et par modèle --
    st.subheader("Taux d'erreur par catégorie")

    # on garde seulement les exemples avec une catégorie non vide
    df_cat = df[df["category"] != ""].copy()
    if len(df_cat) == 0:
        st.info("Pas d'exemples avec une catégorie assignée.")
        return

    categories = sorted(df_cat["category"].unique())
    err_data = {m: [] for m in MODELS}
    for cat in categories:
        sub = df_cat[df_cat["category"] == cat]
        for m in MODELS:
            col = f"correct_{m}"
            if col in sub.columns:
                err_rate = 1 - sub[col].mean()
                err_data[m].append(err_rate)
            else:
                err_data[m].append(0)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(categories))
    width = 0.25
    colors = ["#3498db", "#e67e22", "#9b59b6"]
    for i, m in enumerate(MODELS):
        bars = ax.bar(x + i * width, err_data[m], width, label=MODEL_NAMES[m], color=colors[i])
    ax.set_xlabel("Catégorie")
    ax.set_ylabel("Taux d'erreur")
    ax.set_title("Taux d'erreur par catégorie et par modèle")
    ax.set_xticks(x + width)
    ax.set_xticklabels(categories, rotation=30, ha="right")
    ax.legend()
    ax.set_ylim(0, 1)
    plt.tight_layout()
    st.pyplot(fig)

    # -- Taux d'erreur easy vs hard --
    st.subheader("Taux d'erreur : easy vs hard")
    fig, ax = plt.subplots(figsize=(6, 4))
    diffs = ["easy", "hard"]
    for i, m in enumerate(MODELS):
        rates = []
        for d in diffs:
            sub = df[df["difficulty"] == d]
            col = f"correct_{m}"
            if col in sub.columns and len(sub) > 0:
                rates.append(1 - sub[col].mean())
            else:
                rates.append(0)
        ax.bar(np.arange(len(diffs)) + i * 0.25, rates, 0.25,
               label=MODEL_NAMES[m], color=colors[i])
    ax.set_xticks(np.arange(len(diffs)) + 0.25)
    ax.set_xticklabels(diffs)
    ax.set_ylabel("Taux d'erreur")
    ax.set_title("Taux d'erreur par difficulté")
    ax.legend()
    ax.set_ylim(0, 1)
    plt.tight_layout()
    st.pyplot(fig)


# explicabilité (optionnel)

def section_explainability(df):
    st.header("Explicabilité")

    # on vérifie si le dossier explanations existe et contient des fichiers
    if not EXPLANATIONS_PATH.exists():
        st.info("Pas de résultats d'explicabilité disponibles. "
                "Lance `scripts/run_explain.py` pour les générer.")
        return

    files = list(EXPLANATIONS_PATH.glob("*.png")) + list(EXPLANATIONS_PATH.glob("*.html"))
    if not files:
        st.info("Le dossier results/explanations/ est vide. "
                "Lance `scripts/run_explain.py` pour générer les explications.")
        return

    # -- Affichage des plots globaux --
    st.subheader("Visualisations globales")
    png_files = sorted(EXPLANATIONS_PATH.glob("*.png"))
    for f in png_files:
        st.image(str(f), caption=f.stem, use_container_width=True)

    # -- Explications LIME par exemple --
    lime_dir = EXPLANATIONS_PATH / "lime_examples"
    if lime_dir.exists():
        lime_files = sorted(lime_dir.glob("*.html"))
        if lime_files:
            st.subheader("Explications LIME par exemple")
            sel = st.selectbox(
                "Choisir un exemple",
                [f.stem for f in lime_files],
            )
            sel_file = lime_dir / f"{sel}.html"
            if sel_file.exists():
                html_content = sel_file.read_text(encoding="utf-8")
                st.components.v1.html(html_content, height=400, scrolling=True)


# main

def main():
    st.title("Analyse de Sentiment  - Dashboard")
    st.caption("Projet M1/M2  - Comparaison lexical / classique / deep learning")

    # -- Chargement des données --
    df = load_data(DATA_PATH)
    if df is None:
        st.warning(
            f"Fichier `{DATA_PATH}` introuvable. "
            "Utilisation de données de démonstration."
        )
        df = generate_demo_data()
        st.info(f"Mode démo : {len(df)} exemples générés automatiquement.")

    # -- Navigation par onglets --
    tabs = st.tabs([
        "Vue d'ensemble",
        "Explorateur d'exemples",
        "Analyse des erreurs",
        "Explicabilité",
    ])

    with tabs[0]:
        section_overview(df)

    with tabs[1]:
        section_explorer(df)

    with tabs[2]:
        section_error_analysis(df)

    with tabs[3]:
        section_explainability(df)


if __name__ == "__main__":
    main()
