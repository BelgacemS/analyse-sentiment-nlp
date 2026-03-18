"""Construction du corpus contrasté facile/difficile.

On classe les textes en easy/hard selon des heuristiques linguistiques
(marqueurs d'ironie, sarcasme, négation, argot) puis on fait le split.
"""

import re
import pandas as pd
from sklearn.model_selection import train_test_split


# === Marqueurs linguistiques ===
# basés sur la littérature (SemEval 2018, travaux FR sur l'ironie)

# Marqueurs d'ironie  - contraste de polarité (Van Hee: "verbal irony by polarity contrast")
# L'auteur dit quelque chose de positif mais pense le contraire (ou inversement)
IRONY_MARKERS = [
    # expressions ironiques classiques en français
    "quelle surprise", "quelle chance", "quelle joie",
    "quel plaisir", "quel bonheur", "quel dommage",
    "comme c'est", "c'est tellement",
    "merci pour", "merci de",  # "merci pour ce service lamentable"
    "chapeau", "félicitations",
    "on aime", "on adore",
    "j'adore quand", "j'aime quand",
    "super expérience", "belle expérience",
    # marqueurs modaux utilisés ironiquement
    "bien sûr", "évidemment", "naturellement",
    "bien entendu", "comme par hasard",
    "sans surprise", "comme d'habitude",
    "encore une fois", "décidément",
    # marqueurs de concession/contraste (sentiment ambigu)
    "mais bon", "mais quand même", "malgré tout",
    "certes", "en revanche", "par contre",
    "cela dit", "ceci dit", "reste que",
    "dommage que", "c'est dommage",
    "aurait pu", "aurait dû", "on s'attendait",
    "on espérait", "on aurait aimé",
]

# Marqueurs de sarcasme  - exagération, hyperbole
# (plus agressif que l'ironie, souvent avec ponctuation forte)
SARCASM_MARKERS = [
    "bravo", "vraiment bravo",
    "c'est malin", "c'est du propre", "c'est du joli",
    "quel génie", "quelle idée de génie",
    "merveilleux", "fabuleux",
    "trop fort", "trop bien",
    "le top", "au top",
    "rien à dire", "sans commentaire",
    "je recommande", "à fuir",
    "du grand art",
]

# Marqueurs de négation complexe
# Cas classiques en français où la négation modifie le sens de façon subtile
NEGATION_PATTERNS = [
    # "pas mal" = positif, "pas terrible" = négatif
    # ces expressions idiomatiques piègent les modèles
    r"\bpas mal\b", r"\bpas terrible\b", r"\bpas ouf\b",
    r"\bpas top\b", r"\bpas génial\b", r"\bpas dingue\b",
    r"\bpas fou\b", r"\bpas incroyable\b",
    r"\bpas dégueu\b", r"\bpas dég\b",
    r"\bpas vraiment\b", r"\bpas franchement\b",
    r"\bpas convaincu\b", r"\bpas convaincant\b",
    # doubles négations
    r"\bpas impossible\b", r"\bpas inutile\b",
    r"\bpas sans\b", r"\bn'est pas sans\b",
    r"\bne manque pas de\b",
    r"\bpas inintéressant\b", r"\bpas désagréable\b",
    # négation + intensifieurs
    r"\bjamais vu\b", r"\bjamais aussi\b",
    r"\bplus jamais\b",
    # litotes et négation partielle
    r"\bpas le pire\b", r"\bpas le meilleur\b",
    r"\bpas le plus\b",
    r"\bni .+ ni\b",  # "ni bon ni mauvais"
    r"\bne .+ guère\b",  # "ne surprend guère"
    r"\bne .+ plus\b",  # "ne surprend plus"
    r"\bne .+ que\b",  # restriction: "ne fait que"
]

# Marqueurs d'argot/informel  - registre relâché qui peut perturber
SLANG_MARKERS = [
    # abréviations courantes
    "mdr", "ptdr", "lol", "omg", "wtf", "tkt",
    "jsp", "jpense", "jsais", "chui",
    "c nul", "c bien", "c cool", "c pas",
    "g pas", "g rien",
    # verlan et argot
    "ouf", "chanmé", "relou", "chelou",
    "vénère", "dar", "grave",
    "la dalle", "c'est chaud",
    "ça pue", "ça craint", "ça gère",
    "trop la honte", "la honte",
    # interjections informelles
    "bref", "genre", "en mode",
    "ah bah", "bah oui", "bah non",
]

# mots très positifs (pour détecter le contraste avec une note basse)
POSITIVE_WORDS = [
    "excellent", "parfait", "génial", "super", "fantastique",
    "incroyable", "magnifique", "merveilleux", "formidable",
    "top", "adore", "aime", "bravo", "recommande",
    "impeccable", "nickel", "au top", "5 étoiles",
]

# mots très négatifs (pour détecter le contraste avec une note haute)
NEGATIVE_WORDS = [
    "nul", "horrible", "catastrophe", "horreur", "désastre",
    "lamentable", "pitoyable", "inadmissible", "scandaleux",
    "arnaque", "escroquerie", "honte", "dégueulasse",
    "pourri", "minable", "affreux", "atroce",
]


def rating_to_label(rating, source=""):
    """Convertit un rating en label sentiment (1-2 neg, 3 neu, 4-5 pos)."""
    if rating <= 2:
        return "negative"
    elif rating == 3:
        return "neutral"
    else:
        return "positive"


def has_irony_markers(text):
    text_lower = text.lower()
    for marker in IRONY_MARKERS:
        if marker in text_lower:
            return True
    return False


def has_sarcasm_markers(text):
    text_lower = text.lower()
    for marker in SARCASM_MARKERS:
        if marker in text_lower:
            return True
    return False


def has_negation_patterns(text):
    text_lower = text.lower()
    for pattern in NEGATION_PATTERNS:
        if re.search(pattern, text_lower):
            return True
    return False


def has_slang(text):
    text_lower = text.lower()
    # faut au moins 2 marqueurs pour que ça compte comme du slang
    count = 0
    for marker in SLANG_MARKERS:
        if marker in text_lower:
            count += 1
    return count >= 2


def has_polarity_contrast(text, label):
    # ex: "Super service, livraison 3 semaines en retard" (note 1/5)
    text_lower = text.lower()

    if label == "negative":
        # texte négatif mais avec des mots très positifs → possible ironie
        # seuil à 1 car les avis allocine sont souvent explicites
        nb_pos = sum(1 for w in POSITIVE_WORDS if w in text_lower)
        return nb_pos >= 1

    elif label == "positive":
        # texte positif mais avec des mots très négatifs → sentiment mixte
        nb_neg = sum(1 for w in NEGATIVE_WORDS if w in text_lower)
        return nb_neg >= 1

    return False


def classify_difficulty(text, label):
    """Retourne (difficulty, category) pour un texte."""
    # on teste les catégories dans l'ordre
    if has_irony_markers(text):
        return "hard", "irony"

    if has_sarcasm_markers(text):
        return "hard", "sarcasm"

    if has_negation_patterns(text):
        return "hard", "negation"

    if has_slang(text):
        return "hard", "slang"

    # contraste de polarité (mots positifs dans un avis négatif, etc.)
    if has_polarity_contrast(text, label):
        return "hard", "irony"

    return "easy", ""


def build_corpus(df, target_size=4000):
    """Construit le corpus contrasté : labellise, classe easy/hard, split."""
    print("=== Construction du corpus ===")
    df = df.copy()

    # 1. labellisation à partir des ratings
    df["label"] = df.apply(
        lambda row: rating_to_label(row["rating"], row.get("source", "")),
        axis=1
    )
    print(f"Labels : {df['label'].value_counts().to_dict()}")

    # 2. classification facile/difficile (c'est un peu lent sur gros corpus)
    # print(f"DEBUG: {len(df)} textes à classifier")
    results = df.apply(
        lambda row: classify_difficulty(row["text"], row["label"]),
        axis=1
    )
    df["difficulty"] = [r[0] for r in results]
    df["category"] = [r[1] for r in results]

    nb_hard = len(df[df["difficulty"] == "hard"])
    pct_hard = nb_hard / len(df) * 100
    print(f"Difficulté : {nb_hard} hard ({pct_hard:.1f}%), {len(df) - nb_hard} easy")

    # 3. sous-échantillonnage si le corpus est trop gros
    if len(df) > target_size:
        print(f"Sous-échantillonnage : {len(df)} → {target_size}")
        # on garde tous les hard (ils sont précieux) et on sample les easy
        hard = df[df["difficulty"] == "hard"]
        easy = df[df["difficulty"] == "easy"]

        # on veut au moins 30% de hard dans le corpus final
        min_hard = int(target_size * 0.3)
        if len(hard) < min_hard:
            # pas assez de hard, on garde tout et on complète avec des easy
            nb_easy_needed = target_size - len(hard)
            easy = easy.sample(n=min(nb_easy_needed, len(easy)), random_state=42)
        else:
            # assez de hard, on sample les deux
            nb_hard_keep = min(len(hard), int(target_size * 0.35))
            nb_easy_keep = target_size - nb_hard_keep
            hard = hard.sample(n=nb_hard_keep, random_state=42)
            easy = easy.sample(n=min(nb_easy_keep, len(easy)), random_state=42)

        df = pd.concat([hard, easy], ignore_index=True)
        # on mélange
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # 4. split stratifié 70/10/20
    # on stratifie par label ET difficulty pour avoir une répartition équilibrée
    df["strat_col"] = df["label"] + "_" + df["difficulty"]

    # premier split : train+val (80%) vs test (20%)
    train_val, test = train_test_split(
        df, test_size=0.20, random_state=42,
        stratify=df["strat_col"]
    )

    # deuxième split : train (70/80 = 87.5%) vs val (10/80 = 12.5%)
    train, val = train_test_split(
        train_val, test_size=0.125, random_state=42,
        stratify=train_val["strat_col"]
    )

    # on assigne les splits
    df.loc[train.index, "split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"

    # on vire la colonne temporaire
    df = df.drop(columns=["strat_col"])

    # on s'assure que source est bien là
    if "source" not in df.columns:
        df["source"] = "unknown"

    # colonnes finales dans le bon ordre
    df = df[["text", "label", "difficulty", "category", "source", "split"]]

    # stats finales
    print(f"\n=== Corpus final : {len(df)} exemples ===")
    print(f"Labels : {df['label'].value_counts().to_dict()}")
    print(f"Difficulté : {df['difficulty'].value_counts().to_dict()}")
    print(f"Catégories hard : {df[df['difficulty'] == 'hard']['category'].value_counts().to_dict()}")
    print("Splits :")
    for split in ["train", "val", "test"]:
        n = len(df[df["split"] == split])
        print(f"  {split}: {n} ({n/len(df)*100:.0f}%)")

    return df


# à faire: affiner les seuils de détection d'ironie avec des métriques sur le val set
# à faire: ajouter des marqueurs d'ironie basés sur la ponctuation (guillemets, etc.)
