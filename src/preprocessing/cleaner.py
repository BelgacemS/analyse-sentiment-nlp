"""Nettoyage des textes bruts."""

import re
import html


# mapping emojis → texte (les plus courants)
EMOJI_MAP = {
    "😀": " content ", "😃": " content ", "😄": " content ", "😁": " content ",
    "😂": " mort de rire ", "🤣": " mort de rire ",
    "😍": " adore ", "🥰": " adore ", "❤️": " coeur ", "❤": " coeur ",
    "💕": " coeur ", "💖": " coeur ", "💗": " coeur ",
    "😢": " triste ", "😭": " pleure ", "😞": " déçu ", "😔": " triste ",
    "😡": " colère ", "🤬": " colère ", "😠": " énervé ",
    "👍": " bien ", "👎": " nul ", "🙄": " blasé ",
    "😊": " sourire ", "🙂": " sourire ", "😉": " clin d'oeil ",
    "🤔": " perplexe ", "😐": " neutre ", "😑": " blasé ",
    "🔥": " feu ", "💩": " nul ", "🎉": " super ", "✨": " super ",
    "👏": " bravo ", "🤮": " dégoûtant ", "😱": " choqué ",
    "⭐": " étoile ", "🌟": " étoile ",
}


def clean_html(text):
    # on décode les entités HTML (&amp; → &, etc.)
    text = html.unescape(text)
    # on vire les balises
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def clean_urls(text):
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)
    return text


def clean_mentions_hashtags(text):
    text = re.sub(r"@\w+", " ", text)
    # on garde le texte du hashtag, juste on enlève le #
    text = re.sub(r"#(\w+)", r" \1 ", text)
    return text


def normalize_emojis(text):
    for emoji, replacement in EMOJI_MAP.items():
        text = text.replace(emoji, replacement)
    # on vire les emojis restants qu'on a pas mappés
    # regex qui matche les caractères emoji Unicode
    text = re.sub(
        r"[\U0001F600-\U0001F64F"  # emoticons
        r"\U0001F300-\U0001F5FF"   # symboles & pictographes
        r"\U0001F680-\U0001F6FF"   # transport & map
        r"\U0001F1E0-\U0001F1FF"   # drapeaux
        r"\U00002702-\U000027B0"   # dingbats
        r"\U0001F900-\U0001F9FF"   # supplemental symbols
        r"\U00002600-\U000026FF"   # misc symbols
        r"]+", " ", text
    )
    return text


def normalize_punctuation(text):
    # "!!!!!!" → "!"
    text = re.sub(r"!{2,}", "!", text)
    # "??????" → "?"
    text = re.sub(r"\?{2,}", "?", text)
    # "......" → "..."
    text = re.sub(r"\.{3,}", "...", text)
    # espaces avant ponctuation (erreur courante)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return text


def normalize_whitespace(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_text(text):
    """Nettoie un texte (HTML, URLs, emojis, ponctuation, espaces)."""
    if not isinstance(text, str):
        return ""

    text = clean_html(text)
    text = clean_urls(text)
    text = clean_mentions_hashtags(text)
    text = normalize_emojis(text)
    text = normalize_punctuation(text)
    text = normalize_whitespace(text)

    # on met en minuscules
    # note: pour CamemBERT c'est case-sensitive mais le tokenizer gère
    # pour les approches lexicales/TF-IDF c'est mieux en lowercase
    text = text.lower()

    return text


def clean_dataframe(df):
    """Nettoie tous les textes d'un DataFrame."""
    print(f"Nettoyage de {len(df)} textes...")

    # on applique le nettoyage
    df = df.copy()
    df["text"] = df["text"].apply(clean_text)

    nb_avant = len(df)

    # on vire les textes vides ou trop courts (< 10 caractères)
    df = df[df["text"].str.len() >= 10]

    # on vire les textes trop longs (> 1000 caractères)
    # les avis allocine sont souvent longs, 500 c'est trop restrictif
    df = df[df["text"].str.len() <= 1000]

    # on vire les doublons
    df = df.drop_duplicates(subset=["text"])

    nb_apres = len(df)
    print(f"Nettoyage terminé : {nb_avant} → {nb_apres} textes ({nb_avant - nb_apres} supprimés)")

    return df.reset_index(drop=True)


# à faire: ajouter une option pour garder la casse originale (utile pour CamemBERT)
