"""Génère des données factices pour tester le pipeline."""
import pandas as pd
import numpy as np
import os

np.random.seed(42)

# on définit les exemples du corpus de test
# mélange d'exemples faciles et difficiles, avec catégories
examples = [
    # --- FACILES POSITIFS ---
    ("Super film, j'ai adoré du début à la fin", "positive", "easy", "", "allocine"),
    ("Excellent produit, livraison rapide et emballage soigné", "positive", "easy", "", "amazon"),
    ("Un chef-d'œuvre absolu, à voir absolument", "positive", "easy", "", "allocine"),
    ("Très bon rapport qualité prix, je recommande", "positive", "easy", "", "amazon"),
    ("Film magnifique avec des acteurs incroyables", "positive", "easy", "", "allocine"),
    ("Parfait, exactement ce que je cherchais", "positive", "easy", "", "amazon"),
    ("J'ai passé un excellent moment, merci", "positive", "easy", "", "allocine"),
    ("Produit conforme à la description, très satisfait", "positive", "easy", "", "amazon"),
    ("Une histoire touchante et bien racontée", "positive", "easy", "", "allocine"),
    ("Service client au top, problème résolu en 5 min", "positive", "easy", "", "amazon"),
    ("Acteurs géniaux, scénario captivant, que demander de plus", "positive", "easy", "", "allocine"),
    ("Livré en avance, tout est parfait", "positive", "easy", "", "amazon"),
    ("Une pure merveille cinématographique", "positive", "easy", "", "allocine"),
    ("Qualité irréprochable, bravo au fabricant", "positive", "easy", "", "amazon"),
    ("Film drôle et intelligent, rare combinaison", "positive", "easy", "", "allocine"),

    # --- FACILES NÉGATIFS ---
    ("Film horrible, j'ai perdu 2 heures de ma vie", "negative", "easy", "", "allocine"),
    ("Produit cassé à la réception, très déçu", "negative", "easy", "", "amazon"),
    ("Nul, scénario inexistant et acteurs mauvais", "negative", "easy", "", "allocine"),
    ("Arnaque totale, ne correspond pas à la photo", "negative", "easy", "", "amazon"),
    ("Le pire film que j'ai vu cette année", "negative", "easy", "", "allocine"),
    ("Qualité médiocre, tombé en panne après 2 jours", "negative", "easy", "", "amazon"),
    ("Ennuyeux à mourir, j'ai failli m'endormir", "negative", "easy", "", "allocine"),
    ("Trop cher pour ce que c'est, déçu", "negative", "easy", "", "amazon"),
    ("Scénario prévisible et dialogues ridicules", "negative", "easy", "", "allocine"),
    ("Emballage dégueulasse, produit abîmé", "negative", "easy", "", "amazon"),
    ("Film sans intérêt, perte de temps", "negative", "easy", "", "allocine"),
    ("Mauvaise qualité, je déconseille fortement", "negative", "easy", "", "amazon"),
    ("Zéro suspense, on devine tout dès le début", "negative", "easy", "", "allocine"),
    ("Retard de livraison d'un mois, inadmissible", "negative", "easy", "", "amazon"),
    ("Un navet complet, à éviter", "negative", "easy", "", "allocine"),

    # --- FACILES NEUTRES ---
    ("Film correct sans plus, ça se regarde", "neutral", "easy", "", "allocine"),
    ("Produit basique, fait le job", "neutral", "easy", "", "amazon"),
    ("Moyen, des bons moments et des moins bons", "neutral", "easy", "", "allocine"),
    ("Conforme mais sans surprise", "neutral", "easy", "", "amazon"),
    ("Ni bon ni mauvais, assez banal", "neutral", "easy", "", "allocine"),

    # --- DIFFICILES : IRONIE ---
    ("Quelle surprise, encore un retard de livraison", "negative", "hard", "irony", "amazon"),
    ("Bravo, 3 semaines pour recevoir un colis en 2 jours", "negative", "hard", "irony", "amazon"),
    ("Formidable ce film, on s'endort en 10 minutes", "negative", "hard", "irony", "allocine"),
    ("Ah oui génial, l'emballage était ouvert à la réception", "negative", "hard", "irony", "amazon"),
    ("Comme c'est original, encore un remake inutile", "negative", "hard", "irony", "allocine"),
    ("Merci Amazon, un mois de retard c'est vraiment du service premium", "negative", "hard", "irony", "amazon"),
    ("Super le service après-vente, toujours aux abonnés absents", "negative", "hard", "irony", "amazon"),
    ("Magnifique performance, on dirait qu'il lit ses répliques pour la première fois", "negative", "hard", "irony", "allocine"),
    ("Fantastique, la notice est uniquement en chinois", "negative", "hard", "irony", "amazon"),
    ("Quel plaisir de payer 15 euros pour voir ça", "negative", "hard", "irony", "allocine"),
    ("Merci pour cette expérience inoubliable de 2h de bouse", "negative", "hard", "irony", "allocine"),
    ("Excellent, il a tenu exactement un jour avant de casser", "negative", "hard", "irony", "amazon"),

    # --- DIFFICILES : SARCASME ---
    ("Ah bah c'est sûr que c'est du grand cinéma hein", "negative", "hard", "sarcasm", "allocine"),
    ("Oui oui très bon film, si on aime dormir au ciné", "negative", "hard", "sarcasm", "allocine"),
    ("Super qualité, exactement ce qu'on attend pour 50 euros lol", "negative", "hard", "sarcasm", "amazon"),
    ("Le réalisateur est vraiment un génie incompris c'est ça", "negative", "hard", "sarcasm", "allocine"),
    ("Beau boulot le transporteur, impeccable comme d'habitude", "negative", "hard", "sarcasm", "amazon"),
    ("Ah oui c'est vrai que c'est tellement profond comme scénario", "negative", "hard", "sarcasm", "allocine"),
    ("Top top top, vraiment la crème de la crème le SAV", "negative", "hard", "sarcasm", "amazon"),
    ("Le meilleur achat de ma vie, sans hésiter", "negative", "hard", "sarcasm", "amazon"),

    # --- DIFFICILES : NÉGATION ---
    ("Ce film n'est pas mauvais du tout", "positive", "hard", "negation", "allocine"),
    ("Pas mal ce produit, agréablement surpris", "positive", "hard", "negation", "amazon"),
    ("On ne peut pas dire que c'est un mauvais film", "positive", "hard", "negation", "allocine"),
    ("Le produit n'est pas terrible", "negative", "hard", "negation", "amazon"),
    ("C'est pas que c'est nul mais c'est pas loin", "negative", "hard", "negation", "allocine"),
    ("Pas désagréable mais pas transcendant non plus", "neutral", "hard", "negation", "allocine"),
    ("Ce n'est pas le meilleur film de l'année", "negative", "hard", "negation", "allocine"),
    ("Je ne dirais pas que c'est mauvais", "positive", "hard", "negation", "allocine"),
    ("Pas le pire que j'ai vu, loin de là", "positive", "hard", "negation", "allocine"),
    ("N'allez surtout pas croire que c'est bien", "negative", "hard", "negation", "allocine"),

    # --- DIFFICILES : ARGOT/INFORMEL ---
    ("Wsh c film c trop bien frr", "positive", "hard", "slang", "allocine"),
    ("Trop nul ptdr même pas drôle", "negative", "hard", "slang", "allocine"),
    ("Mdrrr ce produit c de la daube", "negative", "hard", "slang", "amazon"),
    ("Franchement oklm le film il gère sa mère", "positive", "hard", "slang", "allocine"),
    ("Bof bof, ça casse pas trois pattes à un canard", "negative", "hard", "slang", "allocine"),
    ("Chelou ce truc, je capte pas l'intérêt", "negative", "hard", "slang", "amazon"),
    ("Grave stylé le film j'ai kiffé", "positive", "hard", "slang", "allocine"),
    ("Ça pue la merde ce produit wallah", "negative", "hard", "slang", "amazon"),
]

# on construit le dataframe
df = pd.DataFrame(examples, columns=["text", "label", "difficulty", "category", "source"])

# on assigne des splits (tout en test pour l'évaluation)
df["split"] = "test"

print(f"Corpus factice : {len(df)} exemples")
print(f"  - {(df.difficulty == 'easy').sum()} easy, {(df.difficulty == 'hard').sum()} hard")
print(f"  - Labels : {df.label.value_counts().to_dict()}")
print(f"  - Catégories : {df[df.category != ''].category.value_counts().to_dict()}")

# on sauvegarde le corpus
corpus_path = "data/processed/corpus.csv"
df.to_csv(corpus_path, index=False)
print(f"Corpus sauvegardé : {corpus_path}")


def simulate_predictions(df, model_name, strengths, weaknesses):
    preds = []
    labels_list = ["positive", "negative", "neutral"]

    for _, row in df.iterrows():
        true_label = row["label"]
        difficulty = row["difficulty"]
        category = row["category"]

        # probabilité de prédiction correcte
        if difficulty == "easy":
            p_correct = strengths.get("easy", 0.85)
        elif category in weaknesses:
            p_correct = weaknesses[category]
        else:
            p_correct = strengths.get("hard", 0.5)

        if np.random.random() < p_correct:
            pred = true_label
            conf = np.random.uniform(0.65, 0.98)
        else:
            # erreur : on prédit un autre label
            wrong_labels = [l for l in labels_list if l != true_label]
            pred = np.random.choice(wrong_labels)
            # confiance variable  - parfois haute (erreur trompeuse)
            conf = np.random.uniform(0.35, 0.92)

        preds.append((pred, round(conf, 4)))

    res = df.copy()
    res["predicted"] = [p[0] for p in preds]
    res["confidence"] = [p[1] for p in preds]
    return res


# --- Lexical : bon sur les cas faciles, nul sur ironie/sarcasme/négation ---
pred_lexical = simulate_predictions(df, "lexical",
    strengths={"easy": 0.82, "hard": 0.35},
    weaknesses={"irony": 0.15, "sarcasm": 0.10, "negation": 0.30, "slang": 0.40}
)

# --- Classical (TF-IDF + SVM) : meilleur sur le hard, mais galère avec ironie ---
pred_classical = simulate_predictions(df, "classical",
    strengths={"easy": 0.88, "hard": 0.55},
    weaknesses={"irony": 0.35, "sarcasm": 0.30, "negation": 0.55, "slang": 0.50}
)

# --- Deep (CamemBERT) : le meilleur partout, mais pas parfait sur l'ironie ---
pred_deep = simulate_predictions(df, "deep",
    strengths={"easy": 0.95, "hard": 0.70},
    weaknesses={"irony": 0.55, "sarcasm": 0.50, "negation": 0.75, "slang": 0.65}
)

# sauvegarde
for name, pred_df in [("lexical", pred_lexical), ("classical", pred_classical), ("deep", pred_deep)]:
    path = f"data/processed/predictions_{name}.csv"
    pred_df[["text", "label", "predicted", "confidence", "difficulty", "category"]].to_csv(path, index=False)
    acc = (pred_df.label == pred_df.predicted).mean()
    print(f"predictions_{name}.csv sauvegardé ({acc:.1%} accuracy)")

# on génère aussi all_predictions.csv pour le dashboard
all_preds = df.copy()
all_preds["pred_lexical"] = pred_lexical["predicted"].values
all_preds["conf_lexical"] = pred_lexical["confidence"].values
all_preds["pred_classical"] = pred_classical["predicted"].values
all_preds["conf_classical"] = pred_classical["confidence"].values
all_preds["pred_deep"] = pred_deep["predicted"].values
all_preds["conf_deep"] = pred_deep["confidence"].values
all_preds.to_csv("data/processed/all_predictions.csv", index=False)
print("all_predictions.csv sauvegardé")
