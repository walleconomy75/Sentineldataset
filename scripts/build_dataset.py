import json
import os
import random
import pandas as pd
from sklearn.model_selection import train_test_split

# Define labels and mappings
LABELS = ['demande_information', 'prise_rendez_vous', 'réclamation', 'objection_prix', 'intérêt_produit', 'négociation', 'relance', 'clôture_vente', 'satisfaction', 'remerciement', 'désabonnement', 'support_technique']
label_to_id = {label: i for i, label in enumerate(LABELS)}
id_to_label = {i: label for label, i in label_to_id.items()}

# Generic nouns representing business objects
NOUNS = [
    'la solution', 'le service', 'le produit', 'l\'offre', 'l\'abonnement',
    'la fonctionnalité', 'l\'option', 'la prestation', 'le contrat', 'la formule',
    'la démonstration', 'la proposition'
]

# Templates for each label
TEMPLATES = {
    'demande_information': [
        "Pouvez-vous me donner plus d'informations sur {}?",
        "Je souhaiterais en savoir davantage sur {}.",
        "Auriez-vous des détails supplémentaires concernant {}?"
    ],
    'prise_rendez_vous': [
        "Je souhaite planifier une réunion pour discuter de {}.",
        "Pouvez-vous fixer un rendez-vous afin de parler de {}?",
        "Quand seriez-vous disponible pour une rencontre au sujet de {}?"
    ],
    'réclamation': [
        "Je rencontre un problème avec {} et j'aimerais le signaler.",
        "Je voudrais faire une réclamation concernant {}.",
        "Il y a un souci avec {} que je souhaiterais résoudre."
    ],
    'objection_prix': [
        "Le prix de {} est trop élevé pour notre budget.",
        "Nous trouvons que {} coûte plus cher que prévu.",
        "Le tarif proposé pour {} dépasse nos possibilités."
    ],
    'intérêt_produit': [
        "Votre {} m'intéresse pour nos besoins professionnels.",
        "Je suis intéressé par {} pour notre entreprise.",
        "Nous envisageons d'utiliser {} et aimerions en discuter."
    ],
    'négociation': [
        "Serait-il possible de négocier les conditions pour {}?",
        "Nous aimerions discuter des modalités de {}.",
        "Pouvons-nous revoir les termes concernant {}?"
    ],
    'relance': [
        "Je fais suite à mon dernier message au sujet de {}.",
        "Je reviens vers vous concernant {} dont nous avons parlé.",
        "Auriez-vous du nouveau concernant {}?"
    ],
    'clôture_vente': [
        "Nous sommes prêts à finaliser l'achat de {}.",
        "Tout est en ordre pour conclure la vente de {}.",
        "Nous souhaitons clôturer la transaction pour {}."
    ],
    'satisfaction': [
        "Nous sommes satisfaits de {} jusqu'à présent.",
        "J'apprécie la qualité de {}.",
        "{} répond parfaitement à nos attentes."
    ],
    'remerciement': [
        "Merci pour votre aide concernant {}.",
        "Nous vous remercions pour les informations sur {}.",
        "Je vous remercie pour votre soutien à propos de {}."
    ],
    'désabonnement': [
        "Je souhaite me désabonner de {}.",
        "Pouvez-vous résilier notre {}?",
        "Nous voulons arrêter notre {} actuel."
    ],
    'support_technique': [
        "J'ai besoin d'une assistance technique pour {}.",
        "Pouvez-vous nous aider à résoudre un problème avec {}?",
        "Nous rencontrons un souci technique avec {} et avons besoin d'aide."
    ]
}

def generate_sentence(label: str) -> str:
    noun = random.choice(NOUNS)
    template = random.choice(TEMPLATES[label])
    sentence = template.format(noun)
    return sentence

def build_dataset(num_per_label: int = 40) -> pd.DataFrame:
    rows = []
    current_id = 1
    for label in LABELS:
        for _ in range(num_per_label):
            text = generate_sentence(label)
            # Ensure sentence length between 6 and 20 words
            words = text.split()
            if len(words) < 6:
                # pad with generic words
                words += ['merci'] * (6 - len(words))
                text = ' '.join(words)
            elif len(words) > 20:
                text = ' '.join(words[:20])
            rows.append({
                'id': current_id,
                'text': text,
                'label': label,
                'label_id': label_to_id[label]
            })
            current_id += 1
    df = pd.DataFrame(rows)
    return df

def save_splits(df: pd.DataFrame, output_dir: str):
    train, temp = train_test_split(df, test_size=0.30, stratify=df['label'], random_state=42)
    dev, test = train_test_split(temp, test_size=0.5, stratify=temp['label'], random_state=42)
    train.to_csv(os.path.join(output_dir, 'train.csv'), index=False, encoding='utf-8')
    dev.to_csv(os.path.join(output_dir, 'dev.csv'), index=False, encoding='utf-8')
    test.to_csv(os.path.join(output_dir, 'test.csv'), index=False, encoding='utf-8')

def save_label_map(output_dir: str):
    label_map = {
        'label_to_id': label_to_id,
        'id_to_label': id_to_label
    }
    with open(os.path.join(output_dir, 'label_map.json'), 'w', encoding='utf-8') as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

def save_qc_report(df: pd.DataFrame, output_path: str):
    # Generate QC report with counts per label and example lines
    counts = df['label'].value_counts()
    avg_length = df['text'].str.split().apply(len).mean()
    # Histogram of lengths
    lengths = df['text'].str.split().apply(len)
    hist = lengths.value_counts().sort_index()
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f"# Rapport de contrôle qualité\n\n")
        f.write(f"Nombre total de lignes : {len(df)}\n\n")
        f.write("## Répartition par label\n")
        for label, count in counts.items():
            f.write(f"- {label} : {count}\n")
        f.write("\n## Longueur moyenne des textes\n")
        f.write(f"{avg_length:.2f} mots\n\n")
        f.write("## Histogramme des longueurs\n")
        for length, count in hist.items():
            bar = '#' * (count // 2)
            f.write(f"{length} mots : {bar} ({count})\n")
        f.write("\n## Exemples de phrases par label\n")
        for label in LABELS:
            examples = df[df['label'] == label].head(2)
            f.write(f"\n### {label}\n")
            for _, row in examples.iterrows():
                f.write(f"- {row['text']}\n")


def main():
    output_dir = 'data'
    os.makedirs(output_dir, exist_ok=True)
    reports_dir = 'reports'
    os.makedirs(reports_dir, exist_ok=True)

    df = build_dataset()
    # Save full dataset
    df.to_csv(os.path.join(output_dir, 'sentinel_intents_v1.csv'), index=False, encoding='utf-8')
    save_splits(df, output_dir)
    save_label_map(output_dir)
    save_qc_report(df, os.path.join(reports_dir, 'qc_report.md'))

if __name__ == '__main__':
    main()
