"""
Sentiment Analysis — Product Reviews
Author: Gunjan
Description: NLP sentiment analysis on product reviews using
             TF-IDF, TextBlob, and ML classifiers.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import re
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
COLORS = ['#ff6584','#f59f00','#43aa8b']  # negative, neutral, positive

# ── Dataset ────────────────────────────────────────────────
REVIEWS = {
    'positive': [
        "Absolutely love this product! Best purchase I've made.",
        "Excellent quality, fast delivery, highly recommended.",
        "Works perfectly, great value for money. Very happy.",
        "Amazing product, exceeded my expectations completely.",
        "Superb quality! Will definitely buy again. Five stars.",
        "Outstanding customer service and brilliant product.",
        "Perfect fit, great material, very comfortable to use.",
        "Incredible quality at this price point. Highly satisfied.",
    ],
    'negative': [
        "Terrible product, broke after two days. Waste of money.",
        "Very disappointed. Quality is awful, not worth the price.",
        "Worst purchase ever. Doesn't work as described at all.",
        "Poor quality, arrived damaged. Very unhappy with this.",
        "Complete waste of money. Stopped working after one use.",
        "Horrible experience. Never buying from here again.",
        "Defective item, terrible customer support. Avoid.",
        "Extremely poor quality. Looks nothing like the pictures.",
    ],
    'neutral': [
        "Product is okay, nothing special. Does the job.",
        "Average quality for the price. Could be better.",
        "Decent product, arrived on time. Meets basic needs.",
        "It's fine, not amazing but not bad either. Neutral.",
        "Works as expected. Neither impressed nor disappointed.",
        "Standard product. Nothing outstanding about it.",
    ]
}

def generate_reviews(n=2000):
    np.random.seed(42)
    texts, labels = [], []
    sentiments = ['positive','negative','neutral']
    weights    = [0.45, 0.35, 0.20]
    label_map  = {'positive':2,'negative':0,'neutral':1}

    for _ in range(n):
        sent = np.random.choice(sentiments, p=weights)
        base = np.random.choice(REVIEWS[sent])
        # Add variation
        noise = np.random.choice(['','Really ','Honestly ','Overall ','Definitely '])
        texts.append(noise + base)
        labels.append(label_map[sent])

    df = pd.DataFrame({'text': texts, 'label': labels})
    df['sentiment']  = df['label'].map({0:'Negative',1:'Neutral',2:'Positive'})
    df['word_count'] = df['text'].apply(lambda x: len(x.split()))
    df['char_count'] = df['text'].apply(len)
    return df


def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s']", ' ', text)
    return text.strip()


def train_models(df):
    df['clean'] = df['text'].apply(preprocess)
    X, y = df['clean'], df['label']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1,2), stop_words='english')
    X_tr_t = tfidf.fit_transform(X_tr)
    X_te_t  = tfidf.transform(X_te)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=500, multi_class='multinomial', random_state=42),
        'Naive Bayes':         MultinomialNB(),
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    print(f"\n{'Model':<25} {'Accuracy':>10}")
    print("-" * 38)
    for name, model in models.items():
        model.fit(X_tr_t, y_tr)
        preds = model.predict(X_te_t)
        acc = accuracy_score(y_te, preds)
        results[name] = {'model':model,'preds':preds,'acc':acc}
        print(f"  {name:<23} {acc:>10.4f}")

    best = max(results, key=lambda k: results[k]['acc'])
    print(f"\n  Best: {best} ({results[best]['acc']*100:.2f}%)")
    return results, y_te, tfidf, df


def plot_results(results, y_te, tfidf, df):
    import os; os.makedirs('outputs', exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Sentiment Analysis — Product Reviews', fontsize=16, fontweight='bold')

    # 1. Sentiment Distribution
    counts = df['sentiment'].value_counts()
    axes[0,0].bar(counts.index, counts.values, color=COLORS[::-1])
    axes[0,0].set_title('Sentiment Distribution in Dataset', fontweight='bold')
    axes[0,0].set_ylabel('Count')
    for i, v in enumerate(counts.values):
        axes[0,0].text(i, v+10, str(v), ha='center', fontweight='bold')

    # 2. Confusion Matrix
    best = max(results, key=lambda k: results[k]['acc'])
    cm = confusion_matrix(y_te, results[best]['preds'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,1],
                xticklabels=['Neg','Neu','Pos'], yticklabels=['Neg','Neu','Pos'])
    axes[0,1].set_title(f'Confusion Matrix — {best}', fontweight='bold')
    axes[0,1].set_ylabel('Actual'); axes[0,1].set_xlabel('Predicted')

    # 3. Model Accuracy
    names = list(results.keys())
    accs  = [results[n]['acc'] for n in names]
    axes[1,0].bar([n.split()[0] for n in names], accs, color=['#6c63ff','#ff6584','#43aa8b'])
    axes[1,0].set_title('Model Accuracy Comparison', fontweight='bold')
    axes[1,0].set_ylabel('Accuracy'); axes[1,0].set_ylim(0.7, 1.0)
    for i,v in enumerate(accs): axes[1,0].text(i, v+0.005, f'{v:.3f}', ha='center')

    # 4. Word Count by Sentiment
    df.boxplot(column='word_count', by='sentiment', ax=axes[1,1],
               patch_artist=True)
    axes[1,1].set_title('Word Count by Sentiment', fontweight='bold')
    axes[1,1].set_xlabel('Sentiment'); axes[1,1].set_ylabel('Word Count')
    plt.suptitle('')

    plt.tight_layout()
    plt.savefig('outputs/sentiment_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: outputs/sentiment_analysis.png")


if __name__ == '__main__':
    print("Running Sentiment Analysis...")
    df = generate_reviews()
    print(f"Dataset: {df.shape} | Dist: {df['sentiment'].value_counts().to_dict()}")
    results, y_te, tfidf, df = train_models(df)
    plot_results(results, y_te, tfidf, df)
    print("Done!")
