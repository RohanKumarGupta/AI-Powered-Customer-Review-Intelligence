"""
=============================================================
  Amazon Review Intelligence — Step 2: Topic Modeling
=============================================================
Uses sklearn LDA (fast, no GPU needed).
For BERTopic upgrade: pip install bertopic and see commented
section at the bottom.

Run: python 02_topic_modeling.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import re
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

DATA_PATH  = "../data/Amazon_reviews_2023.csv"
OUTPUT_DIR = "../outputs"
MODEL_DIR  = "../models"
N_TOPICS   = 8
N_WORDS    = 12
SAMPLE     = 30_000

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Stopwords ─────────────────────────────────────────────
CUSTOM_STOPS = {
    "product", "buy", "bought", "used", "use", "using", "one", "will", "really",
    "also", "just", "like", "get", "got", "make", "made", "even", "would", "could",
    "much", "still", "little", "way", "time", "back", "ve", "re", "ll", "didn",
    "doesn", "wasn", "isn", "won", "can", "amazon", "ordered", "order", "received"
}

def preprocess(text):
    text = re.sub(r"[^a-zA-Z\s]", " ", str(text).lower())
    tokens = [w for w in text.split() if len(w) > 3 and w not in CUSTOM_STOPS]
    return " ".join(tokens)

# ── Load & prep ───────────────────────────────────────────
print("📦 Loading data...")
df = pd.read_csv(DATA_PATH, nrows=SAMPLE)
df["text"]      = df["text"].fillna("")
df["title"]     = df["title"].fillna("")
df["full_text"] = df["title"] + " " + df["text"]
df["clean"]     = df["full_text"].apply(preprocess)

# ── Vectorize ─────────────────────────────────────────────
print("🔢 Vectorizing text...")
vectorizer = CountVectorizer(max_features=5000, min_df=5, max_df=0.90, ngram_range=(1, 2))
dtm = vectorizer.fit_transform(df["clean"])
feature_names = vectorizer.get_feature_names_out()

# ── LDA ───────────────────────────────────────────────────
print(f"🧩 Fitting LDA with {N_TOPICS} topics...")
lda = LatentDirichletAllocation(
    n_components=N_TOPICS,
    max_iter=20,
    learning_method="online",
    learning_offset=50.0,
    random_state=42,
    n_jobs=-1,
)
lda.fit(dtm)

# Save model
with open(f"{MODEL_DIR}/lda_model.pkl", "wb") as f:
    pickle.dump({"lda": lda, "vectorizer": vectorizer}, f)

# ── Topic labels — manually name after inspecting top words ──
# Update these after you see the word chart!
TOPIC_LABELS = {
    0: "Product Scent & Smell",
    1: "Hair Texture & Feel",
    2: "Skin Moisturising",
    3: "Ingredient Quality",
    4: "Packaging & Delivery",
    5: "Price & Value",
    6: "Product Effectiveness",
    7: "Overall Experience",
}

# ── Top words per topic ───────────────────────────────────
def get_top_words(model, feature_names, n=12):
    topics = {}
    for idx, topic in enumerate(model.components_):
        top_idx  = topic.argsort()[: -n - 1: -1]
        top_wds  = [(feature_names[i], topic[i]) for i in top_idx]
        topics[idx] = top_wds
    return topics

topics = get_top_words(lda, feature_names, N_WORDS)

# ── Plot: Top words per topic ─────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle("LDA Topic Modeling — Top Words per Topic", fontsize=14, fontweight="bold")
palette = cm.Set2(np.linspace(0, 1, N_TOPICS))

for i, ax in enumerate(axes.flatten()):
    if i >= N_TOPICS:
        ax.axis("off"); continue
    words, scores = zip(*topics[i])
    norm_scores = np.array(scores) / max(scores)
    ax.barh(list(words)[::-1], list(norm_scores)[::-1],
            color=[palette[i]] * N_WORDS, edgecolor="white")
    label = TOPIC_LABELS.get(i, f"Topic {i}")
    ax.set_title(f"Topic {i}: {label}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Relative Weight")
    ax.tick_params(axis="y", labelsize=9)

plt.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/05_topic_words.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✅ Topic word chart saved")

# ── Assign dominant topic to each review ─────────────────
print("🏷️  Assigning topics to reviews...")
doc_topics = lda.transform(dtm)
df["dominant_topic"] = doc_topics.argmax(axis=1)
df["topic_label"]    = df["dominant_topic"].map(TOPIC_LABELS)
df["topic_prob"]     = doc_topics.max(axis=1)

# ── Plot: Topic distribution ──────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Topic Distribution Across Reviews", fontsize=13, fontweight="bold")

topic_counts = df["topic_label"].value_counts()
axes[0].pie(topic_counts.values, labels=topic_counts.index, autopct="%1.1f%%",
            colors=palette, startangle=140, textprops={"fontsize": 9})
axes[0].set_title("Topic Share", fontsize=11, fontweight="bold")

topic_sentiment = df.groupby("topic_label")["rating"].mean().sort_values()
colors_bar = ["#e74c3c" if v < 3.5 else "#27ae60" for v in topic_sentiment.values]
axes[1].barh(topic_sentiment.index, topic_sentiment.values, color=colors_bar, edgecolor="white")
axes[1].axvline(3.5, color="black", linestyle="--", linewidth=0.8, label="Neutral (3.5★)")
axes[1].set_xlim(1, 5)
axes[1].set_title("Avg Rating by Topic", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Average Star Rating")
axes[1].legend()

plt.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/06_topic_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✅ Topic distribution chart saved")

# ── Save enriched data ────────────────────────────────────
df[["asin","rating","full_text","dominant_topic","topic_label","topic_prob","timestamp"]]\
  .to_csv(f"{OUTPUT_DIR}/reviews_with_topics.csv", index=False)

print("\n✅  Topic Modeling COMPLETE")
print(f"   Topics discovered: {N_TOPICS}")
print("\n📋 Topic breakdown:")
print(df["topic_label"].value_counts().to_string())

# ═══════════════════════════════════════════════════════════
#  OPTIONAL: BERTopic (much better — needs ~8GB RAM or GPU)
# ═══════════════════════════════════════════════════════════
"""
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
topic_model = BERTopic(embedding_model=embedding_model, nr_topics=10, verbose=True)

docs = df["clean"].tolist()
topics_bert, probs = topic_model.fit_transform(docs)

topic_model.save("../models/bertopic_model")
fig = topic_model.visualize_barchart(top_n_topics=8)
fig.write_html(f"{OUTPUT_DIR}/bertopic_barchart.html")
fig2 = topic_model.visualize_topics()
fig2.write_html(f"{OUTPUT_DIR}/bertopic_map.html")
"""
