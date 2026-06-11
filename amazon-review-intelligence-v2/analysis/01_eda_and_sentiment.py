"""
=============================================================
  Amazon Review Intelligence — Step 1: EDA & Sentiment
=============================================================
Run: python 01_eda_and_sentiment.py
Outputs: ../outputs/  (charts + sentiment_results.csv)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import re
import os
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from collections import defaultdict
from wordcloud import WordCloud
import warnings
warnings.filterwarnings("ignore")

# ── Config ───────────────────────────────────────────────────
DATA_PATH   = "../data/Amazon_reviews_2023.csv"
OUTPUT_DIR  = "../outputs"
SAMPLE_SIZE = 50_000   # increase if you have RAM/time
RANDOM_SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")

# ── Load Data ─────────────────────────────────────────────────
print("📦 Loading data...")
df = pd.read_csv(DATA_PATH, nrows=SAMPLE_SIZE)
df["text"]      = df["text"].fillna("")
df["title"]     = df["title"].fillna("")
df["full_text"] = (df["title"] + " " + df["text"]).str.strip()
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df["year"]      = df["timestamp"].dt.year
df["month"]     = df["timestamp"].dt.to_period("M").astype(str)
df["text_len"]  = df["text"].str.split().str.len()
print(f"  ✅ Loaded {len(df):,} reviews  |  Columns: {list(df.columns)}")


# ═══════════════════════════════════════════════════════════
#  SECTION 1 — Exploratory Data Analysis
# ═══════════════════════════════════════════════════════════

print("\n📊 Running EDA...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Amazon Reviews — Exploratory Analysis", fontsize=15, fontweight="bold")

# 1. Rating distribution
ax = axes[0, 0]
rating_counts = df["rating"].value_counts().sort_index()
colors = ["#e74c3c","#e67e22","#f1c40f","#2ecc71","#27ae60"]
bars = ax.bar(rating_counts.index, rating_counts.values, color=colors, edgecolor="white", linewidth=0.5)
ax.set_title("Rating Distribution", fontsize=11, fontweight="bold")
ax.set_xlabel("Stars"); ax.set_ylabel("Count")
for bar, val in zip(bars, rating_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
            f"{val/len(df)*100:.1f}%", ha="center", fontsize=9)

# 2. Reviews over time
ax = axes[0, 1]
yearly = df.groupby("year").size().reset_index(name="count")
yearly = yearly[yearly["year"].between(2014, 2023)]
ax.plot(yearly["year"], yearly["count"], marker="o", color="#3498db", linewidth=2)
ax.fill_between(yearly["year"], yearly["count"], alpha=0.15, color="#3498db")
ax.set_title("Reviews Over Time", fontsize=11, fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel("Review Count")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

# 3. Verified purchase
ax = axes[0, 2]
vp = df["verified_purchase"].value_counts()
ax.pie(vp.values, labels=["Verified", "Unverified"], autopct="%1.1f%%",
       colors=["#2ecc71", "#95a5a6"], startangle=90, wedgeprops=dict(edgecolor="white"))
ax.set_title("Purchase Verification", fontsize=11, fontweight="bold")

# 4. Review length distribution
ax = axes[1, 0]
df["text_len"].clip(0, 500).plot(kind="hist", bins=50, ax=ax, color="#9b59b6", edgecolor="white")
ax.set_title("Review Length (words)", fontsize=11, fontweight="bold")
ax.set_xlabel("Word Count"); ax.set_ylabel("Frequency")

# 5. Helpful votes vs rating
ax = axes[1, 1]
helpful_by_rating = df.groupby("rating")["helpful_vote"].mean()
ax.bar(helpful_by_rating.index, helpful_by_rating.values,
       color=["#e74c3c","#e67e22","#f1c40f","#2ecc71","#27ae60"], edgecolor="white")
ax.set_title("Avg Helpful Votes by Rating", fontsize=11, fontweight="bold")
ax.set_xlabel("Rating"); ax.set_ylabel("Avg Helpful Votes")

# 6. Top products by review count
ax = axes[1, 2]
top_products = df["asin"].value_counts().head(10)
ax.barh(top_products.index[::-1], top_products.values[::-1], color="#1abc9c", edgecolor="white")
ax.set_title("Top 10 Products by Reviews", fontsize=11, fontweight="bold")
ax.set_xlabel("Review Count")

plt.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/01_eda_overview.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✅ EDA chart saved")


# ═══════════════════════════════════════════════════════════
#  SECTION 2 — VADER Sentiment Analysis
# ═══════════════════════════════════════════════════════════

print("\n🧠 Running VADER Sentiment Analysis...")

sia = SentimentIntensityAnalyzer()

def get_sentiment(text):
    scores = sia.polarity_scores(str(text))
    compound = scores["compound"]
    if compound >= 0.05:
        return compound, "Positive"
    elif compound <= -0.05:
        return compound, "Negative"
    else:
        return compound, "Neutral"

df[["sentiment_score", "sentiment_label"]] = df["full_text"].apply(
    lambda t: pd.Series(get_sentiment(t))
)

print("  Sentiment distribution:")
print(df["sentiment_label"].value_counts().to_string())


# ═══════════════════════════════════════════════════════════
#  SECTION 3 — Aspect-Based Sentiment (Beauty/Hair Products)
# ═══════════════════════════════════════════════════════════

print("\n🔍 Running Aspect-Based Sentiment Analysis...")

# Customize these aspects based on your product category
ASPECTS = {
    "scent / fragrance": ["smell", "scent", "fragrance", "odor", "aroma", "perfume", "stink"],
    "texture / feel":    ["texture", "feel", "feeling", "consistency", "thick", "thin", "smooth", "silky", "greasy"],
    "effectiveness":     ["work", "effective", "result", "difference", "helped", "improved", "change", "noticeable"],
    "packaging":         ["bottle", "pump", "packaging", "container", "lid", "leak", "dispensed", "cap"],
    "value for money":   ["price", "worth", "expensive", "cheap", "value", "cost", "money", "afford", "budget"],
    "ingredients":       ["ingredient", "chemical", "natural", "organic", "sulfate", "paraben", "gentle", "harsh"],
}

def extract_aspect_sentiment(text):
    text_lower = text.lower()
    results = {}
    for aspect, keywords in ASPECTS.items():
        for kw in keywords:
            idx = text_lower.find(kw)
            if idx != -1:
                snippet = text_lower[max(0, idx - 60): idx + 100]
                score = sia.polarity_scores(snippet)["compound"]
                results[aspect] = score
                break
    return results

aspect_records = []
sample_df = df.sample(min(10000, len(df)), random_state=RANDOM_SEED)

for _, row in sample_df.iterrows():
    asp_scores = extract_aspect_sentiment(row["full_text"])
    for aspect, score in asp_scores.items():
        aspect_records.append({
            "asin":           row["asin"],
            "rating":         row["rating"],
            "aspect":         aspect,
            "aspect_score":   score,
            "sentiment_label": "Positive" if score >= 0.05 else ("Negative" if score <= -0.05 else "Neutral"),
            "timestamp":      row["timestamp"],
            "year":           row["year"],
        })

aspect_df = pd.DataFrame(aspect_records)

# Plot aspect sentiment
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Aspect-Based Sentiment Analysis", fontsize=13, fontweight="bold")

ax = axes[0]
aspect_means = aspect_df.groupby("aspect")["aspect_score"].mean().sort_values()
colors = ["#e74c3c" if v < 0 else "#27ae60" for v in aspect_means.values]
ax.barh(aspect_means.index, aspect_means.values, color=colors, edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_title("Average Sentiment Score by Aspect", fontsize=11, fontweight="bold")
ax.set_xlabel("VADER Compound Score (-1 = very negative, +1 = very positive)")

ax = axes[1]
pivot = aspect_df.groupby(["aspect", "sentiment_label"]).size().unstack(fill_value=0)
pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100
pivot_pct[["Positive", "Neutral", "Negative"]].plot(
    kind="barh", ax=ax,
    color={"Positive": "#27ae60", "Neutral": "#95a5a6", "Negative": "#e74c3c"}
)
ax.set_title("Sentiment Breakdown by Aspect (%)", fontsize=11, fontweight="bold")
ax.set_xlabel("Percentage of Reviews")
ax.legend(loc="lower right")

plt.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/02_aspect_sentiment.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✅ Aspect sentiment chart saved")


# ═══════════════════════════════════════════════════════════
#  SECTION 4 — Word Clouds (Positive vs Negative)
# ═══════════════════════════════════════════════════════════

print("\n☁️  Generating Word Clouds...")

def clean_text(text):
    text = re.sub(r"[^a-zA-Z\s]", " ", text.lower())
    stopwords_extra = {"product", "using", "use", "used", "one", "will", "really",
                       "also", "just", "like", "get", "got", "make", "made", "even",
                       "would", "could", "much", "well", "good", "great", "love", "nice"}
    return " ".join(w for w in text.split() if len(w) > 3 and w not in stopwords_extra)

pos_text = " ".join(df[df["sentiment_label"] == "Positive"]["full_text"].sample(
    min(5000, (df["sentiment_label"] == "Positive").sum()), random_state=RANDOM_SEED
).apply(clean_text))

neg_text = " ".join(df[df["sentiment_label"] == "Negative"]["full_text"].sample(
    min(2000, (df["sentiment_label"] == "Negative").sum()), random_state=RANDOM_SEED
).apply(clean_text))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Word Clouds — Positive vs Negative Reviews", fontsize=13, fontweight="bold")

wc_pos = WordCloud(width=600, height=400, background_color="white",
                   colormap="Greens", max_words=100).generate(pos_text)
axes[0].imshow(wc_pos, interpolation="bilinear")
axes[0].set_title("Positive Reviews", fontsize=11, fontweight="bold", color="#27ae60")
axes[0].axis("off")

wc_neg = WordCloud(width=600, height=400, background_color="white",
                   colormap="Reds", max_words=100).generate(neg_text)
axes[1].imshow(wc_neg, interpolation="bilinear")
axes[1].set_title("Negative Reviews", fontsize=11, fontweight="bold", color="#e74c3c")
axes[1].axis("off")

plt.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/03_wordclouds.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✅ Word clouds saved")


# ═══════════════════════════════════════════════════════════
#  SECTION 5 — Sentiment Trend Over Time
# ═══════════════════════════════════════════════════════════

print("\n📈 Analyzing sentiment trends...")

monthly_sentiment = (
    df[df["year"].between(2018, 2023)]
    .groupby("month")
    .agg(
        avg_sentiment=("sentiment_score", "mean"),
        avg_rating=("rating", "mean"),
        review_count=("rating", "count"),
    )
    .reset_index()
)

fig, ax1 = plt.subplots(figsize=(14, 5))
fig.suptitle("Sentiment & Rating Trend Over Time (2018–2023)", fontsize=13, fontweight="bold")

color1 = "#3498db"
ax1.set_xlabel("Month")
ax1.set_ylabel("Avg VADER Score", color=color1)
ax1.plot(range(len(monthly_sentiment)), monthly_sentiment["avg_sentiment"],
         color=color1, linewidth=1.5, label="VADER Sentiment")
ax1.tick_params(axis="y", labelcolor=color1)
ax1.set_ylim(-0.1, 0.9)

ax2 = ax1.twinx()
color2 = "#e67e22"
ax2.set_ylabel("Avg Star Rating", color=color2)
ax2.plot(range(len(monthly_sentiment)), monthly_sentiment["avg_rating"],
         color=color2, linewidth=1.5, linestyle="--", label="Avg Rating")
ax2.tick_params(axis="y", labelcolor=color2)
ax2.set_ylim(1, 5)

tick_positions = list(range(0, len(monthly_sentiment), 6))
ax1.set_xticks(tick_positions)
ax1.set_xticklabels([monthly_sentiment["month"].iloc[i] for i in tick_positions], rotation=45, ha="right")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/04_sentiment_trend.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✅ Trend chart saved")


# ═══════════════════════════════════════════════════════════
#  SECTION 6 — Save processed data
# ═══════════════════════════════════════════════════════════

df.to_csv(f"{OUTPUT_DIR}/sentiment_results.csv", index=False)
aspect_df.to_csv(f"{OUTPUT_DIR}/aspect_sentiment.csv", index=False)

print("\n" + "="*55)
print("✅  ANALYSIS COMPLETE")
print(f"   All outputs saved to: {OUTPUT_DIR}/")
print("="*55)
print(f"\n📋 Summary:")
print(f"   Total reviews analysed : {len(df):,}")
print(f"   Positive               : {(df['sentiment_label']=='Positive').sum():,} ({(df['sentiment_label']=='Positive').mean()*100:.1f}%)")
print(f"   Neutral                : {(df['sentiment_label']=='Neutral').sum():,} ({(df['sentiment_label']=='Neutral').mean()*100:.1f}%)")
print(f"   Negative               : {(df['sentiment_label']=='Negative').sum():,} ({(df['sentiment_label']=='Negative').mean()*100:.1f}%)")
print(f"\n🔍 Top aspect by positivity: {aspect_df.groupby('aspect')['aspect_score'].mean().idxmax()}")
print(f"⚠️  Most negative aspect   : {aspect_df.groupby('aspect')['aspect_score'].mean().idxmin()}")
