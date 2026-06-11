# 🛒 Amazon Review Intelligence System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-VADER%20%2B%20LDA-9B59B6?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-27AE60?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Live-brightgreen?style=for-the-badge)

### An end-to-end NLP pipeline that transforms 700,000+ Amazon reviews into actionable product intelligence — deployed as a live interactive dashboard.

**[🚀 Live Demo](https://RohanKumarGupta-amazon-review-intelligence.streamlit.app)** &nbsp;|&nbsp; **[📓 Analysis Notebook](analysis/)** &nbsp;|&nbsp; **[📊 Sample Data](data/)**

</div>

---

## 📸 Screenshots

> _(After deploying, take screenshots of each tab and place them in the `screenshots/` folder, then update these paths.)_

|                     Executive Summary                      |                    Aspect Analysis                     |
| :--------------------------------------------------------: | :----------------------------------------------------: |
| ![Executive Summary](screenshots/01_executive_summary.png) | ![Aspect Analysis](screenshots/02_aspect_analysis.png) |

|                  Word Clouds                  |            Topic Modeling            |
| :-------------------------------------------: | :----------------------------------: |
| ![Word Clouds](screenshots/03_wordclouds.png) | ![Topics](screenshots/04_topics.png) |

---

## 🎯 Problem Statement

E-commerce brands receive **millions of product reviews every week** and currently process them manually — a slow, expensive, and incomplete process. A single analyst can read perhaps 200 reviews a day. This system reads and categorises **50,000 in under 4 minutes**.

This project builds an automated NLP intelligence pipeline that:

- Scores every review as Positive / Neutral / Negative using VADER sentiment
- Extracts how customers feel about **specific product aspects** — not just overall sentiment
- Automatically discovers **hidden themes** across thousands of reviews using LDA topic modeling
- Delivers everything through a **live interactive dashboard** that any product manager can use — no code required

---

## 📊 Dataset

| Property               | Value                                                                                                      |
| ---------------------- | ---------------------------------------------------------------------------------------------------------- |
| **Source**             | [Amazon Reviews 2023 — McAuley Lab, UCSD](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) |
| **Category**           | Beauty & Personal Care / Hair Care                                                                         |
| **Total reviews**      | 701,529                                                                                                    |
| **Date range**         | 2001 – 2023                                                                                                |
| **Unique products**    | 25,267 ASINs                                                                                               |
| **Verified purchases** | 85.6%                                                                                                      |
| **Avg star rating**    | 4.07 ★                                                                                                     |

### Column Schema

| Column              | Type | Description                        |
| ------------------- | ---- | ---------------------------------- |
| `rating`            | int  | Star rating (1–5)                  |
| `title`             | str  | Review headline                    |
| `text`              | str  | Full review body                   |
| `asin`              | str  | Amazon product ID                  |
| `parent_asin`       | str  | Parent product family ID           |
| `user_id`           | str  | Anonymised reviewer ID             |
| `timestamp`         | int  | Unix timestamp of review           |
| `helpful_vote`      | int  | Number of "helpful" votes received |
| `verified_purchase` | bool | Whether buyer is verified          |

> **Note:** The full 700K-row CSV is excluded from this repo (file size). Download it from the link above or use the included `data/sample_reviews.csv` (5,000 rows) to run the dashboard immediately.

---

## 🔍 Key Findings

> Derived from analysis of 50,000 reviews (representative sample).

| Metric                           | Value                                 |
| -------------------------------- | ------------------------------------- |
| Positive sentiment               | **81.4%**                             |
| Negative sentiment               | **12.7%**                             |
| Neutral sentiment                | **5.9%**                              |
| Most praised aspect              | **Ingredients** (score: 0.599)        |
| Biggest pain point               | **Packaging** (score: 0.347)          |
| Peak review year                 | **2020–2021** (COVID e-commerce boom) |
| Avg helpful votes for 1★ reviews | **3.8×** higher than 5★ reviews       |

### Aspect Sentiment Breakdown

| Aspect            | Avg VADER Score | Dominant Sentiment |
| ----------------- | --------------- | ------------------ |
| Ingredients       | 0.599           | 🟢 Positive        |
| Scent / Fragrance | 0.521           | 🟢 Positive        |
| Value for Money   | 0.483           | 🟢 Positive        |
| Effectiveness     | 0.442           | 🟡 Mixed           |
| Texture / Feel    | 0.348           | 🟡 Mixed           |
| Packaging         | 0.347           | 🔴 Most complaints |

### 7 Topics Discovered (LDA)

| Topic              | Top Keywords                                    |
| ------------------ | ----------------------------------------------- |
| Product Scent      | smell, scent, fragrance, aroma, nice smell      |
| Hair & Texture     | hair, smooth, silky, feel, soft, thick          |
| Moisturising       | skin, moisturiser, dry, hydrating, face         |
| Ingredient Quality | natural, organic, sulfate-free, paraben, gentle |
| Packaging          | bottle, pump, leak, container, cap              |
| Price & Value      | price, worth, expensive, value, money           |
| Effectiveness      | works, results, difference, helped, improved    |

---

## 🧠 Methods

### 1. VADER Sentiment Analysis

Rule-based lexicon model tuned for short social media / review text. Produces a compound score from −1 (very negative) to +1 (very positive).

```
Score ≥ 0.05  → Positive
Score ≤ −0.05 → Negative
Otherwise     → Neutral
```

Chosen over transformer models for this dataset because it runs in seconds on 50K reviews without a GPU, and achieves strong agreement with star ratings (Pearson r ≈ 0.74).

### 2. Aspect-Based Sentiment

Window extraction: locate an aspect keyword in the review text → extract ±60 characters of surrounding context → score that window with VADER.

```python
ASPECTS = {
    "Packaging":   ["bottle", "pump", "packaging", "lid", "leak"],
    "Ingredients": ["natural", "organic", "sulfate", "paraben"],
    ...
}
```

Gives granular sentiment per attribute rather than a single positive/negative label per review.

### 3. LDA Topic Modeling

Latent Dirichlet Allocation via scikit-learn. Vectorised with TF-IDF CountVectorizer (3,000 features, bigrams), then decomposed into 7 latent topics. Each review assigned a dominant topic + probability score.

### 4. (Optional) BERTopic Upgrade

For higher accuracy with GPU support:

```python
# Uncomment in 02_topic_modeling.py
from bertopic import BERTopic
model = BERTopic(embedding_model="all-MiniLM-L6-v2", nr_topics=10)
topics, probs = model.fit_transform(docs)
```

---

## 📁 Project Structure

```
amazon-review-intelligence/
│
├── 📂 analysis/
│   ├── 01_eda_and_sentiment.py     # EDA + VADER + aspect mining → outputs charts + CSVs
│   └── 02_topic_modeling.py        # LDA topic discovery → topic word charts
│
├── 📂 data/
│   ├── .gitkeep                    # folder tracked; CSV excluded via .gitignore
│   └── sample_reviews.csv          # 5,000-row sample for live demo (committed)
│
├── 📂 outputs/                     # auto-generated by analysis scripts
│   ├── chart1_eda_overview.png
│   ├── chart2_aspect_sentiment.png
│   ├── chart3_wordclouds.png
│   ├── chart4_trend.png
│   ├── chart5_topics.png
│   ├── chart6_executive_summary.png
│   ├── sentiment_results.csv       # all reviews + VADER score + label
│   └── aspect_sentiment.csv        # aspect-level records
│
├── 📂 models/
│   └── lda_model.pkl               # saved LDA + vectorizer (generated by script 02)
│
├── 📂 screenshots/                 # dashboard screenshots for README
│   └── *.png
│
├── 📂 .streamlit/
│   └── config.toml                 # theme + server config for deployment
│
├── 📂 .github/
│   └── workflows/                  # (optional) CI actions
│
├── app.py                          # ⭐ Streamlit dashboard — main entry point
├── make_sample.py                  # helper: create 5K-row sample from full CSV
├── requirements.txt                # pinned Python dependencies
├── .gitignore                      # excludes CSVs, models, venv, etc.
└── README.md                       # you are here
```

---

## ⚡ Quick Start

### ⚡ Gemini AI Setup (for the AI Assistant tab)

1. Go to [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) → **Create API Key** (free)
2. **Local:** create a `.env` file in the project root:
   ```
   GEMINI_API_KEY=your_key_here
   ```
3. **Streamlit Cloud:** go to App → Settings → Secrets and add:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```
4. The key auto-loads — or paste it directly in the sidebar each session

> ⚠️ Never commit your `.env` file or share your key publicly. Both are excluded by `.gitignore`.

---

### Option A — Run locally (full dataset)

```bash
# 1. Clone the repo
git clone https://github.com/RohanKumarGupta/amazon-review-intelligence.git
cd amazon-review-intelligence

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the full dataset (from HuggingFace)
#    Place Amazon_reviews_2023.csv inside the data/ folder

# 5. Run analysis pipeline
cd analysis
python 01_eda_and_sentiment.py    # ~3 min for 50K rows
python 02_topic_modeling.py       # ~4 min for 30K rows
cd ..

# 6. Launch dashboard
streamlit run app.py
# Open: http://localhost:8501
```

### Option B — Quick demo (sample data, no download needed)

```bash
git clone https://github.com/RohanKumarGupta/amazon-review-intelligence.git
cd amazon-review-intelligence
pip install -r requirements.txt
streamlit run app.py
# The sidebar defaults to data/sample_reviews.csv (already included)
```

### Option C — Google Colab (no local setup)

```python
# In a Colab cell:
!git clone https://github.com/RohanKumarGupta/amazon-review-intelligence.git
%cd amazon-review-intelligence
!pip install -r requirements.txt
!pip install pyngrok

from pyngrok import ngrok
!streamlit run app.py &
public_url = ngrok.connect(8501)
print(public_url)
```

---

## 🖥️ Dashboard Features

The Streamlit app has **5 interactive tabs**:

| Tab                    | Features                                                                                           |
| ---------------------- | -------------------------------------------------------------------------------------------------- |
| **📊 Overview**        | 4 KPI cards · Rating bar chart · Sentiment pie · Monthly trend line                                |
| **🎯 Aspect Analysis** | Per-aspect VADER score · Stacked sentiment bar · Rating by aspect · Aspect drill-down              |
| **☁️ Word Clouds**     | Toggle Positive / Negative / All · Auto-refreshes on filter change                                 |
| **🧩 Topic Modeling**  | LDA bar charts per topic · Topic count slider (4–12)                                               |
| **🔍 Review Explorer** | Filter by sentiment + rating + keyword · Download filtered CSV                                     |
| **🤖 AI Assistant**    | Chat with Gemini AI · 8 suggested questions · Full conversation history · Grounded in your dataset |

**Sidebar controls:**

- CSV path input
- Rows to load (5K – 100K)
- Year range slider
- Rating filter
- Number of LDA topics

---

## 🚀 Deployment

### Streamlit Community Cloud (free, recommended)

1. Push this repo to GitHub (public)
2. Go to [share.streamlit.io](https://share.streamlit.io) → sign in with GitHub
3. Click **New App** → select your repo → set main file: `app.py`
4. Click **Deploy** — live URL in ~3 minutes

Your URL will be:

```
https://YOUR-USERNAME-amazon-review-intelligence-app-XXXXX.streamlit.app
```

> **Important:** Before deploying, run `python make_sample.py` and commit `data/sample_reviews.csv`. The full CSV is too large for GitHub.

### Alternative: Render (free tier)

```yaml
# render.yaml
services:
  - type: web
    name: amazon-review-intelligence
    runtime: python
    buildCommand: pip install -r requirements.txt
    startCommand: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

---

## 🛠️ Tech Stack

| Layer         | Tool                    | Purpose                             |
| ------------- | ----------------------- | ----------------------------------- |
| Language      | Python 3.10+            | Core language                       |
| Data          | pandas, numpy           | Loading, filtering, aggregation     |
| NLP           | vaderSentiment          | Sentiment scoring                   |
| NLP           | spaCy                   | Tokenisation, NER                   |
| ML            | scikit-learn            | LDA, TF-IDF vectorization           |
| Visualisation | plotly                  | Interactive dashboard charts        |
| Visualisation | matplotlib, seaborn     | Static analysis charts              |
| Visualisation | wordcloud               | Word cloud generation               |
| Dashboard     | Streamlit               | Web app framework                   |
| AI            | Google Gemini 2.0 Flash | Natural language Q&A on review data |
| Deployment    | Streamlit Cloud         | Free hosting                        |

---

## 🔧 Customisation

### Change product category

Edit the `ASPECTS` dictionary in `app.py` to match your products:

```python
# Electronics
ASPECTS = {
    "Battery Life": ["battery", "charge", "drain", "last", "hours"],
    "Camera":       ["camera", "photo", "picture", "lens", "image"],
    "Display":      ["screen", "display", "brightness", "colour", "resolution"],
    "Performance":  ["fast", "slow", "lag", "smooth", "speed", "processor"],
    "Build Quality":["build", "durable", "fragile", "solid", "plastic", "metal"],
}

# Skincare
ASPECTS = {
    "Scent":      ["smell", "scent", "fragrance", "aroma"],
    "Moisturing": ["hydrating", "moisturising", "dry", "soft"],
    "Breakouts":  ["breakout", "acne", "pimple", "reaction", "irritate"],
    "Absorption": ["absorb", "soak", "oily", "greasy", "sink"],
}
```

### Use a different Amazon category

1. Download from [McAuley Lab datasets](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
2. Replace `data/Amazon_reviews_2023.csv`
3. Update `ASPECTS` for the new category
4. Re-run `01_eda_and_sentiment.py` and `02_topic_modeling.py`

### Upgrade to BERTopic (better topics, needs GPU)

```bash
pip install bertopic sentence-transformers torch
```

Uncomment the BERTopic section at the bottom of `analysis/02_topic_modeling.py`.

---

## 📈 Resume Bullet Points

Copy these into your resume:

```
Amazon Review Intelligence System                          [GitHub] [Live Demo]
• Built end-to-end NLP pipeline processing 700K+ Amazon reviews using VADER
  sentiment analysis and aspect-based opinion mining across 6 product attributes
• Applied LDA topic modeling (scikit-learn) to auto-discover 7 recurring review
  themes, identifying Packaging as #1 customer pain point (score: 0.347)
• Engineered aspect-level sentiment extraction with ±60-char context window
  yielding 11,599 aspect-sentiment records from 12,000 sampled reviews
• Deployed interactive Streamlit dashboard with real-time filtering, word clouds,
  and CSV export — accessible to non-technical stakeholders
  Live: https://YOUR-APP.streamlit.app
```

---

## 📚 References & Resources

| Resource                    | Link                                                                                                                       |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Amazon Reviews 2023 Dataset | [huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) |
| VADER Sentiment Paper       | [github.com/cjhutto/vaderSentiment](https://github.com/cjhutto/vaderSentiment)                                             |
| LDA — scikit-learn Docs     | [scikit-learn.org/LDA](https://scikit-learn.org/stable/modules/decomposition.html#latentdirichletallocation)               |
| BERTopic Documentation      | [maartengr.github.io/BERTopic](https://maartengr.github.io/BERTopic/)                                                      |
| Streamlit Docs              | [docs.streamlit.io](https://docs.streamlit.io)                                                                             |
| Streamlit Community Cloud   | [share.streamlit.io](https://share.streamlit.io)                                                                           |
| HuggingFace Transformers    | [huggingface.co/docs/transformers](https://huggingface.co/docs/transformers)                                               |

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first.

1. Fork the repo
2. Create your feature branch (`git checkout -b feature/add-bert-sentiment`)
3. Commit your changes (`git commit -m 'Add BERT fine-tuning module'`)
4. Push to the branch (`git push origin feature/add-bert-sentiment`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

**Rohan Kumar Gupta**

- LinkedIn: [linkedin.com/in/rohan-kumar-gupta-a5b100261](https://www.linkedin.com/in/rohan-kumar-gupta-a5b100261/)
- GitHub: [@RohanKumarGupta](https://github.com/RohanKumarGupta)

---

<div align="center">

⭐ **If this project helped you, please star the repo!** ⭐

_Built as a portfolio project for Data Analyst / Data Science roles_
_Domain: NLP · Sentiment Analysis · Topic Modeling · Dashboard Deployment_

</div>
