"""
=============================================================
  Amazon Review Intelligence — Streamlit Dashboard
  Tab 6: AI Assistant powered by Google Gemini
=============================================================
Run: streamlit run app.py

API Key setup (choose one):
  Local  -> create .env file:  GEMINI_API_KEY=your_key
  Cloud  -> Streamlit Secrets: GEMINI_API_KEY = "your_key"
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import re
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO
import os
import warnings
warnings.filterwarnings("ignore")

# Gemini setup
try:
    from google import genai as google_genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

def get_gemini_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    return os.getenv("GEMINI_API_KEY", "")

st.set_page_config(
    page_title="Amazon Review Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .insight-box {
    background:#eafaf1;border-radius:8px;padding:0.9rem 1.1rem;
    border-left:4px solid #27ae60;margin:0.5rem 0;
  }
  .warning-box {
    background:#fef9e7;border-radius:8px;padding:0.9rem 1.1rem;
    border-left:4px solid #f39c12;margin:0.5rem 0;
  }
  .chat-user {
    background:#e8f4fd;border-radius:12px 12px 2px 12px;
    padding:10px 14px;margin:6px 0;font-size:14px;color:#1a1a2e;
  }
  .chat-ai {
    background:#f0f4ff;border-radius:12px 12px 12px 2px;
    padding:10px 14px;margin:6px 0;font-size:14px;
    border-left:3px solid #534AB7;color:#1a1a2e;
  }
  .chat-label-user{color:#3498db;font-size:11px;font-weight:600;margin-bottom:2px;text-align:right}
  .chat-label-ai  {color:#534AB7;font-size:11px;font-weight:600;margin-bottom:2px}
</style>
""", unsafe_allow_html=True)

ASPECTS = {
    "Scent / Fragrance": ["smell","scent","fragrance","odor","aroma","perfume","stink"],
    "Texture / Feel":    ["texture","feel","feeling","consistency","thick","thin","smooth","silky","greasy"],
    "Effectiveness":     ["work","effective","result","difference","helped","improved","change","noticeable"],
    "Packaging":         ["bottle","pump","packaging","container","lid","leak","dispensed","cap"],
    "Value for Money":   ["price","worth","expensive","cheap","value","cost","money","afford"],
    "Ingredients":       ["ingredient","chemical","natural","organic","sulfate","paraben","gentle","harsh"],
}
CUSTOM_STOPS = {
    "product","bought","used","use","using","one","will","really","also","just","like",
    "get","got","make","made","even","would","could","much","still","little","way",
    "time","back","amazon","ordered","order","received","didn","doesn","wasn","isn"
}
sia = SentimentIntensityAnalyzer()

@st.cache_data(show_spinner=False)
def load_data(path, nrows=50_000):
    df = pd.read_csv(path, nrows=nrows)
    df["text"]      = df["text"].fillna("")
    df["title"]     = df["title"].fillna("")
    df["full_text"] = (df["title"] + " " + df["text"]).str.strip()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["year"]      = df["timestamp"].dt.year
    df["month_str"] = df["timestamp"].dt.to_period("M").astype(str)
    df["text_len"]  = df["text"].str.split().str.len()
    return df

@st.cache_data(show_spinner=False)
def run_sentiment(_df):
    def label(text):
        c = sia.polarity_scores(str(text))["compound"]
        return c, ("Positive" if c >= 0.05 else "Negative" if c <= -0.05 else "Neutral")
    results = _df["full_text"].apply(lambda t: pd.Series(label(t), index=["sentiment_score","sentiment_label"]))
    return pd.concat([_df, results], axis=1)

@st.cache_data(show_spinner=False)
def run_aspect_sentiment(_df, sample=8000):
    rows = []
    s = _df.sample(min(sample, len(_df)), random_state=42)
    for _, r in s.iterrows():
        t = r["full_text"].lower()
        for asp, kws in ASPECTS.items():
            for kw in kws:
                idx = t.find(kw)
                if idx != -1:
                    sc = sia.polarity_scores(t[max(0,idx-60):idx+100])["compound"]
                    rows.append({"aspect":asp,"score":sc,"rating":r["rating"],
                                 "label":"Positive" if sc>=0.05 else "Negative" if sc<=-0.05 else "Neutral"})
                    break
    return pd.DataFrame(rows)

@st.cache_data(show_spinner=False)
def run_lda(_df, n_topics=7, sample=20_000):
    def clean(t):
        t = re.sub(r"[^a-zA-Z\s]", " ", str(t).lower())
        return " ".join(w for w in t.split() if len(w) > 3 and w not in CUSTOM_STOPS)
    docs = _df["full_text"].sample(min(sample, len(_df)), random_state=42).apply(clean)
    vec  = CountVectorizer(max_features=3000, min_df=5, max_df=0.90, ngram_range=(1,2))
    dtm  = vec.fit_transform(docs)
    lda  = LatentDirichletAllocation(n_components=n_topics, max_iter=15,
                                     learning_method="online", random_state=42)
    lda.fit(dtm)
    fn = vec.get_feature_names_out()
    topics = {}
    for i, comp in enumerate(lda.components_):
        top_idx = comp.argsort()[:-13:-1]
        topics[i] = [(fn[j], float(comp[j])) for j in top_idx]
    return topics

def wordcloud_img(text, colormap="Blues"):
    wc = WordCloud(width=700, height=300, background_color="white",
                   colormap=colormap, max_words=80).generate(text)
    buf = BytesIO()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    plt.close()
    return buf

def build_ai_context(df, asp_df):
    pos = (df["sentiment_label"] == "Positive").mean() * 100
    neg = (df["sentiment_label"] == "Negative").mean() * 100
    neu = (df["sentiment_label"] == "Neutral").mean() * 100
    avg_rat = df["rating"].mean()
    verified = df["verified_purchase"].mean() * 100
    yr_min, yr_max = int(df["year"].min()), int(df["year"].max())

    asp_summary = "No aspect data available."
    if not asp_df.empty:
        asp_means = asp_df.groupby("aspect")["score"].mean().sort_values(ascending=False)
        asp_summary = "\n".join(f"  * {asp}: {score:.3f}" for asp, score in asp_means.items())
        asp_summary += f"\n  Best aspect: {asp_means.index[0]}"
        asp_summary += f"\n  Worst aspect: {asp_means.index[-1]}"

    neg_samples = df[df["sentiment_label"]=="Negative"]["text"].dropna().sample(
        min(15, (df["sentiment_label"]=="Negative").sum()), random_state=42).tolist()
    pos_samples = df[df["sentiment_label"]=="Positive"]["text"].dropna().sample(
        min(15, (df["sentiment_label"]=="Positive").sum()), random_state=42).tolist()

    return f"""
You are an expert e-commerce product analyst AI. You have analysed Amazon Beauty & Hair Care reviews.
Use ONLY the data below to answer. Be specific, cite numbers, give actionable recommendations.

=== DATASET OVERVIEW ===
Total reviews : {len(df):,}
Date range    : {yr_min} to {yr_max}
Avg rating    : {avg_rat:.2f} / 5.0
Verified      : {verified:.1f}%

=== SENTIMENT ===
Positive : {pos:.1f}%
Neutral  : {neu:.1f}%
Negative : {neg:.1f}%

=== ASPECT SCORES (VADER compound, higher = more positive) ===
{asp_summary}

=== RATING DISTRIBUTION ===
{df["rating"].value_counts().sort_index().to_string()}

=== SAMPLE NEGATIVE REVIEWS ===
{chr(10).join(f'- {r[:220]}' for r in neg_samples[:10])}

=== SAMPLE POSITIVE REVIEWS ===
{chr(10).join(f'- {r[:220]}' for r in pos_samples[:10])}

Answer questions about this dataset. Be concise and data-driven.
"""

def ask_gemini(question, history, context, api_key):
    try:
        client = google_genai.Client(api_key=api_key)
        history_text = ""
        for turn in history[-6:]:
            role = "User" if turn["role"] == "user" else "Assistant"
            history_text += f"\n{role}: {turn['content']}"
        full_prompt = f"""{context}

=== CONVERSATION SO FAR ==={history_text}

=== NEW QUESTION ===
User: {question}

Answer based on the dataset above. Be helpful, specific, and data-driven.
"""
        response = client.models.generate_content(model="gemini-2.0-flash", contents=full_prompt)
        return response.text
    except Exception as e:
        err = str(e)
        if "API_KEY_INVALID" in err or "400" in err:
            return "Invalid API key. Please paste a valid Gemini key in the sidebar."
        elif "quota" in err.lower() or "429" in err:
            return "Rate limit hit. Wait a moment and try again."
        return f"Gemini error: {err}"

# SIDEBAR
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/a/a9/Amazon_logo.svg", width=120)
    st.markdown("## Configuration")
    data_file = st.text_input("CSV path", value="data/sample_reviews.csv")
    n_rows    = st.slider("Rows to load", 5_000, 100_000, 50_000, step=5_000)
    n_topics  = st.slider("LDA Topics", 4, 12, 7)
    st.markdown("---")
    st.markdown("### Filters")
    year_range = st.slider("Year range", 2015, 2023, (2018, 2023))
    min_rating = st.multiselect("Rating filter", [1,2,3,4,5], default=[1,2,3,4,5])
    st.markdown("---")
    st.markdown("### AI Assistant")
    gemini_key_input = st.text_input(
        "Gemini API Key",
        value=get_gemini_key(),
        type="password",
        help="Get free key: https://aistudio.google.com/app/apikey",
        placeholder="Paste your Gemini API key here"
    )
    if gemini_key_input and gemini_key_input not in ("", "YOUR_NEW_KEY_HERE"):
        st.success("Key loaded")
    else:
        st.warning("Add key to enable AI tab")
        st.markdown("Get free key → [aistudio.google.com](https://aistudio.google.com/app/apikey)")
    st.markdown("---")
    st.caption("Streamlit · VADER · LDA · Gemini AI")

# LOAD DATA
try:
    raw_df = load_data(data_file, n_rows)
except FileNotFoundError:
    st.error(f"File not found: {data_file}")
    st.stop()

with st.spinner("Running sentiment analysis..."):
    df = run_sentiment(raw_df)

df = df[df["year"].between(*year_range) & df["rating"].isin(min_rating)]

st.markdown("# Amazon Review Intelligence Dashboard")
st.markdown(f"**{len(df):,} reviews** · {year_range[0]}–{year_range[1]} · Ratings: {min_rating}")
st.divider()

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview", "🎯 Aspect Analysis", "☁️ Word Clouds",
    "🧩 Topic Modeling", "🔍 Review Explorer", "🤖 AI Assistant"
])

# TAB 1: OVERVIEW
with tab1:
    pos_pct = (df["sentiment_label"]=="Positive").mean()*100
    avg_rat = df["rating"].mean()
    verified_pct = df["verified_purchase"].mean()*100
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Reviews", f"{len(df):,}")
    c2.metric("Positive Sentiment", f"{pos_pct:.1f}%", delta=f"{pos_pct-50:.1f}% vs neutral")
    c3.metric("Avg Star Rating", f"{avg_rat:.2f} ★")
    c4.metric("Verified Purchases", f"{verified_pct:.1f}%")
    col1,col2 = st.columns(2)
    with col1:
        rc = df["rating"].value_counts().sort_index().reset_index()
        rc.columns = ["rating","count"]
        fig = px.bar(rc,x="rating",y="count",color="rating",color_continuous_scale="RdYlGn",
                     labels={"rating":"Stars","count":"Reviews"},title="Rating Distribution")
        fig.update_layout(showlegend=False,height=350)
        st.plotly_chart(fig,use_container_width=True)
    with col2:
        sc = df["sentiment_label"].value_counts().reset_index()
        sc.columns = ["sentiment","count"]
        fig = px.pie(sc,names="sentiment",values="count",color="sentiment",
                     color_discrete_map={"Positive":"#27ae60","Neutral":"#95a5a6","Negative":"#e74c3c"},
                     title="Sentiment Breakdown",hole=0.4)
        fig.update_layout(height=350)
        st.plotly_chart(fig,use_container_width=True)
    monthly = (df.groupby("month_str")
               .agg(avg_score=("sentiment_score","mean"),avg_rating=("rating","mean"),count=("rating","size"))
               .reset_index().sort_values("month_str"))
    monthly = monthly[monthly["month_str"]>=str(year_range[0])]
    fig = make_subplots(specs=[[{"secondary_y":True}]])
    fig.add_trace(go.Scatter(x=monthly["month_str"],y=monthly["avg_score"],
                             name="VADER Score",line=dict(color="#3498db")),secondary_y=False)
    fig.add_trace(go.Scatter(x=monthly["month_str"],y=monthly["avg_rating"],
                             name="Avg Rating",line=dict(color="#e67e22",dash="dash")),secondary_y=True)
    fig.update_layout(title="Monthly Sentiment & Rating Trend",height=350)
    fig.update_yaxes(title_text="VADER Score",secondary_y=False)
    fig.update_yaxes(title_text="Avg Star Rating",secondary_y=True,range=[1,5])
    st.plotly_chart(fig,use_container_width=True)
    if not monthly.empty:
        bm = monthly.loc[monthly["avg_score"].idxmax(),"month_str"]
        wm = monthly.loc[monthly["avg_score"].idxmin(),"month_str"]
        st.markdown(f'<div class="insight-box">Best period: {bm}</div>'
                    f'<div class="warning-box">Watch period: {wm}</div>',unsafe_allow_html=True)

# TAB 2: ASPECT ANALYSIS
with tab2:
    st.subheader("Aspect-Based Sentiment (Beauty / Hair Care)")
    with st.spinner("Extracting aspect sentiments..."):
        asp_df = run_aspect_sentiment(df)
    if asp_df.empty:
        st.warning("No aspect mentions found. Broaden filters.")
    else:
        am = asp_df.groupby("aspect")["score"].mean().reset_index().sort_values("score")
        fig = px.bar(am,x="score",y="aspect",orientation="h",color="score",
                     color_continuous_scale="RdYlGn",
                     labels={"score":"Avg VADER Score","aspect":"Aspect"},
                     title="Average Sentiment by Product Aspect")
        fig.add_vline(x=0,line_dash="dash",line_color="black")
        fig.update_layout(height=400,coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
        col1,col2 = st.columns(2)
        with col1:
            pivot = asp_df.groupby(["aspect","label"]).size().unstack(fill_value=0).reset_index()
            for c in ["Positive","Neutral","Negative"]:
                if c not in pivot.columns: pivot[c]=0
            pl = pivot.melt(id_vars="aspect",value_vars=["Positive","Neutral","Negative"],
                            var_name="Sentiment",value_name="Count")
            fig = px.bar(pl,x="Count",y="aspect",color="Sentiment",orientation="h",barmode="stack",
                         title="Sentiment Count by Aspect",
                         color_discrete_map={"Positive":"#27ae60","Neutral":"#95a5a6","Negative":"#e74c3c"})
            fig.update_layout(height=380)
            st.plotly_chart(fig,use_container_width=True)
        with col2:
            ar = asp_df.groupby("aspect")["rating"].mean().reset_index()
            fig = px.bar(ar.sort_values("rating"),x="rating",y="aspect",orientation="h",
                         color="rating",color_continuous_scale="RdYlGn",range_color=[1,5],
                         title="Avg Star Rating by Aspect",labels={"rating":"Avg Stars"})
            fig.update_layout(height=380,coloraxis_showscale=False)
            st.plotly_chart(fig,use_container_width=True)
        sel = st.selectbox("Drill into an aspect:", asp_df["aspect"].unique())
        sa  = asp_df[asp_df["aspect"]==sel]
        a1,a2,a3 = st.columns(3)
        a1.metric(f"'{sel}' mentions",len(sa))
        a2.metric("Positive",(sa["label"]=="Positive").sum())
        a3.metric("Avg Score",f"{sa['score'].mean():.3f}")

# TAB 3: WORD CLOUDS
with tab3:
    st.subheader("What Customers Talk About")
    cc = st.radio("Show cloud for:",["Positive reviews","Negative reviews","All reviews"],horizontal=True)
    def get_clean(sub):
        txt = " ".join(sub["full_text"].sample(min(5000,len(sub)),random_state=42))
        txt = re.sub(r"[^a-zA-Z\s]"," ",txt.lower())
        return " ".join(w for w in txt.split() if len(w)>3 and w not in CUSTOM_STOPS)
    if cc=="Positive reviews":  sub2=df[df["sentiment_label"]=="Positive"]; cm2="Greens"
    elif cc=="Negative reviews": sub2=df[df["sentiment_label"]=="Negative"]; cm2="Reds"
    else:                        sub2=df; cm2="Blues"
    if len(sub2)<50: st.warning("Not enough reviews.")
    else:
        with st.spinner("Generating word cloud..."): buf=wordcloud_img(get_clean(sub2),cm2)
        st.image(buf,use_container_width=True)
        st.caption(f"From {min(5000,len(sub2)):,} reviews")

# TAB 4: TOPIC MODELING
with tab4:
    st.subheader(f"LDA Topic Modeling ({n_topics} topics)")
    with st.spinner("Running LDA..."): topics=run_lda(df,n_topics=n_topics)
    TL={0:"Product Scent",1:"Hair / Texture",2:"Moisturising",3:"Ingredients",
        4:"Packaging",5:"Price / Value",6:"Effectiveness",7:"Overall Experience",
        8:"Skin Feel",9:"Comparison",10:"Delivery",11:"Gifting"}
    cols2=st.columns(2)
    for i,(tid,ws) in enumerate(topics.items()):
        with cols2[i%2]:
            lbl=TL.get(tid,f"Topic {tid}")
            words,scores=zip(*ws); norm=np.array(scores)/max(scores)
            fig=px.bar(x=list(norm),y=list(words),orientation="h",
                       title=f"Topic {tid+1}: {lbl}",labels={"x":"Weight","y":""},
                       color=list(norm),color_continuous_scale="Teal")
            fig.update_layout(height=280,showlegend=False,coloraxis_showscale=False,
                              margin=dict(l=10,r=10,t=40,b=10))
            fig.update_yaxes(categoryorder="total ascending")
            st.plotly_chart(fig,use_container_width=True)
    st.info("Read each topic's top words to name it, then track sentiment for that theme over time.")

# TAB 5: REVIEW EXPLORER
with tab5:
    st.subheader("Review Explorer")
    col1,col2,col3=st.columns(3)
    sf=col1.selectbox("Sentiment",["All","Positive","Neutral","Negative"])
    rf=col2.multiselect("Stars",[1,2,3,4,5],default=[1,2,3,4,5])
    kw=col3.text_input("Keyword search",placeholder="e.g. packaging, smell...")
    sub3=df.copy()
    if sf!="All": sub3=sub3[sub3["sentiment_label"]==sf]
    if rf:        sub3=sub3[sub3["rating"].isin(rf)]
    if kw:        sub3=sub3[sub3["full_text"].str.contains(kw,case=False,na=False)]
    st.caption(f"Showing {min(200,len(sub3)):,} of {len(sub3):,} reviews")
    dc=["rating","sentiment_label","sentiment_score","verified_purchase","title","text","timestamp"]
    st.dataframe(sub3[dc].head(200).rename(columns={
        "sentiment_label":"sentiment","sentiment_score":"vader_score","verified_purchase":"verified"}),
        use_container_width=True,height=420)
    st.download_button("Download filtered CSV",sub3[dc].to_csv(index=False).encode(),
                       "filtered_reviews.csv","text/csv")

# TAB 6: AI ASSISTANT
with tab6:
    st.subheader("🤖 AI Assistant — Ask anything about your reviews")
    st.caption("Powered by Google Gemini · Grounded in your actual dataset")

    api_key = gemini_key_input.strip()

    if not GEMINI_AVAILABLE:
        st.error("google-genai not installed. Run: pip install google-genai")
        st.stop()

    if not api_key or api_key == "YOUR_NEW_KEY_HERE":
        st.info("""
**To enable the AI Assistant:**
1. Get a free key at [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
2. Paste it in **Gemini API Key** in the sidebar
3. Return to this tab and start asking questions

_Your key is never stored — it only lives in your browser session._
        """)
        st.stop()

    # Suggested questions
    st.markdown("**💡 Suggested questions — click any to ask instantly:**")
    suggestions = [
        "What are the top 3 complaints?",
        "Which aspect needs most improvement?",
        "What do customers love most?",
        "Give 3 actionable recommendations for the product team.",
        "How has sentiment changed over the years?",
        "Which star rating gives most helpful reviews?",
        "What ingredients do customers praise?",
        "Summarise the packaging complaints.",
    ]
    sg_cols = st.columns(4)
    for i, q in enumerate(suggestions):
        with sg_cols[i % 4]:
            if st.button(q, key=f"sg_{i}", use_container_width=True):
                st.session_state.setdefault("ai_msgs", [])
                st.session_state["pending_q"] = q
    st.divider()

    if "ai_msgs" not in st.session_state:
        st.session_state["ai_msgs"] = []

    # Show history
    for msg in st.session_state["ai_msgs"]:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-label-user">You</div>'
                        f'<div class="chat-user">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-label-ai">🤖 AI Analyst</div>'
                        f'<div class="chat-ai">{msg["content"]}</div>', unsafe_allow_html=True)

    # Input form
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input("Ask about the reviews:",
                                   placeholder="e.g. What do customers complain about most?",
                                   label_visibility="collapsed")
        c_send, c_clear = st.columns([5,1])
        submitted = c_send.form_submit_button("Send ➤", use_container_width=True, type="primary")
        cleared   = c_clear.form_submit_button("Clear",  use_container_width=True)

    if cleared:
        st.session_state["ai_msgs"] = []
        st.session_state.pop("ai_context", None)
        st.rerun()

    pending = st.session_state.pop("pending_q", None)
    question = pending or (user_input if submitted and user_input.strip() else None)

    if question:
        if "ai_context" not in st.session_state:
            with st.spinner("Building data context..."):
                asp_ctx = run_aspect_sentiment(df)
                st.session_state["ai_context"] = build_ai_context(df, asp_ctx)

        st.session_state["ai_msgs"].append({"role":"user","content":question})
        st.markdown(f'<div class="chat-label-user">You</div>'
                    f'<div class="chat-user">{question}</div>', unsafe_allow_html=True)

        with st.spinner("🤖 Analysing your reviews..."):
            reply = ask_gemini(question, st.session_state["ai_msgs"][:-1],
                               st.session_state["ai_context"], api_key)

        st.session_state["ai_msgs"].append({"role":"assistant","content":reply})
        st.markdown(f'<div class="chat-label-ai">🤖 AI Analyst</div>'
                    f'<div class="chat-ai">{reply}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.caption("🔒 Your API key is used only in this session and never stored.")
