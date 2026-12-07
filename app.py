"""
================================================================================
 TweetLens — Twitter / X Sentiment Analysis with Streamlit
================================================================================
 A complete, ready-to-run AI/ML application that classifies tweets as
 Positive, Negative or Neutral and visualises the results interactively.

 Run it:
     pip install -r requirements.txt
     streamlit run app.py

 What it does
 ------------
 1. Takes a search query / keyword / hashtag from the sidebar.
 2. Loads tweets from ONE of three sources:
      a) Sample data   - built-in realistic demo tweets (no keys needed)
      b) CSV upload    - your own file with a 'text' column
      c) Real X API    - live tweets via Tweepy (needs a Bearer Token)
 3. Classifies sentiment with:
      - Basic model    : VADER (rule/lexicon) with TextBlob fallback  [fast]
      - Advanced model : DistilBERT via Hugging Face Transformers     [accurate]
 4. Shows: sentiment distribution %, pie chart, bar chart, time-series trend,
    word cloud + frequent-term chart, top positive / negative tweets, and a
    filterable data table with CSV download.

 Required libraries (also saved as requirements.txt — see bottom of header)
 --------------------------------------------------------------------------
   streamlit, pandas, numpy, plotly, matplotlib, wordcloud,
   textblob, vaderSentiment, transformers, torch, tweepy, python-dotenv

 --------------------------------------------------------------------------------
 requirements.txt  (copy everything between the dashed lines into a file
                    named requirements.txt next to app.py)
 --------------------------------------------------------------------------------
 streamlit==1.39.0
 pandas==2.2.2
 numpy==1.26.4
 plotly==5.24.1
 matplotlib==3.9.2
 wordcloud==1.9.3
 textblob==0.19.0
 vaderSentiment==3.3.2
 transformers==4.44.2
 torch==2.4.1
 tweepy==4.14.0
 python-dotenv==1.0.1
 --------------------------------------------------------------------------------

 Real Twitter / X API setup (optional)
 -------------------------------------
 1. Go to https://developer.x.com and create a Project + App.
 2. Copy the BEARER TOKEN (Keys and Tokens tab).
 3. Either paste it in the sidebar, or create a .env file with:
        TWITTER_BEARER_TOKEN=your_token_here
 4. In the sidebar choose "Real-time (X API)" and click Run Analysis.
    Note: the free X API tier has strict rate limits (HTTP 429). If you hit
    them, the app shows a friendly message and falls back to sample data.

 Author: TweetLens example project  |  License: MIT
================================================================================
"""

# ---------------------------------------------------------------------------
# 1. IMPORTS — optional heavy libraries are imported defensively so the app
#    still starts (with clear warnings) if something is missing.
# ---------------------------------------------------------------------------
import os
import re
import random
from collections import Counter
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# dotenv is optional — only used to read TWITTER_BEARER_TOKEN from a .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# --- Basic NLP: VADER first, TextBlob as fallback -------------------------
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER = SentimentIntensityAnalyzer()
    HAS_VADER = True
except ImportError:
    VADER, HAS_VADER = None, False

try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except ImportError:
    HAS_TEXTBLOB = False

# --- Word cloud (optional; a bar chart is shown instead if missing) --------
try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False

# --- Tweepy for the real X API (optional) ----------------------------------
try:
    import tweepy
    HAS_TWEEPY = True
except ImportError:
    HAS_TWEEPY = False


# ---------------------------------------------------------------------------
# 2. CONSTANTS & PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(page_title="TweetLens — X Sentiment Analyser",
                   page_icon="🐦", layout="wide")

SENTIMENT_COLOURS = {"Positive": "#00BA7C", "Negative": "#F4212E",
                     "Neutral": "#FFAD1F"}

STOPWORDS = set("""
a an the and or but if for to of in on at by with is are was were be been
have has had do does did will would could should can this that these those
i you he she it we they my your his her its our their me him us them what
which who how when where why all any more most other some no nor not only
so than too very just now as from up down out about into after rt https
http www com amp
""".split())


# ---------------------------------------------------------------------------
# 3. TEXT PRE-PROCESSING
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalise a tweet for analysis: strip URLs/mentions, keep words."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"https?://\S+", "", text)        # URLs
    text = re.sub(r"@\w+", "", text)                # @mentions
    text = text.replace("#", "")                    # keep hashtag word
    text = re.sub(r"[^A-Za-z0-9'!?. ]+", " ", text) # punctuation noise
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# 4. SENTIMENT MODELS
# ---------------------------------------------------------------------------
def analyse_basic(text: str, threshold: float = 0.05) -> dict:
    """
    Basic model — VADER lexicon rules (handles slang, caps, '!!!', emoji).
    Falls back to TextBlob polarity, then to Neutral if neither is installed.
    Returns dict(label, compound in [-1, 1], confidence in [0, 1]).
    """
    cleaned = clean_text(text)
    if HAS_VADER:
        compound = VADER.polarity_scores(cleaned)["compound"]
    elif HAS_TEXTBLOB:
        compound = float(TextBlob(cleaned).sentiment.polarity)
    else:
        return {"label": "Neutral", "compound": 0.0, "confidence": 0.0}

    if compound > threshold:
        label = "Positive"
    elif compound < -threshold:
        label = "Negative"
    else:
        label = "Neutral"
    confidence = abs(compound) if label != "Neutral" else 1 - abs(compound)
    return {"label": label, "compound": round(float(compound), 4),
            "confidence": round(float(confidence), 4)}


@st.cache_resource(show_spinner="Loading DistilBERT (first run downloads ~260 MB)…")
def load_transformer_pipeline():
    """
    Advanced model — fine-tuned DistilBERT for sentiment
    (distilbert-base-uncased-finetuned-sst-2-english).
    Cached with st.cache_resource so it loads only once per session.
    Returns None (with a warning) if transformers/torch are unavailable.
    """
    try:
        from transformers import pipeline
        return pipeline("sentiment-analysis",
                        model="distilbert-base-uncased-finetuned-sst-2-english",
                        truncation=True)
    except Exception as exc:  # ImportError, OSError (no internet), etc.
        st.warning(f"DistilBERT unavailable ({exc}). Falling back to VADER.")
        return None


def analyse_advanced(text: str, nlp, threshold: float = 0.05) -> dict:
    """
    Advanced model — DistilBERT outputs POSITIVE/NEGATIVE + probability.
    Low-confidence predictions (< 0.60) are mapped to Neutral so we always
    return the same 3-class scheme as the basic model.
    """
    if nlp is None:                       # graceful fallback
        return analyse_basic(text, threshold)
    try:
        result = nlp(clean_text(text)[:512])[0]   # 512-token model limit
        score = float(result["score"])
        if score < 0.60:
            return {"label": "Neutral", "compound": 0.0, "confidence": score}
        compound = score if result["label"] == "POSITIVE" else -score
        label = "Positive" if compound > 0 else "Negative"
        return {"label": label, "compound": round(compound, 4),
                "confidence": round(score, 4)}
    except Exception as exc:
        st.error(f"Transformer inference failed: {exc}")
        return analyse_basic(text, threshold)


def analyse_dataframe(df: pd.DataFrame, model: str, threshold: float) -> pd.DataFrame:
    """Apply the selected model to every row; add sentiment columns."""
    nlp = load_transformer_pipeline() if model == "advanced" else None
    fn = (lambda t: analyse_advanced(t, nlp, threshold)) if model == "advanced" \
        else (lambda t: analyse_basic(t, threshold))
    results = [fn(t) for t in df["text"].fillna("")]
    df = df.copy()
    df["sentiment"] = [r["label"] for r in results]
    df["compound"] = [r["compound"] for r in results]
    df["confidence"] = [r["confidence"] for r in results]
    return df


# ---------------------------------------------------------------------------
# 5. DATA SOURCES  (sample / CSV / real X API)
# ---------------------------------------------------------------------------
SAMPLE_USERS = [("Maya Chen", "maya_builds"), ("James Rivera", "jrivera"),
                ("Priya Patel", "priya_codes"), ("Sofia Nguyen", "sofia_ai"),
                ("Noah Kim", "noahkim"), ("Zara Ahmed", "zara_ahmed"),
                ("Elena Rossi", "elena_r"), ("Lucas Meyer", "lmeyer")]


def generate_sample_tweets(query: str, n: int, days: int = 7) -> pd.DataFrame:
    """Create realistic demo tweets about the query (no API key required)."""
    q = query.strip() or "AI"
    tag = "#" + re.sub(r"[^A-Za-z0-9]", "", q)
    positive = [f"Absolutely loving {q} right now — a genuine breakthrough, outstanding quality! {tag}",
                f"{q} just keeps getting better. Incredible, impressive and so helpful.",
                f"Huge win for {q} today. Brilliant execution, highly recommend!",
                f"So excited about the future of {q}. Innovative, fast and reliable.",
                f"Wow — {q} exceeded every expectation. Amazing experience, thank you!",
                f"The new {q} update is fantastic: smooth, powerful, a total game-changer."]
    negative = [f"Really disappointed with {q}. Slow, buggy and frustrating — fix this.",
                f"{q} has serious problems: errors everywhere, worst experience in months.",
                f"{q} crashed again. Unreliable and annoying, losing trust fast.",
                f"Terrible update from {q} — it made everything worse. Roll this back.",
                f"Concerned about {q}: misleading claims and growing risk for users.",
                f"Not good enough, {q}. Weak results, another failure, users are angry."]
    neutral = [f"Watching developments around {q}. Waiting for more details. {tag}",
               f"{q} announced an update for next week. Changelog is on their site.",
               f"Report: {q} usage numbers published this morning; analysts reviewing.",
               f"Does anyone have a link to the official {q} documentation?",
               f"{q} event starts at 6pm — three panels and a Q&A session.",
               f"Comparing {q} with alternatives. Collecting benchmarks this week."]
    pool = positive * 4 + negative * 3 + neutral * 3   # ~40/30/30 mix
    now = datetime.now()
    rows = []
    for _ in range(n):
        name, handle = random.choice(SAMPLE_USERS)
        created = now - timedelta(days=random.uniform(0, days),
                                  hours=random.uniform(0, 23))
        rows.append({"username": name, "handle": handle,
                     "created_at": created, "text": random.choice(pool),
                     "likes": random.randint(0, 900),
                     "retweets": random.randint(0, 250)})
    return pd.DataFrame(rows).sort_values("created_at", ascending=False)


def load_csv(uploaded_file) -> pd.DataFrame:
    """
    Load a user CSV. Required: a text-like column
    (text / tweet / content / message). Optional: created_at, username,
    likes, retweets. Raises ValueError with a human-readable message.
    """
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        raise ValueError(f"Could not read that file as CSV: {exc}") from exc
    df.columns = [c.lower().strip() for c in df.columns]
    text_col = next((c for c in ("text", "tweet", "content", "message")
                     if c in df.columns), None)
    if text_col is None:
        raise ValueError("No text column found. Your CSV needs a column "
                         "named text, tweet, content or message.")
    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str)
    out["username"] = df.get("username", df.get("user", "csv_user"))
    out["handle"] = df.get("handle", df.get("screen_name", "csv_user"))
    out["likes"] = pd.to_numeric(df.get("likes", 0), errors="coerce").fillna(0)
    out["retweets"] = pd.to_numeric(df.get("retweets", 0), errors="coerce").fillna(0)
    date_col = next((c for c in ("created_at", "date", "timestamp")
                     if c in df.columns), None)
    out["created_at"] = (pd.to_datetime(df[date_col], errors="coerce")
                         if date_col else pd.NaT)
    out["created_at"] = out["created_at"].fillna(datetime.now())
    return out.dropna(subset=["text"])


def fetch_tweets_from_api(query: str, n: int, bearer_token: str) -> pd.DataFrame:
    """
    Fetch live tweets with Tweepy (X API v2 recent search).
    Raises RuntimeError with guidance on auth / rate-limit failures.
    """
    if not HAS_TWEEPY:
        raise RuntimeError("tweepy is not installed — run: pip install tweepy")
    if not bearer_token:
        raise RuntimeError("No Bearer Token. Paste one in the sidebar or set "
                           "TWITTER_BEARER_TOKEN in a .env file.")
    client = tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=True)
    try:
        resp = client.search_recent_tweets(
            query=f"{query} -is:retweet lang:en",
            max_results=min(max(n, 10), 100),          # API allows 10–100/call
            tweet_fields=["created_at", "public_metrics", "author_id"],
            expansions=["author_id"], user_fields=["username", "name"])
    except tweepy.Unauthorized:
        raise RuntimeError("401 Unauthorized — check your Bearer Token.")
    except tweepy.TooManyRequests:
        raise RuntimeError("429 Rate limit hit (common on the free tier). "
                           "Wait 15 minutes or use Sample/CSV mode.")
    except tweepy.TweepyException as exc:
        raise RuntimeError(f"X API error: {exc}") from exc

    if not resp or not resp.data:
        raise RuntimeError("The API returned no tweets for that query.")
    users = {u.id: u for u in (resp.includes.get("users", []) if resp.includes else [])}
    rows = []
    for tw in resp.data:
        user = users.get(tw.author_id)
        m = tw.public_metrics or {}
        rows.append({"username": user.name if user else "unknown",
                     "handle": user.username if user else "unknown",
                     "created_at": tw.created_at, "text": tw.text,
                     "likes": m.get("like_count", 0),
                     "retweets": m.get("retweet_count", 0)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. VISUALISATION HELPERS (Plotly + Matplotlib word cloud)
# ---------------------------------------------------------------------------
def chart_pie(counts: pd.Series) -> go.Figure:
    fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.45,
                           marker_colors=[SENTIMENT_COLOURS[s] for s in counts.index],
                           textinfo="label+percent"))
    fig.update_layout(title="Sentiment distribution", height=360,
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


def chart_bar(counts: pd.Series) -> go.Figure:
    fig = px.bar(x=counts.index, y=counts.values, color=counts.index,
                 color_discrete_map=SENTIMENT_COLOURS,
                 labels={"x": "Sentiment", "y": "Tweets"},
                 title="Tweets by sentiment category")
    fig.update_layout(height=360, showlegend=False)
    return fig


def chart_timeseries(df: pd.DataFrame) -> go.Figure:
    """Daily tweet counts per sentiment + average polarity line."""
    daily = (df.assign(day=df["created_at"].dt.normalize())
               .groupby(["day", "sentiment"]).size().unstack(fill_value=0)
               .reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0))
    fig = go.Figure()
    for sentiment in daily.columns:
        fig.add_trace(go.Scatter(x=daily.index, y=daily[sentiment],
                                 mode="lines+markers", name=sentiment,
                                 line=dict(color=SENTIMENT_COLOURS[sentiment], width=3)))
    fig.update_layout(title="Sentiment trend over time", height=360,
                      xaxis_title="Date", yaxis_title="Tweets per day",
                      hovermode="x unified")
    return fig


def word_frequencies(df: pd.DataFrame, query: str, top_n: int = 25) -> Counter:
    q_words = set(clean_text(query).lower().split())
    counts: Counter = Counter()
    for text in df["text"]:
        for word in clean_text(str(text)).lower().split():
            if len(word) >= 3 and word not in STOPWORDS and word not in q_words:
                counts[word] += 1
    return Counter(dict(counts.most_common(top_n)))


def chart_wordcloud(freq: Counter):
    """Matplotlib figure with a WordCloud built from term frequencies."""
    wc = WordCloud(width=900, height=380, background_color="#0E1117",
                   colormap="viridis").generate_from_frequencies(freq)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    return fig


def chart_frequent_terms(freq: Counter) -> go.Figure:
    terms = pd.DataFrame(freq.most_common(15), columns=["term", "count"])
    fig = px.bar(terms.sort_values("count"), x="count", y="term",
                 orientation="h", title="Most frequent terms",
                 color="count", color_continuous_scale="Tealgrn")
    fig.update_layout(height=360, coloraxis_showscale=False)
    return fig


# ---------------------------------------------------------------------------
# 7. SIDEBAR — query, data-source toggle, model selection, API key
# ---------------------------------------------------------------------------
st.title("🐦 TweetLens — Twitter / X Sentiment Analysis")
st.caption("AI/ML sentiment classification with Streamlit, VADER/TextBlob "
           "and Hugging Face DistilBERT.")

with st.sidebar:
    st.header("⚙️ Controls")

    query = st.text_input("Search query / keyword / hashtag",
                          value="#AI", placeholder="e.g. OpenAI, Tesla, #Climate")

    st.subheader("Data source")
    data_mode = st.radio("Choose where tweets come from:",
                         ["Sample data", "CSV upload", "Real-time (X API)"],
                         help="Sample data needs no API key. Real-time uses "
                              "your X Bearer Token via Tweepy.")
    uploaded = None
    bearer_token = os.getenv("TWITTER_BEARER_TOKEN", "")
    if data_mode == "CSV upload":
        uploaded = st.file_uploader("Upload a CSV with a 'text' column",
                                    type=["csv"])
        st.download_button("⬇ Download a sample CSV",
                           generate_sample_tweets("AI", 30).to_csv(index=False),
                           "sample_tweets.csv", "text/csv")
    if data_mode == "Real-time (X API)":
        bearer_token = st.text_input("X API Bearer Token", value=bearer_token,
                                     type="password",
                                     help="developer.x.com → your App → "
                                          "Keys and Tokens → Bearer Token")
        st.info("Free-tier rate limits apply. On error the app falls back "
                "to sample data so you can keep exploring.")

    st.subheader("Model")
    model_label = st.radio("Sentiment model:",
                           ["Basic — VADER / TextBlob (fast)",
                            "Advanced — DistilBERT (accurate)"])
    model = "advanced" if model_label.startswith("Advanced") else "basic"
    threshold = st.slider("Neutral threshold (|compound|)",
                          0.0, 0.30, 0.05, 0.01,
                          help="Scores inside ±threshold count as Neutral.")

    st.subheader("Parameters")
    n_tweets = st.slider("Number of tweets", 25, 500, 150, 25)
    run = st.button("▶ Run analysis", type="primary", use_container_width=True)
    st.divider()
    st.markdown("**Install & run**\n"
                "1. pip install -r requirements.txt\n"
                "2. streamlit run app.py")


# ---------------------------------------------------------------------------
# 8. MAIN PIPELINE — load → analyse → visualise (with error handling)
# ---------------------------------------------------------------------------
if run or "df" not in st.session_state:
    df = None
    with st.spinner("Loading tweets…"):
        try:
            if data_mode == "CSV upload":
                if uploaded is None:
                    st.warning("Upload a CSV first — showing sample data meanwhile.")
                    df = generate_sample_tweets(query, n_tweets)
                else:
                    df = load_csv(uploaded)
            elif data_mode == "Real-time (X API)":
                try:
                    df = fetch_tweets_from_api(query, n_tweets, bearer_token)
                    st.success(f"Fetched {len(df)} live tweets from the X API.")
                except RuntimeError as err:
                    st.error(str(err))
                    st.info("Falling back to sample data.")
                    df = generate_sample_tweets(query, n_tweets)
            else:
                df = generate_sample_tweets(query, n_tweets)
        except ValueError as err:                      # bad CSV, etc.
            st.error(str(err))
        except Exception as err:                       # last-resort guard
            st.error(f"Unexpected error while loading data: {err}")

    if df is not None and not df.empty:
        with st.spinner(f"Analysing {len(df)} tweets with the {model} model…"):
            df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
            st.session_state["df"] = analyse_dataframe(df, model, threshold)
    elif df is not None:
        st.warning("No tweets found — try a different query or data source.")

df = st.session_state.get("df")
if df is None or df.empty:
    st.stop()

# --- 8a. KPI metrics: distribution percentages ----------------------------
counts = df["sentiment"].value_counts()
total = len(df)
pct = {s: counts.get(s, 0) / total * 100 for s in SENTIMENT_COLOURS}
c1, c2, c3, c4 = st.columns(4)
c1.metric("Tweets analysed", f"{total:,}")
c2.metric("🟢 Positive", f"{pct['Positive']:.1f}%", f"{counts.get('Positive', 0)} tweets")
c3.metric("🔴 Negative", f"{pct['Negative']:.1f}%", f"{counts.get('Negative', 0)} tweets")
c4.metric("🟡 Neutral", f"{pct['Neutral']:.1f}%", f"{counts.get('Neutral', 0)} tweets")
st.caption(f"Average polarity (compound): {df['compound'].mean():+.3f}  •  "
           f"Model: {model_label}  •  Query: {query}")

# --- 8b. Charts: pie + bar, then time-series ------------------------------
left, right = st.columns(2)
left.plotly_chart(chart_pie(counts), use_container_width=True)
right.plotly_chart(chart_bar(counts), use_container_width=True)

if df["created_at"].notna().sum() > 1 and df["created_at"].dt.normalize().nunique() > 1:
    st.plotly_chart(chart_timeseries(df), use_container_width=True)
else:
    st.info("Time-series hidden: timestamps are missing or cover a single day.")

# --- 8c. Word cloud + frequent terms --------------------------------------
st.subheader("What people are saying — frequent terms")
freq = word_frequencies(df, query)
if freq:
    wc_col, bar_col = st.columns([3, 2])
    if HAS_WORDCLOUD:
        wc_col.pyplot(chart_wordcloud(freq))
    else:
        wc_col.info("Install wordcloud (pip install wordcloud) for the cloud view.")
    bar_col.plotly_chart(chart_frequent_terms(freq), use_container_width=True)

# --- 8d. Top positive / negative tweets -----------------------------------
st.subheader("Top tweets by sentiment")
pos_col, neg_col = st.columns(2)
with pos_col:
    st.markdown("**🟢 Most positive**")
    for _, row in df.nlargest(5, "compound").iterrows():
        st.success(f"@{row['handle']} · score {row['compound']:+.2f}\n\n{row['text']}")
with neg_col:
    st.markdown("**🔴 Most negative**")
    for _, row in df.nsmallest(5, "compound").iterrows():
        st.error(f"@{row['handle']} · score {row['compound']:+.2f}\n\n{row['text']}")

# --- 8e. Try a single tweet -------------------------------------------------
st.divider()
st.subheader("Try it yourself")
user_text = st.text_input("Type any sentence to classify:",
                          "I absolutely love this — brilliant work!")
if user_text:
    single = (analyse_advanced(user_text, load_transformer_pipeline(), threshold)
              if model == "advanced" else analyse_basic(user_text, threshold))
    st.write(f"**{single['label']}**  ·  compound {single['compound']:+.3f}  ·  "
             f"confidence {single['confidence']:.0%}")

# --- 8f. Filterable table + download ---------------------------------------
st.subheader("All analysed tweets")
filter_label = st.multiselect("Filter by sentiment:",
                              list(SENTIMENT_COLOURS), default=list(SENTIMENT_COLOURS))
view = df[df["sentiment"].isin(filter_label)]
st.dataframe(view[["created_at", "username", "handle", "text",
                   "sentiment", "compound", "confidence", "likes", "retweets"]],
             use_container_width=True, hide_index=True)
st.download_button("⬇ Download results as CSV",
                   view.to_csv(index=False).encode("utf-8"),
                   "sentiment_results.csv", "text/csv")

# ---------------------------------------------------------------------------
# Troubleshooting quick reference
#   ModuleNotFoundError      -> pip install -r requirements.txt
#   401 Unauthorized         -> wrong/expired Bearer Token (regenerate it)
#   429 Too Many Requests    -> wait 15 min or use Sample/CSV mode
#   DistilBERT slow on CPU   -> reduce tweet count, or use the Basic model
#   WordCloud build error    -> pip install --upgrade pip wheel, then retry
#   Port 8501 in use         -> streamlit run app.py --server.port 8502
# ---------------------------------------------------------------------------
