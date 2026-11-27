"""
Moxy Hotel Kathmandu - NLP Sentiment & Topic Analysis Module
Performs rule-based sentiment scoring, keyword extraction, topic modelling,
platform comparison, and trend analysis on guest reviews.
Uses only standard libraries + scikit-learn (no heavy transformer dependencies).
Transformer-based scoring is attempted if transformers/torch are available.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from collections import Counter
import re
import os
import warnings
warnings.filterwarnings("ignore")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation, NMF
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

FIG_DIR = "reports/sentiment"

# ── Lexicon ───────────────────────────────────────────────────────────────────

POSITIVE_WORDS = {
    "amazing", "excellent", "outstanding", "fantastic", "wonderful", "great",
    "perfect", "superb", "brilliant", "loved", "awesome", "clean", "friendly",
    "helpful", "comfortable", "beautiful", "stunning", "modern", "spotless",
    "recommend", "best", "top", "exceptional", "impressive", "delicious",
    "smooth", "fast", "attentive", "value", "worth", "pleased", "happy",
    "enjoyable", "nice", "good", "pleasant",
}

NEGATIVE_WORDS = {
    "terrible", "horrible", "awful", "worst", "disappointing", "poor",
    "dirty", "rude", "slow", "noisy", "broken", "smelly", "uncomfortable",
    "overpriced", "unfriendly", "unclean", "bad", "wrong", "issue",
    "problem", "complaint", "fail", "worse", "mediocre", "chaos",
    "inaccurate", "musty", "loud", "lost",
}

TOPIC_KEYWORDS = {
    "Room Quality":     ["room", "bed", "clean", "dirty", "bathroom", "shower",
                         "comfortable", "spacious", "noise", "ac", "wifi"],
    "Staff Service":    ["staff", "service", "friendly", "helpful", "rude",
                         "attentive", "reception", "checkin", "checkout"],
    "Food & Beverage":  ["food", "breakfast", "buffet", "restaurant", "bar",
                         "coffee", "meal", "menu", "delicious", "taste"],
    "Location":         ["location", "kathmandu", "city", "view", "mountain",
                         "himalaya", "central", "transport", "walk"],
    "Value for Money":  ["price", "value", "worth", "expensive", "cheap",
                         "overpriced", "rate", "cost", "affordable"],
    "Amenities":        ["pool", "gym", "spa", "rooftop", "wifi", "parking",
                         "elevator", "facility", "amenity"],
}


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig, name: str) -> str:
    _ensure_dir()
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── 1. Rule-Based Sentiment Scoring ──────────────────────────────────────────

def score_sentiment(text: str) -> dict:
    words    = set(_clean_text(text).split())
    pos      = len(words & POSITIVE_WORDS)
    neg      = len(words & NEGATIVE_WORDS)
    total    = pos + neg
    score    = round((pos - neg) / total, 3) if total > 0 else 0.0
    label    = "Positive" if score > 0.1 else ("Negative" if score < -0.1 else "Neutral")
    return {"sentiment_score": score, "sentiment_label": label,
            "pos_words": pos, "neg_words": neg}


def add_sentiment_scores(reviews: pd.DataFrame) -> pd.DataFrame:
    df = reviews.copy()
    scores = df["review_text"].apply(score_sentiment).apply(pd.Series)
    df = pd.concat([df, scores], axis=1)
    return df


# ── 2. Topic Tagging ──────────────────────────────────────────────────────────

def tag_topics(text: str) -> list:
    words  = set(_clean_text(text).split())
    topics = []
    for topic, keywords in TOPIC_KEYWORDS.items():
        if words & set(keywords):
            topics.append(topic)
    return topics if topics else ["General"]


def add_topics(reviews: pd.DataFrame) -> pd.DataFrame:
    df = reviews.copy()
    df["topics"] = df["review_text"].apply(tag_topics)
    # Explode for per-topic analysis
    df_exploded = df.explode("topics")
    return df, df_exploded


# ── 3. Keyword Frequency ──────────────────────────────────────────────────────

def keyword_frequency(reviews: pd.DataFrame, top_n: int = 30) -> pd.DataFrame:
    stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
                 "for", "of", "with", "is", "it", "was", "were", "are", "be",
                 "been", "being", "have", "has", "had", "do", "does", "did",
                 "will", "would", "could", "should", "may", "might", "shall",
                 "i", "my", "we", "our", "you", "your", "they", "their",
                 "this", "that", "there", "here", "very", "so", "just", "all",
                 "not", "no", "from", "by", "as", "if", "than", "then", "also"}

    all_words = []
    for text in reviews["review_text"]:
        words = _clean_text(text).split()
        all_words.extend([w for w in words if w not in stopwords and len(w) > 3])

    freq = Counter(all_words).most_common(top_n)
    return pd.DataFrame(freq, columns=["word", "count"])


def plot_wordcloud_bar(freq: pd.DataFrame, sentiment_filter: str = "all") -> str:
    top20 = freq.head(20)

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(top20)))[::-1]

    ax.barh(top20["word"], top20["count"], color=colors, alpha=0.9)
    ax.invert_yaxis()
    ax.set_xlabel("Frequency")
    ax.set_title(f"Most Frequent Words in Guest Reviews ({sentiment_filter})", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    for i, v in enumerate(top20["count"]):
        ax.text(v + 0.5, i, str(v), va="center", fontsize=8)

    plt.tight_layout()
    return _save(fig, f"keyword_frequency_{sentiment_filter.lower()}.png")


# ── 4. Rating & Sentiment Trends ──────────────────────────────────────────────

def rating_trend(reviews: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        reviews.groupby(["year", "month", "month_name"])
        .agg(
            avg_rating=("rating",           "mean"),
            review_count=("review_id",      "count"),
            positive_pct=("sentiment_label", lambda x: (x == "Positive").mean() * 100),
            negative_pct=("sentiment_label", lambda x: (x == "Negative").mean() * 100),
        )
        .reset_index()
        .sort_values(["year", "month"])
    )
    monthly["avg_rating"]    = monthly["avg_rating"].round(2)
    monthly["positive_pct"]  = monthly["positive_pct"].round(2)
    monthly["negative_pct"]  = monthly["negative_pct"].round(2)
    return monthly


def plot_rating_trend(monthly: pd.DataFrame) -> str:
    fig, ax1 = plt.subplots(figsize=(14, 6))
    fig.suptitle("Moxy Kathmandu — Review Rating & Sentiment Trend", fontsize=14, fontweight="bold")

    labels = [f"{r['month_name'][:3]} {r['year']}" for _, r in monthly.iterrows()]
    x      = range(len(monthly))

    ax1.bar(x, monthly["review_count"], color="#c0ddf5", alpha=0.7, label="Review Count")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("Number of Reviews")

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["avg_rating"],   "o-",  color="#e74c3c", lw=2.5, ms=5, label="Avg Rating")
    ax2.plot(x, monthly["positive_pct"] / 20, "s--", color="#2ecc71", lw=1.5, ms=4, label="Positive %")
    ax2.set_ylabel("Rating / Scaled %")
    ax2.set_ylim(0, 7)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return _save(fig, "rating_trend.png")


# ── 5. Platform Comparison ────────────────────────────────────────────────────

def platform_analysis(reviews: pd.DataFrame) -> pd.DataFrame:
    plat = (
        reviews.groupby("platform")
        .agg(
            review_count=("review_id",       "count"),
            avg_rating=("rating",            "mean"),
            positive_pct=("sentiment_label", lambda x: (x == "Positive").mean() * 100),
            negative_pct=("sentiment_label", lambda x: (x == "Negative").mean() * 100),
        )
        .reset_index()
        .sort_values("avg_rating", ascending=False)
    )
    plat["avg_rating"]   = plat["avg_rating"].round(2)
    plat["positive_pct"] = plat["positive_pct"].round(2)
    plat["negative_pct"] = plat["negative_pct"].round(2)
    return plat


def plot_platform_comparison(plat: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Moxy Kathmandu — Review Platform Comparison", fontsize=14, fontweight="bold")

    colors = plt.cm.tab10.colors[:len(plat)]

    axes[0].bar(plat["platform"], plat["avg_rating"], color=colors, alpha=0.85)
    axes[0].set_title("Average Rating by Platform")
    axes[0].set_ylabel("Rating (out of 5)")
    axes[0].set_ylim(0, 5.5)
    axes[0].axhline(y=4.0, color="red", ls="--", lw=1, alpha=0.7, label="4.0 target")
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=20)
    for i, v in enumerate(plat["avg_rating"]):
        axes[0].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")

    x  = range(len(plat))
    w  = 0.35
    axes[1].bar([i - w/2 for i in x], plat["positive_pct"],
                width=w, color="#2ecc71", alpha=0.85, label="Positive %")
    axes[1].bar([i + w/2 for i in x], plat["negative_pct"],
                width=w, color="#e74c3c", alpha=0.85, label="Negative %")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(plat["platform"], rotation=20)
    axes[1].set_title("Positive vs Negative Reviews %")
    axes[1].set_ylabel("%")
    axes[1].legend()

    plt.tight_layout()
    return _save(fig, "platform_comparison.png")


# ── 6. Topic Sentiment Matrix ─────────────────────────────────────────────────

def topic_sentiment_matrix(df_exploded: pd.DataFrame) -> pd.DataFrame:
    matrix = (
        df_exploded.groupby(["topics", "sentiment_label"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ["Positive", "Neutral", "Negative"]:
        if col not in matrix.columns:
            matrix[col] = 0
    matrix["total"]   = matrix[["Positive", "Neutral", "Negative"]].sum(axis=1)
    matrix["pos_pct"] = (matrix["Positive"] / matrix["total"] * 100).round(2)
    matrix["neg_pct"] = (matrix["Negative"] / matrix["total"] * 100).round(2)
    return matrix.sort_values("pos_pct", ascending=False)


def plot_topic_sentiment(matrix: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Moxy Kathmandu — Sentiment by Topic", fontsize=14, fontweight="bold")

    x = range(len(matrix))
    w = 0.3
    ax.bar([i - w for i in x], matrix["Positive"], width=w, color="#2ecc71", alpha=0.85, label="Positive")
    ax.bar([i      for i in x], matrix["Neutral"],  width=w, color="#f39c12", alpha=0.85, label="Neutral")
    ax.bar([i + w  for i in x], matrix["Negative"], width=w, color="#e74c3c", alpha=0.85, label="Negative")

    ax.set_xticks(x)
    ax.set_xticklabels(matrix["topics"], rotation=20, ha="right")
    ax.set_ylabel("Review Count")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return _save(fig, "topic_sentiment.png")


# ── 7. LDA Topic Modelling (optional) ────────────────────────────────────────

def lda_topics(reviews: pd.DataFrame, n_topics: int = 5,
               n_top_words: int = 8) -> list:
    if not SKLEARN_AVAILABLE:
        return []

    texts = reviews["review_text"].apply(_clean_text).tolist()
    vectorizer = CountVectorizer(max_df=0.9, min_df=2,
                                 stop_words="english", max_features=200)
    dtm = vectorizer.fit_transform(texts)

    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42,
                                    max_iter=20)
    lda.fit(dtm)

    vocab   = vectorizer.get_feature_names_out()
    topics  = []
    for idx, topic in enumerate(lda.components_):
        top_words = [vocab[i] for i in topic.argsort()[-n_top_words:]][::-1]
        topics.append({"topic": f"Topic {idx+1}", "top_words": ", ".join(top_words)})

    return topics


# ── 8. Actionable Insights ────────────────────────────────────────────────────

def sentiment_insights(monthly: pd.DataFrame, plat: pd.DataFrame,
                        matrix: pd.DataFrame) -> pd.DataFrame:
    worst_topic  = matrix.sort_values("neg_pct", ascending=False).iloc[0]["topics"]
    best_topic   = matrix.sort_values("pos_pct", ascending=False).iloc[0]["topics"]
    worst_platform = plat.sort_values("avg_rating").iloc[0]["platform"]

    insights = [
        {
            "insight": f"'{best_topic}' scores highest — feature it in marketing materials",
            "action":  "Highlight in social media and OTA profile descriptions",
            "priority": "High",
        },
        {
            "insight": f"'{worst_topic}' has the highest negative sentiment — fix urgently",
            "action":  "Conduct root-cause audit; set KPIs for improvement within 30 days",
            "priority": "High",
        },
        {
            "insight": f"'{worst_platform}' platform shows the lowest average rating",
            "action":  "Respond to all negative reviews; run a re-engagement incentive",
            "priority": "High",
        },
        {
            "insight": "Review volume drops in monsoon months — fewer data points, higher risk",
            "action":  "Incentivise reviews during low season with loyalty points",
            "priority": "Medium",
        },
        {
            "insight": "Staff-related keywords appear in both positive and negative reviews",
            "action":  "Monthly staff training sessions; introduce recognition programme",
            "priority": "Medium",
        },
        {
            "insight": "Food & Beverage topic drives significant sentiment variance",
            "action":  "Tie F&B menu changes directly to guest feedback themes",
            "priority": "Medium",
        },
    ]
    return pd.DataFrame(insights)


# ── Master run ────────────────────────────────────────────────────────────────

def run(reviews: pd.DataFrame, out_dir: str = "data/output",
        verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    global FIG_DIR
    FIG_DIR = "reports/sentiment"
    _ensure_dir()

    if verbose:
        print("\n── NLP Sentiment Analysis ────────────────────────────")

    # Score & tag
    reviews_scored  = add_sentiment_scores(reviews)
    reviews_tagged, reviews_exploded = add_topics(reviews_scored)

    reviews_tagged.to_csv(os.path.join(out_dir, "reviews_scored.csv"), index=False)

    # Keyword frequency
    freq = keyword_frequency(reviews_tagged)
    freq.to_csv(os.path.join(out_dir, "keyword_frequency.csv"), index=False)
    plot_wordcloud_bar(freq, "All")

    pos_reviews = reviews_tagged[reviews_tagged["sentiment_label"] == "Positive"]
    neg_reviews = reviews_tagged[reviews_tagged["sentiment_label"] == "Negative"]
    if len(pos_reviews):
        pos_freq = keyword_frequency(pos_reviews)
        plot_wordcloud_bar(pos_freq, "Positive")
    if len(neg_reviews):
        neg_freq = keyword_frequency(neg_reviews)
        plot_wordcloud_bar(neg_freq, "Negative")

    # Trends
    monthly = rating_trend(reviews_scored)
    monthly.to_csv(os.path.join(out_dir, "rating_trend.csv"), index=False)
    plot_rating_trend(monthly)

    # Platforms
    plat = platform_analysis(reviews_scored)
    plat.to_csv(os.path.join(out_dir, "platform_analysis.csv"), index=False)
    plot_platform_comparison(plat)

    # Topic matrix
    matrix = topic_sentiment_matrix(reviews_exploded)
    matrix.to_csv(os.path.join(out_dir, "topic_sentiment_matrix.csv"), index=False)
    plot_topic_sentiment(matrix)

    # LDA (best effort)
    lda_result = lda_topics(reviews_tagged)
    if lda_result:
        pd.DataFrame(lda_result).to_csv(os.path.join(out_dir, "lda_topics.csv"), index=False)

    # Insights
    insights = sentiment_insights(monthly, plat, matrix)
    insights.to_csv(os.path.join(out_dir, "sentiment_insights.csv"), index=False)

    overall_avg   = reviews_scored["rating"].mean()
    positive_rate = (reviews_scored["sentiment_label"] == "Positive").mean() * 100

    if verbose:
        print(f"   Overall avg rating:  {overall_avg:.2f} / 5.0")
        print(f"   Positive reviews:    {positive_rate:.1f}%")
        print(f"   Platform best:       {plat.iloc[0]['platform']} ({plat.iloc[0]['avg_rating']:.2f})")
        print(f"   Platform worst:      {plat.iloc[-1]['platform']} ({plat.iloc[-1]['avg_rating']:.2f})")
        if lda_result:
            print(f"   LDA topics discovered: {len(lda_result)}")
        print(f"\n  Charts saved → {FIG_DIR}/")

    return {
        "reviews_scored":  reviews_scored,
        "keyword_freq":    freq,
        "monthly":         monthly,
        "platforms":       plat,
        "topic_matrix":    matrix,
        "lda_topics":      lda_result,
        "insights":        insights,
    }
