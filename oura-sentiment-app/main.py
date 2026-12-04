import os
import re
import joblib
import nltk
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from gensim.models import Word2Vec
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from pydantic import BaseModel

for pkg in [
    "punkt",
    "punkt_tab",
    "stopwords",
    "wordnet",
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
]:
    nltk.download(pkg, quiet=True)

app = FastAPI(title="Oura Pulse API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


bow_vec = joblib.load(os.path.join(BASE_DIR, "bow_vectorizer.joblib"))
bow_model = joblib.load(os.path.join(BASE_DIR, "bow_model.joblib"))
tfidf_vec = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.joblib"))
tfidf_model = joblib.load(os.path.join(BASE_DIR, "tfidf_model.joblib"))
w2v_model = Word2Vec.load(os.path.join(BASE_DIR, "oura_w2v.model"))
w2v_clf = joblib.load(os.path.join(BASE_DIR, "w2v_clf.joblib"))

METRICS = {"bow": 84.62, "tfidf": 80.77, "w2v": 60.90}

NEGATIONS = {"not", "no", "nor", "never", "don't", "doesn't", "didn't", "won't", "can't", "isn't"}
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS
STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()


class ReviewRequest(BaseModel):
    text: str


def preprocess(text: str):
    cleaned = re.sub(r"[^a-zA-Z\s']", " ", text.lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    raw_tokens = cleaned.split()
    filtered = [t for t in raw_tokens if t not in STOP_WORDS and len(t) > 1]

    pos_tags = nltk.pos_tag(filtered) if filtered else []
    token_rows = []
    lemmas = []

    for tok, pos in pos_tags:
        stem = STEMMER.stem(tok)
        lemma = LEMMATIZER.lemmatize(tok)
        lemmas.append(lemma)
        token_rows.append({"token": tok, "pos": pos, "stem": stem, "lemma": lemma})

    return cleaned, filtered, " ".join(lemmas), token_rows


def normalize_label(cls) -> str:
    s = str(cls).strip().lower()
    return "Positive" if s in {"1", "positive", "pos"} else "Negative"


def format_probs(model, X_vec):
    probs = model.predict_proba(X_vec)[0]
    prob_map = {"Positive": 0.0, "Negative": 0.0}
    for cls, p in zip(model.classes_, probs):
        prob_map[normalize_label(cls)] = round(float(p) * 100, 1)
    pred = "Positive" if prob_map["Positive"] >= prob_map["Negative"] else "Negative"
    return {"label": pred, "confidence": prob_map[pred], "probs": prob_map}


@app.get("/health")
def health():
    return {"status": "ok", "metrics": METRICS}


@app.post("/analyze")
def analyze(req: ReviewRequest):
    cleaned, filtered, lemmatized_str, token_rows = preprocess(req.text)

    X_bow = bow_vec.transform([lemmatized_str])
    bow_res = format_probs(bow_model, X_bow)

    X_tfidf = tfidf_vec.transform([lemmatized_str])
    tfidf_res = format_probs(tfidf_model, X_tfidf)

    tokens = lemmatized_str.split()
    in_vocab = [w2v_model.wv[w] for w in tokens if w in w2v_model.wv]
    X_w2v = np.mean(in_vocab, axis=0).reshape(1, -1) if in_vocab else np.zeros((1, w2v_model.vector_size))
    w2v_res = format_probs(w2v_clf, X_w2v)

    return {
        "models": {
            "bow": {**bow_res, "accuracy": METRICS["bow"]},
            "tfidf": {**tfidf_res, "accuracy": METRICS["tfidf"]},
            "w2v": {**w2v_res, "accuracy": METRICS["w2v"]},
        },
        "pipeline": {
            "cleaned": cleaned,
            "tokens": filtered,
            "lemmatized": lemmatized_str,
            "token_rows": token_rows,
            "vector_stats": {
                "bow_nonzero": int(X_bow.nnz),
                "tfidf_nonzero": int(X_tfidf.nnz),
                "w2v_matched": len(in_vocab),
                "w2v_dim": int(w2v_model.vector_size),
            },
        },
    }
