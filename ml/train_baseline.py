"""Baselines: the exact model exported in Assessment 001, and the same method retrained on modern scams."""
import sys, numpy as np, onnxruntime as ort
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from common import *

if len(sys.argv) > 1:
    s = ort.InferenceSession(sys.argv[1])
    old = lambda ts: np.array([s.run(None, {"text": np.array([[t.lower()]])})[1][0][1] for t in ts])
    save("001_exported_baseline", report("001 exported word model", old, 0.5))
tr, va = load("train"), load("val")
m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=20000),
                  LogisticRegression(C=10, class_weight="balanced", max_iter=3000)).fit(tr.prep, tr.label)
k = list(m.classes_).index("scam")
from textprep import prepare
score = lambda ts: m.predict_proba([prepare(t) for t in ts])[:, k]
thr = pick_threshold(m.predict_proba(va.prep)[:, k], va.label.values)
save("retrained_baseline", report("TF-IDF retrained on modern scams", score, thr))
uk = load("test_uk"); save("001_rule_tagger_lures", lure_scores(rule_lures(uk.text), uk[LURES].fillna(0).astype(int).values))
d = json.load(open(f"{RESULTS}/results.json"))
for x in d.values(): print(json.dumps(x, indent=1, ensure_ascii=False))
