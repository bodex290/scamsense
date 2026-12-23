import json, os, re
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__)); WORK = f"{HERE}/work"; RESULTS = f"{HERE}/../results"
LABELS = ["genuine", "spam", "scam"]
LURES = ["authority", "time/urgency", "need and greed", "kindness", "herd", "dishonesty", "distraction"]


def load(name): return pd.read_csv(f"{WORK}/{name}.csv", keep_default_na=False, na_values=[""])


def pick_threshold(p_val, val, max_fpr=0.01, max_service_fpr=0.05):
    """Lowest threshold that flags at most 1% of genuine personal messages AND at most 5% of service messages
    written from held-out templates. Chosen on validation data only."""
    def need(mask, fpr):
        g = np.sort(p_val[mask]); return np.nextafter(g[int(np.ceil(len(g) * (1 - fpr))) - 1], 2)
    svc = (val.source == "synthetic_val").values; gen = (val.label == "genuine").values & ~svc
    return float(max(0.05, need(gen, max_fpr), need(svc, max_service_fpr)))


def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(float((c - h) / d), 3), round(float((c + h) / d), 3)]


def report(name, score, thr):
    """score(list[str] raw messages) -> P(scam). Evaluated once, on data never used for training or tuning."""
    uk, gen, svc = load("test_uk"), load("test_general"), load("test_service")
    pu, pg, ps = score(uk.text.tolist()), score(gen.text.tolist()), score(svc.text.tolist())
    g = (gen.label == "genuine").values; s = (gen.label == "scam").values; sp = (gen.label == "spam").values
    tp, fp = int((pu >= thr).sum()), int((pg[g] >= thr).sum())
    # Precision depends on the mix of messages; this is for the test mix (all genuine + all UK scams).
    prec, rec = tp / max(1, tp + fp), tp / len(uk)
    out = {"model": name, "threshold": round(thr, 4),
           "uk_scam_recall": round(rec, 3), "uk_scam_recall_ci95": wilson(tp, len(uk)), "uk_scams_n": len(uk),
           "genuine_false_alarm_rate": round(fp / g.sum(), 4), "genuine_false_alarms": fp, "genuine_n": int(g.sum()),
           "precision_on_test_mix": round(prec, 3), "f1_on_test_mix": round(2 * prec * rec / max(1e-9, prec + rec), 3),
           "other_scam_recall": round(float((pg[s] >= thr).mean()), 3), "old_spam_flagged_as_scam": round(float((pg[sp] >= thr).mean()), 3),
           "synthetic_service_false_alarms": f"{int((ps >= thr).sum())}/{len(ps)}",
           "uk_recall_by_type": {k: f"{int((pu[(uk.scam_type == k).values] >= thr).sum())}/{int((uk.scam_type == k).sum())}" for k in sorted(uk.scam_type.unique())}}
    out["_service_flagged"] = [t for t, p in zip(svc.text, ps) if p >= thr]
    return out


def save(key, obj):
    p = f"{RESULTS}/results.json"; d = json.load(open(p)) if os.path.exists(p) else {}
    d[key] = obj; json.dump(d, open(p, "w"), indent=2, ensure_ascii=False)


# The 001 keyword tagger, mapped onto the seven principles so both can be scored on the UCL labels.
RULES = {
    "authority": r"\b(bank|fraud team|hmrc|police|royal mail|dvla|nhs|barclays|hsbc|lloyds|natwest)\b",
    "time/urgency": r"\b(urgent|today|now|immediately|before midnight|within \d+|expires?|last chance)\b",
    "need and greed": r"(\bwon\b|\bwin\b|prize|refund|\d+% in|free|guaranteed|cash)",
    "kindness": r"(new number|hi mum|hi dad)", "herd": r"(join the group|everyone)",
    "dishonesty": r"(don'?t tell|do not tell|keep this between)", "distraction": r"(whatsapp|text me back|telegram)",
}


def lure_scores(pred, true):
    keep = [i for i in range(7) if true[:, i].sum() >= 10]  # too few examples to score otherwise
    per = {LURES[i]: round(float(f1_score(true[:, i], pred[:, i], zero_division=0)), 3) for i in range(7)}
    return {"micro_f1": round(float(f1_score(true, pred, average="micro", zero_division=0)), 3),
            "macro_f1_supported": round(float(np.mean([per[LURES[i]] for i in keep])), 3), "per_lure_f1": per,
            "support": {LURES[i]: int(true[:, i].sum()) for i in range(7)}}


def rule_lures(texts): return np.array([[int(bool(re.search(RULES[l], t, re.I))) for l in LURES] for t in texts])
