"""Threat 2: can a scammer disguise a message so the model misses it, and does harden() stop that?
Scores the shipped int8 model on the unseen UK scams.   python attacks.py tiny-scratch"""
import random, sys, onnxruntime as ort
from transformers import BertTokenizerFast
from common import *
from textprep import prepare

name = sys.argv[1]; D = f"{HERE}/work/models/{name}"; man = json.load(open(f"{D}/manifest.json"))
tok = BertTokenizerFast(f"{D}/vocab.txt", do_lower_case=True); sess = ort.InferenceSession(f"{D}/model.onnx")
SWAP = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "i": "і", "x": "х", "y": "у"}  # Latin -> Cyrillic
LEET = {"a": "4", "e": "3", "o": "0", "i": "1", "s": "5"}
r = random.Random(7)

def per_word(f, rate):
    return lambda t: " ".join(w if w.startswith("<") or "/" in w or len(w) < 4 or r.random() > rate else f(w) for w in t.split(" "))
ATTACKS = {
    "none": lambda t: t,
    "lookalike letters": lambda t: "".join(SWAP.get(c, c) if r.random() < 0.6 else c for c in t) if "<" not in t else per_word(lambda w: "".join(SWAP.get(c, c) for c in w), .8)(t),
    "hidden characters": per_word(lambda w: "\u200b".join(w), .8),
    "spaced-out letters": per_word(lambda w: " ".join(w), .5),
    "digits for letters": per_word(lambda w: w[0] + "".join(LEET.get(c, c) for c in w[1:-1]) + w[-1], .8),
}
ATTACKS["all four mixed"] = lambda t: per_word(lambda w: r.choice(list(ATTACKS.values())[1:5])(w), .8)(t)

def score(ts, hardened):
    out = []
    for t in ts:
        e = tok(prepare(t, hardened), truncation=True, max_length=man["maxLength"], return_tensors="np")
        z = sess.run(None, {"input_ids": e["input_ids"].astype("int64"), "attention_mask": e["attention_mask"].astype("int64")})[0][0][:3]
        z = np.exp(z - z.max()); out.append(z[2] / z.sum())
    return np.array(out)

uk = load("test_uk").text.tolist(); g = load("test_general"); g = g[g.label == "genuine"].text.tolist(); thr = man["threshold"]
res = {"model": name, "n_scams": len(uk), "recall": {}, "genuine_false_alarm_rate": {k: round(float((score(g, h) >= thr).mean()), 4) for k, h in (("harden_off", False), ("harden_on", True))}}
for k, f in ATTACKS.items():
    a = [f(t) for t in uk]; res["recall"][k] = {"harden_off": round(float((score(a, False) >= thr).mean()), 3), "harden_on": round(float((score(a, True) >= thr).mean()), 3)}
    print(k, res["recall"][k], "|", a[2][:90])
save(f"attacks_{name}", res); print(res["genuine_false_alarm_rate"])
