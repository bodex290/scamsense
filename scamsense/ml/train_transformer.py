"""Fine-tune a small transformer with two outputs in one head, then export to ONNX and quantise to int8.

logits[0:3] = genuine / spam / scam (softmax);  logits[3:10] = seven persuasion tactics (sigmoid, scams only)

  python train_transformer.py --model tiny                                   # from scratch, CPU, pipeline test
  python train_transformer.py --model nreimers/MiniLM-L6-H384-uncased
  python train_transformer.py --model distilbert-base-uncased
"""
import argparse, hashlib, shutil, time, torch, torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig, BertForSequenceClassification, BertTokenizerFast, set_seed
from common import *
from textprep import prepare

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="tiny"); ap.add_argument("--epochs", type=int); ap.add_argument("--lr", type=float); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args(); tiny = a.model == "tiny"; set_seed(a.seed); MAXLEN = 96
short = {"tiny": "tiny-scratch", "nreimers/MiniLM-L6-H384-uncased": "minilm-l6", "distilbert-base-uncased": "distilbert"}.get(a.model, a.model.split("/")[-1])
OUT = f"{HERE}/work/models/{short}"; os.makedirs(OUT, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
tr, va = load("train"), load("val")
# "Hi Mum" scams are under 1% of the corpus but among the most relevant to APP fraud, so they are repeated.
fam = tr[tr.scam_type == "hey mum/dad"]; tr = pd.concat([tr] + [fam] * 9, ignore_index=True)

if tiny:
    from tokenizers import BertWordPieceTokenizer
    t = BertWordPieceTokenizer(lowercase=True); t.train_from_iterator(tr.prep, vocab_size=8000, min_frequency=2); t.save_model(OUT)
    tok = BertTokenizerFast(f"{OUT}/vocab.txt", do_lower_case=True)
    model = BertForSequenceClassification(BertConfig(vocab_size=tok.vocab_size, hidden_size=128, num_hidden_layers=2, num_attention_heads=2, intermediate_size=512, max_position_embeddings=128, num_labels=10))
else:
    tok = AutoTokenizer.from_pretrained(a.model); model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=10)
model.to(dev)

def batches(d, size, shuffle):
    idx = np.random.permutation(len(d)) if shuffle else np.arange(len(d))
    if shuffle:  # group similar lengths to save padding
        L = d.prep.str.len().values; idx = np.concatenate([c[np.argsort(L[c])] for c in np.array_split(idx, max(1, len(idx) // (size * 40)))])
        b = [idx[i:i + size] for i in range(0, len(idx), size)]; np.random.shuffle(b); return b
    return [idx[i:i + size] for i in range(0, len(idx), size)]

Y = torch.tensor(tr.label.map(LABELS.index).values); T = torch.tensor(tr[LURES].fillna(0).values, dtype=torch.float)
freq = torch.bincount(Y, minlength=3).float(); w = (freq.sum() / (3 * freq)).sqrt().to(dev)
pos = T[Y == 2].mean(0).clamp(min=0.01); pw = ((1 - pos) / pos).sqrt().clamp(max=6).to(dev)
E, lr, bs = a.epochs or (8 if tiny else 3), a.lr or (6e-4 if tiny else 4e-5), 32
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01); steps = E * (len(tr) // bs + 1)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 5, pct_start=0.1)
enc = lambda ts: tok(ts, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")

def logits(prepped):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(prepped), 128):
            x = enc(prepped[i:i + 128]).to(dev); out.append(model(input_ids=x.input_ids, attention_mask=x.attention_mask).logits.float().cpu())
    return torch.cat(out).numpy()
softmax = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)

t0 = time.time()
for ep in range(E):
    model.train(); tot = 0
    for b in batches(tr, bs, True):
        x = enc(tr.prep.values[b].tolist()).to(dev); y = Y[b].to(dev); l = T[b].to(dev)
        with torch.autocast(dev, enabled=dev == "cuda"):
            z = model(input_ids=x.input_ids, attention_mask=x.attention_mask).logits
        z = z.float(); loss = F.cross_entropy(z[:, :3], y, weight=w, label_smoothing=0.05); m = y == 2
        if m.any(): loss = loss + F.binary_cross_entropy_with_logits(z[m, 3:], l[m], pos_weight=pw)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1); opt.step(); sch.step(); tot += loss.item()
    pv = softmax(logits(va.prep.tolist())[:, :3]); print(f"epoch {ep+1}/{E} loss {tot/len(tr)*bs:.3f} val acc {(pv.argmax(1)==va.label.map(LABELS.index).values).mean():.4f} {time.time()-t0:.0f}s", flush=True)

# ---- export: float ONNX, then int8 ----
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort
model.cpu().eval(); x = enc(["a test message", "another slightly longer test message"])
class Wrap(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, input_ids, attention_mask): return s.m(input_ids=input_ids, attention_mask=attention_mask).logits
B, S = torch.export.Dim("batch", max=512), torch.export.Dim("seq", max=128)
torch.onnx.export(Wrap(model), (x.input_ids, x.attention_mask), f"{OUT}/model_fp32.onnx", input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  dynamic_shapes={"input_ids": {0: B, 1: S}, "attention_mask": {0: B, 1: S}}, dynamo=True, external_data=False)
import onnx; g = onnx.load(f"{OUT}/model_fp32.onnx"); del g.graph.value_info[:]; onnx.save(g, f"{OUT}/model_clean.onnx")
quantize_dynamic(f"{OUT}/model_clean.onnx", f"{OUT}/model.onnx", weight_type=QuantType.QInt8); os.remove(f"{OUT}/model_clean.onnx")
if not tiny: open(f"{OUT}/vocab.txt", "w", encoding="utf-8").write("\n".join(sorted(tok.get_vocab(), key=tok.get_vocab().get)) + "\n")
so = ort.SessionOptions(); so.intra_op_num_threads = 1; sess = ort.InferenceSession(f"{OUT}/model.onnx", so)

def int8(prepped):
    out = []
    for p in prepped:
        e = tok(p, truncation=True, max_length=MAXLEN, return_tensors="np"); out.append(sess.run(None, {"input_ids": e["input_ids"].astype("int64"), "attention_mask": e["attention_mask"].astype("int64")})[0][0])
    return np.array(out)

# Everything below scores the int8 file that ships, not the training checkpoint.
zv = int8(va.prep.tolist()); pv = softmax(zv[:, :3])[:, 2]; thr = pick_threshold(pv, va)
Tv = va[LURES].fillna(0).values.astype(int); sm = (va.label == "scam").values; sg = 1 / (1 + np.exp(-zv[:, 3:]))
lthr = [float(max(np.arange(0.2, 0.85, 0.05), key=lambda c: f1_score(Tv[sm, i], sg[sm, i] >= c, zero_division=0))) for i in range(7)]
res = report(short, lambda ts: softmax(int8([prepare(t) for t in ts])[:, :3])[:, 2], thr)
uk = load("test_uk"); zu = int8(uk.prep.tolist()); res["lures"] = lure_scores((1 / (1 + np.exp(-zu[:, 3:])) >= np.array(lthr)).astype(int), uk[LURES].fillna(0).astype(int).values)
fp = logits(uk.prep.tolist()); res["int8_vs_fp32_label_agreement_uk"] = round(float((fp[:, :3].argmax(1) == zu[:, :3].argmax(1)).mean()), 4)
lat = []
for t in uk.prep.tolist()[:300]:
    s = time.perf_counter(); int8([t]); lat.append((time.perf_counter() - s) * 1000)
res.update(parameters=sum(p.numel() for p in model.parameters()), fp32_mb=round(os.path.getsize(f"{OUT}/model_fp32.onnx") / 1e6, 2), int8_mb=round(os.path.getsize(f"{OUT}/model.onnx") / 1e6, 2),
           vocab_kb=round(os.path.getsize(f"{OUT}/vocab.txt") / 1e3), latency_ms_median=round(float(np.median(lat)), 2), latency_ms_p95=round(float(np.percentile(lat, 95)), 2), train_device=dev, seed=a.seed)
sha = lambda f: hashlib.sha256(open(f"{OUT}/{f}", "rb").read()).hexdigest()
json.dump({"name": short, "threshold": thr, "lureThresholds": [round(x, 3) for x in lthr], "maxLength": MAXLEN, "bytes": os.path.getsize(f"{OUT}/model.onnx"),
           "sha256": {"model.onnx": sha("model.onnx"), "vocab.txt": sha("vocab.txt")}}, open(f"{OUT}/manifest.json", "w"), indent=2)
save(short, res); print(json.dumps(res, indent=1, ensure_ascii=False))
