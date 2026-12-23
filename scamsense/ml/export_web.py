"""Install a trained model in the web app and write fixtures proving Python and TypeScript agree.
   python export_web.py tiny-scratch"""
import shutil, sys, onnxruntime as ort
from transformers import BertTokenizerFast
from common import *
from textprep import prepare

name = sys.argv[1]; D = f"{HERE}/work/models/{name}"; W = f"{HERE}/../web"
os.makedirs(f"{W}/public/model", exist_ok=True)
for f in ("model.onnx", "vocab.txt"): shutil.copy(f"{D}/{f}", f"{W}/public/model/{f}")
shutil.copy(f"{D}/manifest.json", f"{W}/src/engine/manifest.json"); man = json.load(open(f"{D}/manifest.json"))
tok = BertTokenizerFast(f"{D}/vocab.txt", do_lower_case=True); sess = ort.InferenceSession(f"{D}/model.onnx")
CASES = ["Hi Mum, I've dropped my phone, this is my new number 07700 900123",
         "Rоyal Mаil: pаy £1.45 at https://royalmail-redeliver.info/x?id=9", "Y\u200bo\u200bur acc0unt is l0cked, call 0800 123 4567",
         "U R G E N T your p.a.r.c.e.l is waiting", "ＨＭＲＣ tax refund due, claim@example.com", "Meet at 2pm? It's £50 & bring W1A tickets 🎟️",
         "Café résumé naïve — “quoted” text… 24/7", "Code 482913. Card ending 0412.", "sort code 12-34-56 acc 12345678", "<b>bold</b> www.example.org", "日本語 mixed text", "a b c d e f"]
out = []
for t in CASES:
    p = prepare(t); ids = tok(p, truncation=True, max_length=man["maxLength"])["input_ids"]
    z = sess.run(None, {"input_ids": np.array([ids], "int64"), "attention_mask": np.ones((1, len(ids)), "int64")})[0][0]
    out.append({"text": t, "prepared": p, "ids": ids, "logits": [round(float(v), 4) for v in z]})
json.dump({"model": name, "cases": out}, open(f"{HERE}/../shared/parity.json", "w"), ensure_ascii=False, indent=1); print("exported", name, len(out), "cases")
