"""Download public corpora and build leakage-checked splits in ml/work/.

  genuine  UCI SMS ham (Almeida et al., 2011), NUS SMS corpus (Chen and Kan, 2013), synthetic service texts
  spam     UCI SMS spam: unwanted marketing, not payment scams
  scam     UCL smishing reports (Agarwal et al., 2025), CC BY 4.0, with the seven lure labels

test_uk holds every English scam report sent from a UK mobile network. It is never trained on, and any
training message that is nearly the same (cosine > 0.85 on character n-grams) is removed.
"""
import io, os, random, subprocess, sys, urllib.request, zipfile, xml.etree.ElementTree as ET
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from textprep import prepare
from genuine_templates import train_messages, test_messages

HERE = os.path.dirname(os.path.abspath(__file__)); RAW = f"{HERE}/raw"; WORK = f"{HERE}/work"
LURES = ["authority", "time/urgency", "need and greed", "kindness", "herd", "dishonesty", "distraction"]
SEED = 42


def clone(url, name):
    if not os.path.isdir(f"{RAW}/{name}"):
        subprocess.run(["git", "clone", "-q", "--depth", "1", url, f"{RAW}/{name}"], check=True)


def load_uci():
    p = f"{RAW}/sms.tsv"
    if not os.path.exists(p):
        try:
            z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen("https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip", timeout=60).read()))
            data = z.read("SMSSpamCollection")
        except Exception as e:  # the UCI site is sometimes down: same 5,574 messages from a public copy
            print("UCI download failed, using the GitHub copy:", e)
            data = urllib.request.urlopen("https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv", timeout=60).read()
        open(p, "wb").write(data)
    d = pd.read_csv(p, sep="\t", header=None, names=["y", "text"], quoting=3)
    return pd.DataFrame({"text": d.text, "label": d.y.map({"ham": "genuine", "spam": "spam"}), "source": "uci"})


def load_nus(n=6000):
    clone("https://github.com/kite1988/nus-sms-corpus", "nus")
    z = zipfile.ZipFile(f"{RAW}/nus/smsCorpus_en_xml_2015.03.09_all.zip")
    name = [x for x in z.namelist() if x.endswith(".xml") and "MACOSX" not in x][0]
    t = [m.findtext("text") or "" for m in ET.fromstring(z.read(name)).iter("message")]
    t = sorted({x.strip() for x in t if len(x.split()) >= 3})
    return pd.DataFrame({"text": random.Random(SEED).sample(t, n), "label": "genuine", "source": "nus"})


FILL = {
    "<DATE_TIME>": ["today", "tomorrow", "Monday", "12/03", "2 days", "24 hours", "4 May", "15:45"],
    "<NAMED_ENTITY>": ["Alex", "our team", "Sam", "your account", "Priya", "customer"],
    "<LOCATION>": ["Leeds", "London", "UK", "the depot", "Bristol"], "<NRP>": ["UK", "British"],
}


def load_scams():
    clone("https://github.com/reportsmishing/Smishing-Dataset-IMC25", "imc25")
    d = pd.read_csv(f"{RAW}/imc25/dataset/final_dataset_output.csv")
    d = d[d.language.eq("English") & d.text.notna()]
    # "spam" mixes marketing with job scams and "wrong number" openers look innocent: ambiguous, so left out.
    d = d[~d.scam_type.isin(["spam", "wrong number"])]
    rng = random.Random(SEED)

    def fill(t):
        for k, v in FILL.items():
            while k in t: t = t.replace(k, rng.choice(v), 1)
        import re
        return re.sub(r"<(?!URL>|PHONE_NUMBER>|EMAIL_ADDRESS>)[A-Z_]+>", lambda _: str(rng.randint(10**7, 10**8)), t)
    out = pd.DataFrame({"text": d.text.map(fill), "label": "scam", "source": "imc25", "scam_type": d.scam_type,
                        "country": d.original_network_country})
    lu = d.lure_principles.fillna("").str.lower()
    for l in LURES: out[l] = lu.str.contains(l, regex=False).astype(int)
    return out[out.text.str.split().str.len() >= 4]


def main():
    os.makedirs(RAW, exist_ok=True); os.makedirs(WORK, exist_ok=True)
    parts = [load_uci(), load_nus(), load_scams(),
             pd.DataFrame([{"text": t, "label": "genuine", "source": "synthetic_val" if h else "synthetic"} for t, h in train_messages()])]
    d = pd.concat(parts, ignore_index=True); d["prep"] = d.text.map(prepare)
    log = {"rows_loaded": len(d)}
    d = d[d.prep.str.len() > 5]
    # UK copies are kept in preference to others, so a duplicate can never end up in training
    d["uk"] = d.country.eq("GBR"); d = d.sort_values("uk", ascending=False).drop_duplicates("prep").reset_index(drop=True)
    log["rows_after_exact_dedup"] = len(d)
    svc_val = d[d.source == "synthetic_val"]  # whole templates held out for choosing the threshold
    test_uk, rest = d[d.uk], d[~d.uk & (d.source != "synthetic_val")]
    strat = rest.label + rest.source
    train, hold = train_test_split(rest, test_size=0.2, stratify=strat, random_state=SEED)
    val, test_gen = train_test_split(hold, test_size=0.5, stratify=hold.label + hold.source, random_state=SEED)
    test_gen = test_gen[~test_gen.source.str.startswith("synthetic")]
    val = pd.concat([val[val.source != "synthetic"], svc_val])
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1).fit(d.prep)

    def near(a, b, thr=0.85):  # mask of rows in a that nearly match any row in b
        A, B = vec.transform(a.prep), vec.transform(b.prep).T.tocsr()
        return np.concatenate([(A[i:i + 500] @ B).max(axis=1).toarray().ravel() for i in range(0, A.shape[0], 500)]) > thr
    drop = near(train, pd.concat([test_uk, test_gen])); log["near_duplicates_removed_from_train"] = int(drop.sum()); train = train[~drop]
    drop = near(val, test_uk); log["near_duplicates_removed_from_val"] = int(drop.sum()); val = val[~drop]
    svc = pd.DataFrame({"text": test_messages(), "label": "genuine", "source": "synthetic_test"}); svc["prep"] = svc.text.map(prepare)
    for n, x in dict(train=train, val=val, test_uk=test_uk, test_general=test_gen, test_service=svc).items():
        x.to_csv(f"{WORK}/{n}.csv", index=False); log[n] = x.groupby(["label", "source"]).size().rename(lambda s: s).to_dict().__repr__()
    pd.Series(log).to_json(f"{HERE}/../results/data_log.json", indent=2)
    for k, v in log.items(): print(k, v)


if __name__ == "__main__":
    main()
