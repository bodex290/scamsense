"""Final, unbiased false-alarm test on real service messages Sam collected and redacted.
   Run ONCE per finished model:  python evaluate_real_service.py minilm-l6
Expects ml/data/real_service.csv (same columns as real_service_TEMPLATE.csv). Do not commit unredacted text."""
import sys
from common import *
exec(open(f"{HERE}/attacks.py").read().split("uk = load(")[0])
d = pd.read_csv(f"{HERE}/data/real_service.csv"); d = d[~d.text.str.startswith("EXAMPLE")]
hit = score(d.text.tolist(), True) >= man["threshold"]; r = {"n": len(d), "false_alarms": int(hit.sum()), "ci95": wilson(int(hit.sum()), len(d)), "by_type": d.assign(h=hit).groupby("source_type").h.agg(["sum", "count"]).astype(int).to_dict("index")}
save(f"real_service_{name}", r); print(json.dumps(r, indent=2)); print(d.text[hit].to_string())
