"""Bias check: do genuine messages get flagged just because a phone typed curly quotes and an emoji?"""
import sys
from common import *
exec(open(f"{HERE}/attacks.py").read().split("uk = load(")[0])
g = load("test_general"); g = [t for t in g[g.label == "genuine"].text if "'" in t]; thr = man["threshold"]
a, b, c = (float((score([f(t) for t in g], True) >= thr).mean()) for f in (lambda t: t, lambda t: t.replace("'", "’"), lambda t: t + " 😂"))
r = {"genuine_with_apostrophe": len(g), "straight": round(a, 4), "curly": round(b, 4), "with_emoji": round(c, 4)}; print(r)
save(f"iphone_check_{sys.argv[2] if len(sys.argv) > 2 else name}", r)
