import sys; sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_critic")
from cload import *; from cload import _deep_equal
D = {"hermes": cached("fair_hermes_eval"), "xlam": cached("fair_xlam_eval")}
norm = lambda v: str(v).strip().lower().strip("\"'`.,;:!?")
print("== committed calls on clean xLAM rows where an argument equals the schema default while the gold differs")
for b in SC:
    n = 0
    for r in D["xlam"]:
        s = r["sys"][b]
        if not (r["clean"] and s["hit"] and not s["ok"] and s["tool"] == r["gt"]): continue
        t = next(x for x in r["raw_tools"] if x["name"] == r["gt"])
        for p in t["parameters"]:
            a, d = p["name"], p.get("default")
            if d is None or a not in r["ga"]: continue
            pa = s["pay"].get(a, d)
            if _deep_equal(pa, d) and not _deep_equal(pa, r["ga"][a]): n += 1; print("  ", b, n, r["sid"], a, "| gold", json.dumps(r["ga"][a])[:60], "| sent (default)", json.dumps(pa)[:60], "|", r["utt"][:230].replace("\n", " "))
print("== mb Hermes: scalar string values not found in the request")
for r in D["hermes"]:
    s = r["sys"]["mb"]
    if not (r["clean"] and s["hit"] and not s["ok"] and s["tool"] == r["gt"]): continue
    for a, v in r["ga"].items():
        pa = s["pay"].get(a)
        if isinstance(pa, str) and isinstance(v, str) and not _deep_equal(pa, v) and norm(pa) not in r["utt"].lower() and norm(v) not in norm(pa) and norm(pa) not in norm(v): print("   ", a, "| gold", v[:70], "| pred", pa[:90], "| enum", next((p.get("enum") for t in r["raw_tools"] if t["name"] == r["gt"] for p in t["parameters"] if p["name"] == a), None))
