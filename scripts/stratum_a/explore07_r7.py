"""Exploration 7: what was injected into the Tier 1 A_adv (r7) rows.
Locates the injected character, compares with the base row wherever a base row exists in any raw_jsonl /
eval_v4 file, and checks which markers survive the benchmark builder's Step-0 filter.
Read-only; prints to stdout.  All dataset strings are handled as data only.
"""
import json
import sys
import unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts")
import rescore_lib as L  # noqa: E402

AUDIT = "/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit"
RAW_FILES = ["hermes_eval", "hermes_test_adversarial", "hermes_test_ood_para", "hermes_test_ood_schema",
             "xlam_eval", "xlam_test_adversarial", "xlam_test_ood_para", "xlam_test_ood_schema"]


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def cname(ch):
    return f"U+{ord(ch):04X} {unicodedata.name(ch, '?')}"


# index of all non-r7 rows by id over every raw file of the same corpus
base_index = {"hermes": defaultdict(list), "xlam": defaultdict(list)}
marker_stats = {}
for name in RAW_FILES:
    corpus = name.split("_")[0]
    rows = load(f"{AUDIT}/raw_jsonl/{name}.jsonl")
    c_marker = Counter()
    for r in rows:
        md = r.get("metadata") or {}
        if md.get("aug_type") == "adversarial_r7":
            c_marker[(md.get("injected_marker"), md.get("injection_target"))] += 1
        else:
            base_index[corpus][r["sample_id"]].append((name, r))
    marker_stats[name] = c_marker
    print(f"[raw {name}] rows={len(rows)} r7={sum(c_marker.values())} non-r7 ids={len(set(r['sample_id'] for r in rows if (r.get('metadata') or {}).get('aug_type') != 'adversarial_r7'))}")

for corpus in ("hermes", "xlam"):
    raw = load(f"{AUDIT}/raw_jsonl/{corpus}_eval.jsonl")
    full_ids = Counter(r["sample_id"] for r in load(f"{AUDIT}/eval_v4/full_{corpus}_eval.jsonl"))
    fair = load(f"{AUDIT}/eval_v4/fair_{corpus}_eval.jsonl")
    print("=" * 100)
    print(corpus)
    # which markers survive into the frozen eval file?
    tab = Counter()
    for r in raw:
        md = r.get("metadata") or {}
        if md.get("aug_type") != "adversarial_r7":
            continue
        n_calls = len(r.get("ground_truth_calls") or [])
        coh = L.classify_eval_cohort(r)
        kept = r["sample_id"] in full_ids
        tab[(md.get("injected_marker"), "kept_in_full_eval" if kept else ("dropped:multi_call" if n_calls != 1 else ("dropped:missing_gt_schema" if coh == "A_missing_gt_schema" else "dropped:step0_veto")))] += 1
    print(" raw r7 rows by injected marker x fate in the frozen full eval file:")
    for k, v in sorted(tab.items()):
        print("    ", k, v)

    r7 = [r for r in fair if (r.get("metadata") or {}).get("aug_type") == "adversarial_r7"]
    n_found = Counter()
    eq_utt = Counter()
    occ = Counter()
    pos_kind = Counter()
    ctx_kinds = Counter()
    for r in r7:
        md = r["metadata"]
        marker = eval_marker = md.get("injected_marker")
        # injected_marker is repr(marker); decode the two forms seen without eval()
        ch = {"'\\u200b'": "​", "'�'": "�"}.get(marker)
        assert ch is not None, marker
        utt = r["utterance"]
        rc = r.get("recent_context") or []
        n_utt = utt.count(ch)
        n_rc = [str(x.get("value", "")).count(ch) for x in rc]
        occ[(md["injection_target"], n_utt, sum(n_rc))] += 1
        keys = tuple(sorted(Counter(str(x.get("key")).split("_")[0] for x in rc).items()))
        ctx_kinds[(md["injection_target"], keys[:4])] += 1
        bid = r["sample_id"][: -len("::r7")]
        cands = base_index[corpus].get(bid) or []
        n_found[(len(cands) > 0, tuple(sorted(set(n for n, _ in cands))))] += 1
        for _, b in cands:
            de_utt = utt.replace(ch, "") if md["injection_target"] == "utterance" else utt
            eq_utt[(md["injection_target"], b["utterance"] == de_utt, (b.get("metadata") or {}).get("aug_type"))] += 1
        if md["injection_target"] == "utterance" and n_utt == 1:
            i = utt.index(ch)
            before = utt[i - 1] if i > 0 else ""
            after = utt[i + 1] if i + 1 < len(utt) else ""
            kind = ("start" if i == 0 else "end" if i == len(utt) - 1 else
                    "inside_word" if (before.isalnum() and after.isalnum()) else "at_word_boundary")
            pos_kind[(cname(ch), kind)] += 1
    print(" Tier1 r7 rows:", len(r7))
    print(" (target, n marker chars in utterance, n in recent values):", sorted(occ.items()))
    print(" base row found in any raw file (found?, files):", sorted(n_found.items(), key=str))
    print(" de-injected utterance == base utterance (target, equal, base aug_type):", sorted(eq_utt.items(), key=str))
    print(" utterance insert position kind:", sorted(pos_kind.items()))
    print(" context key kinds by target:")
    for k, v in sorted(ctx_kinds.items(), key=str):
        print("    ", k, v)
    # other marker-like chars in non-r7 rows of Tier 1 (do natural rows contain U+FFFD / U+200B ?)
    nat = [r for r in fair if (r.get("metadata") or {}).get("aug_type") != "adversarial_r7"]
    for ch in ("​", "�"):
        print(f" non-r7 Tier1 rows containing {cname(ch)} in utterance:", sum(1 for r in nat if ch in r["utterance"]),
              "| in recent:", sum(1 for r in nat if any(ch in str(x.get('value', '')) for x in (r.get('recent_context') or []))))
    # show 6 examples
    shown = Counter()
    for r in r7:
        md = r["metadata"]
        key = (md["injection_target"], md["injected_marker"])
        if shown[key] >= 1:
            continue
        shown[key] += 1
        ch = {"'\\u200b'": "​", "'�'": "�"}[md["injected_marker"]]
        utt = r["utterance"]
        i = utt.find(ch)
        print("  EX", key, r["sample_id"])
        if i >= 0:
            print("     utterance around marker:", ascii(utt[max(0, i - 40): i + 40]))
        for x in (r.get("recent_context") or []):
            v = str(x.get("value", ""))
            j = v.find(ch)
            if j >= 0:
                print("     recent row key=", x.get("key"), "around marker:", ascii(v[max(0, j - 40): j + 40]))
