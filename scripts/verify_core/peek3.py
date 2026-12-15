import json, collections, re
E="/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/eval_v4/"
for s in ["fair_hermes_eval","fair_xlam_eval"]:
    rows=[json.loads(l) for l in open(E+s+".jsonl")]
    F=[r for r in rows if r["stratum"]=="F"]
    sw=[r for r in F if "::swap_" in r["sample_id"] or r["metadata"].get("aug_type")=="swap_f"]
    print("=====",s,"swap rows",len(sw),"id/meta agree",collections.Counter(("::swap_" in r["sample_id"], r["metadata"].get("aug_type")=="swap_f") for r in F))
    print("suffixes",collections.Counter(("::".join(r["sample_id"].split("::")[2:]) or "-").split("_")[0] for r in F))
    print("n parts",collections.Counter(len(r["sample_id"].split("::")) for r in F))
    print("r7 in F",sum("::r7" in r["sample_id"] or r["metadata"].get("aug_type")=="adversarial_r7" for r in F))
    print("case vs meta",collections.Counter((r["sample_id"].endswith("::case"), r["metadata"].get("aug_type")=="paraphrase_f") for r in F))
    print("shuffle vs id",collections.Counter((r["metadata"].get("aug_type")=="shuffle_f", "shuf" in r["sample_id"]) for r in F))
    print("natural examples",[r["sample_id"] for r in F if not r["metadata"].get("aug_type")][:4])
    print("shuffle examples",[r["sample_id"] for r in F if r["metadata"].get("aug_type")=="shuffle_f"][:4])
    for r in sw[:6]:
        print(json.dumps({"id":r["sample_id"],"utt":r["utterance"][:400],"gold":r["ground_truth_calls"],"neg":r["metadata"].get("swap_negatives"),"nctx":len(r["recent_context"]),"ctx0":(r["recent_context"][0]["value"][:300] if r["recent_context"] else None)},indent=0))
