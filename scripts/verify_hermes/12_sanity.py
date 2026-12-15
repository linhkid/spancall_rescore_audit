import sys; sys.path.insert(0,"/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/scripts/verify_hermes")
from common import *
from spancall.eval.toolcall.evaluator import ToolCallEvaluator
import inspect
T=json.load(open(OUT+"scored_rows.json")); F=[t for t in T if t["stratum"]=="F"]; L=[t for t in F if t["leaked"]]; NL=[t for t in F if not t["leaked"]]
S,rows=load_samples(E+"fair_hermes_eval.jsonl")
P={k:jl(R+f+"/preds_fair_hermes_eval_twostep.jsonl") for k,f in ENC.items()}
for k,f in LLM.items():
    d={x["sample_id"]:x for x in jl(R+"llm/"+f+"/fair_hermes_eval_preds.jsonl")}; P[k]=[d[r["sample_id"]] for r in rows]
print("evaluate signature:",inspect.signature(ToolCallEvaluator.evaluate))
ev=ToolCallEvaluator(); Fi=[t["pos"] for t in F]
for k in SYS:
    # score row by row with the repo's own scorer, so duplicate sample_ids cannot collide
    n=sum(bool(ev._score_one(S[i],P[k][i],S[i].ground_truth_calls[0])["correct"]) for i in Fi); g=sum(bool(ev._score_one(S[i],P[k][i],S[i].ground_truth_calls[0])["gate_correct"]) for i in Fi)
    print(f"  {k:>10} repo scorer correct {n} ({n/1277:.4f}) mine {sum(t[k+':off'] for t in F)} | gate_correct {g} mine committed {sum(t[k+':com'] for t in F)}")
lab={o["pos"]:o for o in json.load(open(OUT+"blind_labels_100.json"))["labels"]}
c=collections.Counter((lab[t["pos"]]["label"],t["mine"]) for t in L if t["pos"] in lab); ns=[t for t in L if t["pos"] in lab and t["kind"]!="swap"]
print("\nblind vs CORRECTED structure",dict(c),"agree",sum(lab[t['pos']]['label']==t['mine'] for t in L if t['pos'] in lab),"/100; non-swap",sum(lab[t['pos']]['label']==t['mine'] for t in ns),"/",len(ns))
print("\ncorrected class counts",collections.Counter(t["mine"] for t in L),"swap inside gold",sum(t["mine"]=="gold" and t["kind"]=="swap" for t in L))
print("\nwhere SpanCall's Hermes lead comes from (committed exact, rows right minus rows right)")
G=[("a last turn answered in prose",[t for t in L if t["naive"]=="prose"]),("b other call needed",[t for t in L if t["naive"]=="call_other"]),("c last reply = gold",[t for t in L if t["naive"]=="call_gold"]),("no context",NL)]
for e in ENC:
    for k in LLM: print(f"   {e}-{k:<10} total {sum(t[e+':com'] for t in F)-sum(t[k+':com'] for t in F):+d} = "+", ".join(f"{nm}: {sum(t[e+':com'] for t in s)-sum(t[k+':com'] for t in s):+d}" for nm,s in G))
