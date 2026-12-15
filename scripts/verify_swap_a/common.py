"""Independent helpers for the swap_a verification (own code, from the task definitions)."""
import json, re, sys, random
REPO="/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall"
sys.path.insert(0, REPO)
AUD="/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/"
EV=AUD+"eval_v4/"; RAW=AUD+"raw_jsonl/"; OUT=AUD+"out/verify_swap_a/"
RES=REPO+"/results/v4_eval/"
SC={"ub":"spancall_v4_ultrabert_32k","mb":"spancall_v4_modernbert_8k"}
LLM=["google-gemma-4-26b-a4b-it-noreasoning","google-gemma-4-26b-a4b-it-reasoning",
     "openai-gpt-oss-120b-low-reasoning","openai-gpt-oss-120b-reasoning",
     "qwen4-35b-a3b-noreasoning","qwen4-35b-a3b-reasoning"]
SYS=["ub","mb"]+LLM
CORP={"hermes":"fair_hermes_eval","xlam":"fair_xlam_eval"}

def rd(p):
    with open(p,encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def meta(r):
    m=r.get("metadata") or {}
    return json.loads(m) if isinstance(m,str) else m

def kind(r):
    """row kind, precedence r7 > swap > case > shuffle > natural"""
    m=meta(r); sid=r["sample_id"]
    ch=m.get("aug_chain") or []
    if isinstance(ch,str): ch=[ch]
    tags=set(str(c) for c in ch)|{str(m.get("aug_type"))}
    if "adversarial_r7" in tags or "::r7" in sid: return "r7"
    if "swap_f" in tags or "::swap_" in sid: return "swap"
    if "paraphrase_f" in tags or sid.endswith("::case"): return "case"
    if "shuffle_f" in tags: return "shuffle"
    return "natural"

def gold(r):
    g=r["ground_truth_calls"][0]
    return g["tool_name"], g["arguments"]

def swap_suffix(sid):
    i=sid.find("::swap_")
    return None if i<0 else sid[i+len("::swap_"):]

def base_id(sid):
    i=sid.find("::swap_")
    return sid[:i]

def swap_params(sid, args):
    """parameter names may contain underscores: try every split, keep those whose two halves are gold keys"""
    s=swap_suffix(sid)
    hits=[]
    for i,c in enumerate(s):
        if c=="_":
            a,b=s[:i],s[i+1:]
            if a in args and b in args and a!=b: hits.append((a,b))
    return hits

def swapped(args,a,b):
    o=dict(args); o[a],o[b]=args[b],args[a]
    return o

def cluster(sid): return "::".join(sid.split("::")[:2])
