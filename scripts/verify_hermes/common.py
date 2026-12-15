# My own helpers (verify_hermes). Written from the task definitions only.
import sys, json, re, collections
REPO="/Users/linhnguyen/Documents/Work/Research/spancall_all/spancall"
sys.path.insert(0, REPO)
from spancall.eval.toolcall.evaluator import payload_equal
from spancall.eval.llm_parity import load_samples
from spancall.eval.hybrid_fill import is_complex_tool, find_tool_schema
from spancall.lean.eval_p1 import classify_sample_complexity
E="/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/eval_v4/"
RAW="/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/raw_jsonl/"
R=REPO+"/results/v4_eval/"
OUT="/Users/linhnguyen/Documents/Work/Research/spancall_all/rescore_audit/out/verify_hermes/"
ENC={"ub":"spancall_v4_ultrabert_32k","mb":"spancall_v4_modernbert_8k"}
LLM={"gemma":"google-gemma-4-26b-a4b-it-noreasoning","gemma-r":"google-gemma-4-26b-a4b-it-reasoning",
     "gptoss-low":"openai-gpt-oss-120b-low-reasoning","gptoss-r":"openai-gpt-oss-120b-reasoning",
     "qwen":"qwen4-35b-a3b-noreasoning","qwen-r":"qwen4-35b-a3b-reasoning"}
SYS=list(ENC)+list(LLM)
BLOCK=re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def idx(key): 
    m=re.fullmatch(r"(?:turn|reply)_(\d+)", key); return int(m.group(1)) if m else None
def calls_in(text):
    """all parsed (name,args) in <tool_call> blocks; unparseable -> (None,raw)"""
    out=[]
    for b in BLOCK.findall(text):
        try:
            o=json.loads(b.strip()); a=o.get("arguments")
            if isinstance(a,str):
                try: a=json.loads(a)
                except Exception: pass
            out.append((o.get("name"), a if a is not None else {}))
        except Exception: out.append((None,b.strip()))
    return out
def row_kind(r):
    m=r["metadata"]; ch=m.get("aug_chain") or []; ch={ch} if isinstance(ch,str) else set(ch)
    if m.get("aug_type"): ch.add(m["aug_type"])
    i=r["sample_id"]
    if "adversarial_r7" in ch or "::r7" in i: return "r7"
    if "swap_f" in ch or "::swap_" in i: return "swap"
    if "paraphrase_f" in ch or i.endswith("::case"): return "case"
    if "shuffle_f" in ch: return "shuffle"
    return "natural"
def source(sid): return "::".join(sid.split("::")[:2])
def gold_tool(sample, name): return find_tool_schema(sample, name)
