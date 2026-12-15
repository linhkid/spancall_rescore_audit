"""Shared loader for the 'headline' analyst scripts.

Reads ONLY out/tier1_rows.jsonl (validated per-row table) and exposes, per corpus, numpy arrays of
per-row attributes and per-system flags.  Nothing from the data is executed; all strings are data.

Run with:  <python> -I -B <script>.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parent))
from rescore_paths import AUDIT
ROWS = AUDIT / "out" / "tier1_rows.jsonl"
OUT = AUDIT / "out" / "headline"
OUT.mkdir(parents=True, exist_ok=True)

SC = ["ub", "mb"]
LLMS = ["gemma_nr", "gemma_r", "gptoss_low", "gptoss_r", "qwen_nr", "qwen_r"]
BASE = SC + LLMS
CORPORA = ["hermes", "xlam"]
DEFS = ["D0", "D1", "D2", "D3", "D4"]
DEF_LABEL = {
    "D0": "official (field correct; no commit requirement); all F rows",
    "D1": "committed-only (field ok = hit AND correct); all F rows",
    "D2": "committed-only + strict strings (field ok_strict); all F rows",
    "D3": "committed-only (field ok) on clean F rows (not swap, not leaked)",
    "D4": "committed-only on all F rows, swap rows scored against swapped gold (ok_swapfix)",
}
SEED = 20261215
N_BOOT = 10_000


def load_rows():
    rows = []
    with open(ROWS, encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    return rows


def b(x) -> bool:
    return bool(x)


class Corpus:
    """All stratum-F rows of one corpus as arrays (file order preserved)."""

    def __init__(self, rows, corpus: str):
        R = [r for r in rows if r["corpus"] == corpus and r["stratum"] == "F"]
        self.corpus = corpus
        self.rows = R
        self.n = len(R)
        self.kind = np.array([r["kind"] for r in R])
        self.swap = self.kind == "swap"
        self.leaked = np.array([b(r["ctx_has_gold_call"]) for r in R])
        self.clean = (~self.swap) & (~self.leaked)
        self.first = np.array([b(r["first_of_id"]) for r in R])
        self.dup = np.array([b(r["dup_id"]) for r in R])
        self.root = np.array([r["root"] for r in R])
        self.sid = np.array([r["sample_id"] for r in R])
        # cluster index 0..G-1 by root (order of first appearance)
        idx = {}
        self.cl = np.array([idx.setdefault(x, len(idx)) for x in self.root], dtype=np.int64)
        self.n_clusters = len(idx)
        self.f = {}   # per-system flags
        for s in BASE:
            recs = [r["sys"][s] for r in R]
            d = {
                "hit": np.array([b(x["hit"]) for x in recs]),
                "correct": np.array([b(x["correct"]) for x in recs]),
                "ok": np.array([b(x["ok"]) for x in recs]),
                "ok_strict": np.array([b(x["ok_strict"]) for x in recs]),
                # swap-fixed flags exist only on swap rows; elsewhere fall back to ok / ok_strict
                "ok_swapfix": np.array([b(x["ok_swapfix"]) if r["kind"] == "swap" else b(x["ok"])
                                        for x, r in zip(recs, R)]),
                "ok_swapfix_strict": np.array([b(x["ok_swapfix_strict"]) if r["kind"] == "swap" else b(x["ok_strict"])
                                               for x, r in zip(recs, R)]),
            }
            if s in SC:
                d["rs_gate"] = np.array([b(x["rs_gate"]) for x in recs])
                d["off_hit"] = np.array([b(x["off_hit"]) for x in recs])
                d["off_correct"] = np.array([b(x["off_correct"]) for x in recs])
                d["off_rs_gate"] = np.array([b(x["off_rs_gate"]) for x in recs])
            else:
                d["tok_in"] = np.array([float(x["tok_in"] or 0) for x in recs])
                d["tok_out"] = np.array([float(x["tok_out"] or 0) for x in recs])
                d["tok_missing"] = np.array([x["tok_in"] is None or x["tok_out"] is None for x in recs])
                d["llm_error"] = np.array([x.get("llm_error") is not None for x in recs])
            self.f[s] = d

    # ------------------------------------------------------------------ definitions
    def mask(self, D: str) -> np.ndarray:
        """Row subset over which definition D is averaged."""
        return self.clean.copy() if D == "D3" else np.ones(self.n, dtype=bool)

    def flag_key(self, D: str) -> str:
        return {"D0": "correct", "D1": "ok", "D2": "ok_strict", "D3": "ok", "D4": "ok_swapfix"}[D]

    def base_flag(self, s: str, D: str) -> np.ndarray:
        return self.f[s][self.flag_key(D)]

    # ------------------------------------------------------------------ routers
    def use_llm(self, sc: str, mode: str) -> np.ndarray:
        """True where the LLM answers the row. mode in {'router', 'router_schema'}."""
        hit = self.f[sc]["hit"]
        if mode == "router":
            return ~hit
        if mode == "router_schema":
            return (~hit) | self.f[sc]["rs_gate"]
        raise ValueError(mode)

    def sys_flag(self, system: str, D: str) -> np.ndarray:
        """system: base name, or 'router:<sc>+<llm>' / 'router_schema:<sc>+<llm>'.
        Routers are recomposed row by row from the base systems' flags under definition D."""
        if ":" not in system:
            return self.base_flag(system, D)
        mode, pair = system.split(":")
        sc, llm = pair.split("+")
        u = self.use_llm(sc, mode)
        return np.where(u, self.base_flag(llm, D), self.base_flag(sc, D))

    def sys_hit(self, system: str) -> np.ndarray:
        if ":" not in system:
            return self.f[system]["hit"]
        mode, pair = system.split(":")
        sc, llm = pair.split("+")
        u = self.use_llm(sc, mode)
        return np.where(u, self.f[llm]["hit"], self.f[sc]["hit"])


def all_systems():
    out = list(BASE)
    for mode in ("router", "router_schema"):
        for sc in SC:
            for llm in LLMS:
                out.append(f"{mode}:{sc}+{llm}")
    return out


def sys_type(system: str) -> str:
    if system in SC:
        return "spancall"
    if system in LLMS:
        return "llm"
    return system.split(":")[0]


def load_corpora():
    rows = load_rows()
    return {c: Corpus(rows, c) for c in CORPORA}, rows
