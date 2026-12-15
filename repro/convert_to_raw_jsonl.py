"""Parquet (HF v4 config) -> raw JSONL, exactly as the paper's eval notebook did:
json.dumps(hf_row_to_sample_dict(row), ensure_ascii=False) + "\n".
Usage: python -I -B convert_to_raw_jsonl.py <repo_root> <parquet_dir> <out_dir>
"""
import sys, json, os
repo_root, pq_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, repo_root)
import pyarrow.parquet as pq
from spancall.data.schema import hf_row_to_sample_dict
SPLITS = ["hermes_eval", "xlam_eval", "hermes_test_ood_schema", "xlam_test_ood_schema",
          "hermes_test_ood_para", "xlam_test_ood_para", "hermes_test_adversarial", "xlam_test_adversarial"]
for sp in SPLITS:
    t = pq.read_table(os.path.join(pq_dir, f"{sp}-00000-of-00001.parquet"))
    rows = t.to_pylist()
    dst = os.path.join(out_dir, f"{sp}.jsonl")
    with open(dst, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(hf_row_to_sample_dict(row), ensure_ascii=False) + "\n")
    print(f"exported {sp:<26} n={len(rows):>6} cols={t.column_names if sp=='hermes_eval' else ''}")
