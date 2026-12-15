"""Download the v4 EVAL splits (and the two small v4 metadata JSON files) anonymously.
Usage: python -I -B hf_download_eval.py <repo_id> <out_dir>
"""
import sys, hashlib, os
from huggingface_hub import hf_hub_download
repo, out = sys.argv[1], sys.argv[2]
SPLITS = ["hermes_eval", "xlam_eval", "hermes_test_ood_schema", "xlam_test_ood_schema",
          "hermes_test_ood_para", "xlam_test_ood_para", "hermes_test_adversarial", "xlam_test_adversarial"]
files = [f"v4/{s}-00000-of-00001.parquet" for s in SPLITS] + ["v4/prepare_report.json", "v4/template_stamp.json"]
for f in files:
    p = hf_hub_download(repo, f, repo_type="dataset", token=False, local_dir=out)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(f"{os.path.getsize(p)/1e6:8.2f} MB  sha256={h[:16]}  {os.path.relpath(p, out)}")
