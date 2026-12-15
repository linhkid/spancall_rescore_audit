"""List files of the project's dataset repo (metadata only, anonymous first)."""
import sys
from huggingface_hub import HfApi
repo = sys.argv[1]
api = HfApi()
def run(token):
    info = list(api.list_repo_tree(repo, repo_type="dataset", recursive=True, token=token))
    rows = [(getattr(x, "path", "?"), getattr(x, "size", None)) for x in info]
    return rows
try:
    rows = run(False); mode = "anonymous"
except Exception as e:
    print("anonymous listing failed:", type(e).__name__, str(e)[:200])
    rows = run(None); mode = "cached login"
print("access mode:", mode, "| entries:", len(rows))
tot = 0
for p, s in sorted(rows):
    if s is not None:
        tot += s
        print(f"{s/1e6:10.2f} MB  {p}")
print(f"total {tot/1e6:.1f} MB")
