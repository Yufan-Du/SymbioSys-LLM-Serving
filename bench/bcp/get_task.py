#!/usr/bin/env python3
"""BrowseComp-Plus task text: official QUERY_TEMPLATE (the search + get_document variant) from the upstream
search_agent/prompts.py ($SYMBIOSYS_WORK/upstream/BrowseComp-Plus; imported, not copied), plus the raw question.
Usage: python3 get_task.py <query_id>"""
import json, os, sys
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK", os.path.join(ROOT, "work"))
W = os.path.join(WORK, "upstream")
SEARCH_URL = os.environ.get("BCP_SEARCH_URL", "http://127.0.0.1:8091")
sys.path.insert(0, f"{W}/BrowseComp-Plus/search_agent")
from prompts import QUERY_TEMPLATE
_GT = None
def gt():
    global _GT
    if _GT is None:
        G = {}
        for l in open(f"{W}/BrowseComp-Plus/data/browsecomp_plus_decrypted.jsonl"):
            r = json.loads(l); G[str(r["query_id"])] = r
        _GT = G
    return _GT
def get_task(*args):
    r = gt()[str(args[-1])]
    user = QUERY_TEMPLATE.format(Question=r["query"])
    return {"bench": "bcp", "item_id": str(args[-1]), "question": r["query"], "template": "QUERY_TEMPLATE", "user": user,
            "messages": [{"role": "user", "content": user}],
            "tools": {"search": f"GET {SEARCH_URL}/search?q=<query>&k=5", "get_document": f"GET {SEARCH_URL}/doc?id=<docid>"}}
if __name__ == "__main__": print(json.dumps(get_task(sys.argv[-1]), indent=1))
