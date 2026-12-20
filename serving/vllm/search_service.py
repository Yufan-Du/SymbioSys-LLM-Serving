# Shared retrieval service for BrowseComp-Plus agents: wraps the official FaissSearcher
# (Qwen3-Embedding-8B index) behind HTTP. Snippets truncated to 512 tokens, k=5 by default (paper setting).
# Queries arriving within a short window are encoded + searched as one batch (single GPU worker thread).
#   GET /search?q=...&k=5   -> [{"docid","score","snippet"}]
#   GET /doc?id=...         -> {"docid","text"} | null
#   GET /stats              -> served counts / batch sizes / latency
import argparse, asyncio, sys, threading, time, os, queue
sys.path.insert(0, os.path.join(os.environ.get("BCP_DIR") or os.path.join(os.environ.get("SYMBIOSYS_WORK", "work"), "upstream", "BrowseComp-Plus"), "searcher"))
import torch
from aiohttp import web
from transformers import AutoTokenizer
from searchers.faiss_searcher import FaissSearcher

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8091)
ap.add_argument("--snippet-tokens", type=int, default=512)
ap.add_argument("--max-batch", type=int, default=64)
FaissSearcher.parse_args(ap)
args = ap.parse_args()

searcher = FaissSearcher(args)
# exact inner-product search on GPU (same as faiss IndexFlatIP over the same fp32 reps; faiss here is CPU-only)
_ix = searcher.retriever.index
DOCS = torch.from_numpy(_ix.reconstruct_n(0, _ix.ntotal)).to("cuda", torch.float32)
USE_GPU_IP = os.environ.get("BCP_GPU_IP", "1") == "1"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
stats = {"search": 0, "doc": 0, "batches": 0, "search_s": 0.0}
Q = queue.Queue()


SNIP = {}


def snippet(pid):
    """First snippet_tokens tokens of the doc (same output as tokenizing the full text: 512 tokens << 6000 chars)."""
    if pid not in SNIP:
        text = searcher.docid_to_text.get(pid, "Text not found")
        ids = tok.encode(text[:6000], add_special_tokens=False)
        if len(ids) > args.snippet_tokens:
            SNIP[pid] = tok.decode(ids[:args.snippet_tokens], skip_special_tokens=True)
        elif len(text) > 6000:  # pathological: >6000 chars but <512 tokens in prefix
            ids = tok.encode(text, add_special_tokens=False)
            SNIP[pid] = tok.decode(ids[:args.snippet_tokens], skip_special_tokens=True) if len(ids) > args.snippet_tokens else text
        else:
            SNIP[pid] = text
    return SNIP[pid]


def batch_search(qs, k):
    s = searcher
    bd = s.tokenizer([s.args.task_prefix + q for q in qs], padding=True, truncation=True,
                     max_length=s.args.max_length, return_tensors="pt")
    bd = {kk: v.to("cuda") for kk, v in bd.items()}
    with torch.amp.autocast("cuda"), torch.no_grad():
        reps = s.model.encode_query(bd).cpu().numpy()
    if USE_GPU_IP:
        sc_t, ix_t = torch.topk(torch.from_numpy(reps).to("cuda", torch.float32) @ DOCS.T, k, dim=1)
        scores, idx = sc_t.cpu().numpy(), ix_t.cpu().numpy()
    else:
        scores, idx = s.retriever.search(reps, k)
    out = []
    for sc_row, ix_row in zip(scores, idx):
        res = []
        for sc, ix in zip(sc_row, ix_row):
            pid = s.lookup[ix]
            res.append({"docid": pid, "score": round(float(sc), 4), "snippet": snippet(pid)})
        out.append(res)
    return out


def worker(loop):
    while True:
        items = [Q.get()]
        t_end = time.time() + 0.02
        while len(items) < args.max_batch:
            try:
                items.append(Q.get(timeout=max(0, t_end - time.time())))
            except queue.Empty:
                break
        t = time.time()
        by_k = {}
        for it in items:
            by_k.setdefault(it[1], []).append(it)
        for k, its in by_k.items():
            try:
                res = batch_search([it[0] for it in its], k)
                for it, r in zip(its, res):
                    loop.call_soon_threadsafe(it[2].set_result, r)
            except Exception as e:
                for it in its:
                    loop.call_soon_threadsafe(it[2].set_exception, e)
        stats["search"] += len(items); stats["batches"] += 1; stats["search_s"] += time.time() - t


async def h_search(req):
    fut = asyncio.get_running_loop().create_future()
    Q.put((req.query.get("q", ""), int(req.query.get("k", 5)), fut))
    return web.json_response(await fut)


async def h_doc(req):
    stats["doc"] += 1
    return web.json_response(searcher.get_document(req.query.get("id", "")))


async def h_stats(req):
    return web.json_response({**stats, "mean_batch": round(stats["search"] / max(stats["batches"], 1), 2)})


async def on_start(app):
    threading.Thread(target=worker, args=(asyncio.get_running_loop(),), daemon=True).start()


app = web.Application()
app.on_startup.append(on_start)
app.add_routes([web.get("/search", h_search), web.get("/doc", h_doc), web.get("/stats", h_stats)])
web.run_app(app, port=args.port, access_log=None)
