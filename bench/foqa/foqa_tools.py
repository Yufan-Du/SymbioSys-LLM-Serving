"""FanOutQA offline tool service (one service, identical for every system under test).
Backend: kiwix-serve 3.8.2 on 127.0.0.1:8888 serving the official epoch ZIM wikipedia_en_all_nopic_2023-09.zim (md5 3b2befc7...).
The corpus is the FULL English Wikipedia snapshot (not the gold articles).
  GET [/q/<qid>]/search?q=<query>&k=5 -> [{docid,title,score,snippet}]
      ranking: exact-title page (with redirects) first, as in the official open-book baseline's title lookup (reference/run_openbook.py);
      then Kiwix full-text (Xapian) results over the whole ZIM. docid = article path (title with underscores).
  GET /raw?id=<title> -> {docid,title,text}: full page Markdown via exact-title lookup (redirects followed), 404 if no such title.
  GET [/q/<qid>]/doc?id=<docid or title> -> page as Markdown (fanoutqa.utils.markdownify, the package's own converter).
      If longer than MAXC chars: lead (first 1500 chars) + BM25+ fragments of the page ranked against the case's TOP-LEVEL question
      (fanoutqa.retrieval chunk_text chunking, BM25+ over lowercase word tokens; the official baseline ranks fragments against the question too), up to MAXC.
      Without /q/<qid>, ranking falls back to page order (plain truncation).
Usage: python foqa_tools.py [port=8095]"""
import json, os, re, sys, threading, time, urllib.parse, html, functools
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import httpx
os.environ.setdefault("OPENAI_API_KEY", "unused")
from fanoutqa.utils import markdownify
from fanoutqa.retrieval import chunk_text
from rank_bm25 import BM25Plus
import numpy as np
# BM25 tokenisation: lowercase \w+ tokens (the package retriever lemmatises with spaCy, which took 85-120 s on long pages)
def toks(t): return re.findall(r"\w+", t.lower())

KIWIX = "http://127.0.0.1:8888"; BOOK = "wikipedia_en_all_nopic_2023-09"
MAXC = int(os.environ.get("FOQA_MAXC", "12000")); LEAD = 1500
ROOT = os.environ.get("SYMBIOSYS_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("SYMBIOSYS_WORK", os.path.join(ROOT, "work"))
DEV = {q["id"]: q["question"] for q in json.load(open(os.path.join(WORK, "data", "fanoutqa", "fanout-final-dev.json")))}
CL = httpx.Client(timeout=60, follow_redirects=True)
os.makedirs(os.path.join(WORK, "logs"), exist_ok=True); LOG = open(os.path.join(WORK, "logs", "foqa_tools_calls.jsonl"), "a"); LK = threading.Lock()

@functools.lru_cache(maxsize=20000)
def fetch(path):
    """path like A/Title -> (final_path, title, markdown) or None"""
    r = CL.get(f"{KIWIX}/content/{BOOK}/{urllib.parse.quote(path, safe='/')}")
    if r.status_code != 200: return None
    final = urllib.parse.unquote(str(r.url).split(f"/content/{BOOK}/", 1)[1])
    m = re.search(r"<title>(.*?)</title>", r.text, re.S)
    title = html.unescape(m.group(1)).strip() if m else final.split("/", 1)[-1].replace("_", " ")
    body = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", "", r.text)
    md = re.sub(r"[ \t]+\n", "\n", markdownify(body)); md = re.sub(r"\n{3,}", "\n\n", md)
    return final, title, md

def to_path(docid):
    d = docid.strip().removeprefix("docid:").strip()
    d = re.sub(r"^https?://en\.wikipedia\.org/wiki/", "", d); d = re.sub(rf"^/?content/{BOOK}/", "", d)
    if d.startswith("A/"): d = d[2:]
    return "A/" + d.replace(" ", "_")

def title_lookup(q):
    for cand in dict.fromkeys([q, q[:1].upper() + q[1:], q.title()]):
        f = fetch(to_path(cand))
        if f: return f
    return None

def search(q, k=5):
    out, seen = [], set()
    t = title_lookup(q)
    if t:
        out.append({"docid": t[0][2:], "title": t[1], "score": 1.0, "snippet": re.sub(r"\s+", " ", t[2][:300])}); seen.add(t[0])
    r = CL.get(f"{KIWIX}/search", params={"pattern": q, "books.name": BOOK, "pageLength": k + 2, "format": "xml"})
    for it in re.findall(r"<item>(.*?)</item>", r.text, re.S):
        link = re.search(r"<link>(.*?)</link>", it).group(1); path = urllib.parse.unquote(link.split(f"/content/{BOOK}/", 1)[1])
        if path in seen: continue
        seen.add(path)
        title = html.unescape(html.unescape(re.search(r"<title>(.*?)</title>", it, re.S).group(1)))
        title = re.sub(r"<[^>]+>", "", title)
        sn = re.search(r"<description>(.*?)</description>", it, re.S)
        sn = re.sub(r"<[^>]+>", "", html.unescape(sn.group(1))) if sn else ""
        out.append({"docid": path[2:] if path.startswith("A/") else path, "title": title, "score": round(1.0 - 0.01 * len(out), 3), "snippet": sn[:300]})
        if len(out) >= k: break
    return out[:k]

def doc(docid, qid=None):
    f = fetch(to_path(docid)) or title_lookup(docid.replace("_", " "))
    if not f: return None
    final, title, md = f
    head = f"# {title}\n(docid: {final[2:]})\n\n"
    if len(md) <= MAXC: return head + md
    question = DEV.get(qid or "")
    if not question: return head + md[:MAXC] + "\n...[truncated]"
    lead, rest = md[:LEAD], md[LEAD:]
    chunks = list(chunk_text(rest, max_chunk_size=1024))
    bm = BM25Plus([toks(c) for c in chunks]); sc = bm.get_scores(toks(question))
    keep, used = set(), len(lead)
    for i in np.argsort(sc)[::-1]:
        if used + len(chunks[i]) > MAXC - LEAD // 3: continue
        keep.add(int(i)); used += len(chunks[i])
    body = "\n...\n".join(chunks[i] for i in sorted(keep))
    return head + lead + "\n...\n[page longer than %d chars: fragments below are the most relevant to the question]\n" % MAXC + body

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        t0 = time.time(); u = urllib.parse.urlparse(self.path); qs = urllib.parse.parse_qs(u.query)
        m = re.match(r"^/q/([^/]+)(/.*)$", u.path); qid, p = (m.group(1), m.group(2)) if m else (None, u.path)
        try:
            if p == "/search":
                res = search(qs.get("q", [""])[0], int(qs.get("k", ["5"])[0])); body = json.dumps(res).encode(); code = 200
            elif p == "/doc":
                d = doc(qs.get("id", [""])[0], qid); code = 200 if d else 404; body = (d or "").encode()
            elif p == "/raw":   # full page markdown (title lookup with redirects), for the official open-book agent port
                f = title_lookup(qs.get("id", [""])[0]); code = 200 if f else 404
                body = json.dumps({"docid": f[0][2:], "title": f[1], "text": f[2]}).encode() if f else b""
            elif p == "/health": code, body = 200, b"ok"
            else: code, body = 404, b""
        except Exception as e:
            code, body = 500, str(e).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)
        with LK: LOG.write(json.dumps({"t_start": t0, "dur": round(time.time() - t0, 3), "path": self.path[:300], "qid": qid, "code": code, "len": len(body)}) + "\n"); LOG.flush()

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8095
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
