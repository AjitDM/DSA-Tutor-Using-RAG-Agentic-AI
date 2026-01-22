from tavily import TavilyClient
from config import TAVILY_API_KEY
import io, contextlib, traceback
from vector_store import HybridStore

tavily = TavilyClient(api_key=TAVILY_API_KEY)

def rag_retrieve(query, store: HybridStore, k=6):
    text_hits = store.text_search(query, k=k)
    reranked = store.image_rerank(query, text_hits, top_m=min(3, len(text_hits)))
    ctx = [f"[Page {d.metadata['page']}] {d.page_content[:800]}" for d in reranked]
    return "\n\n".join(ctx)

def web_search(query, max_results=5):
    results = tavily.search(query=query, max_results=max_results)
    return "\n".join([f"- {r['title']}\n{r['content'][:300]}" for r in results.get("results", [])])

def run_code_python(code: str):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, {}, {})
    except Exception:
        return f"Error:\n{traceback.format_exc()}"
    return buf.getvalue() or "Code executed."
