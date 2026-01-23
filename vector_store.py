# from langchain.schema import Document
# from langchain_community.vectorstores import FAISS
# import numpy as np
# from embeddings import text_embedder, image_embedder

# def build_dual_documents(assets):
#     docs = []
#     for a in assets:
#         meta = {"page": a.page, "ocr_preview": a.ocr_text[:500], "type": "image+text"}
#         content = a.ocr_text if a.ocr_text else f"[No OCR text] Page {a.page}"
#         docs.append(Document(page_content=content, metadata=meta))
#     return docs

# class HybridStore:
#     def __init__(self, docs, assets):
#         self.faiss = FAISS.from_documents(docs, text_embedder)
#         self.image_vectors = [
#             {"page": a.page, "vector": image_embedder.encode(a.image), "meta": {"page": a.page}}
#             for a in assets
#         ]

#     def text_search(self, query, k=5):
#         return self.faiss.similarity_search(query, k=k)

#     def image_rerank(self, query, candidates, top_m=3):
#         q_vec = image_embedder.encode([query], convert_to_tensor=True)[0]
#         scored = []
#         for d in candidates:
#             page = d.metadata.get("page")
#             iv = next((iv for iv in self.image_vectors if iv["page"] == page), None)
#             if iv:
#                 v = iv["vector"]
#                 score = float(np.dot(q_vec, v) / (np.linalg.norm(q_vec) * np.linalg.norm(v)))
#                 scored.append((score, d))
#         scored.sort(key=lambda x: x[0], reverse=True)
#         return [d for _, d in scored[:top_m]]


from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
import numpy as np
from embeddings import text_embedder, image_embedder

def build_dual_documents(assets):
    """
    Build LangChain Document objects from PageAssets.
    Each document contains text (native or OCR) and metadata.
    """
    docs = []
    for a in assets:
        meta = {
            "page": a.page,
            "type": a.type,
            "ocr_preview": a.text[:500] if a.text else "",
        }
        content = a.text if a.text else f"[No text] Page {a.page}"
        docs.append(Document(page_content=content, metadata=meta))
    return docs

class HybridStore:
    def __init__(self, docs, assets):
        # Text embeddings (FAISS)
        self.faiss = FAISS.from_documents(docs, text_embedder)

        # Image embeddings (CLIP)
        self.image_vectors = [
            {
                "page": a.page,
                "vector": image_embedder.encode(a.image),
                "meta": {"page": a.page, "type": a.type}
            }
            for a in assets
        ]

    def text_search(self, query, k=5):
        return self.faiss.similarity_search(query, k=k)

    def image_rerank(self, query, candidates, top_m=3):
        """
        Use CLIP text->image similarity to re-rank text candidates.
        """
        q_vec = image_embedder.encode([query], convert_to_tensor=True)[0]
        scored = []
        for d in candidates:
            page = d.metadata.get("page")
            iv = next((iv for iv in self.image_vectors if iv["page"] == page), None)
            if iv:
                v = iv["vector"]
                score = float(np.dot(q_vec, v) / (np.linalg.norm(q_vec) * np.linalg.norm(v)))
                scored.append((score, d))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:top_m]]