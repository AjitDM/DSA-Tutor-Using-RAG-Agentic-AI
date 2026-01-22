from ingestion import pdf_to_page_assets
from vector_store import build_dual_documents, HybridStore
from agent import build_agent
from config import PDF_PATH

def main():
    assets = pdf_to_page_assets(PDF_PATH)
    docs = build_dual_documents(assets)
    store = HybridStore(docs, assets)
    agent = build_agent(store)

    while True:
        q = input("\nYour query (or 'exit'): ").strip()
        if q.lower() == "exit":
            break
        print(agent.run(q))

if __name__ == "__main__":
    main()
