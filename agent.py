from langchain.agents import AgentType, initialize_agent, Tool
from embeddings import llm
from tools import rag_retrieve, web_search, run_code_python

def build_agent(store):
    tools = [
        Tool(name="RAGRetriever", func=lambda q: rag_retrieve(q, store),
             description="Retrieve from PDF images + OCR text."),
        Tool(name="WebSearch", func=web_search,
             description="Fetch fresh info from the web."),
        Tool(name="PythonRunner", func=run_code_python,
             description="Run Python code for calculations.")
    ]
    return initialize_agent(tools=tools, llm=llm,
                            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                            verbose=True)
