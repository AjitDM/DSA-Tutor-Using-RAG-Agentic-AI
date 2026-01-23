# from langchain.agents import AgentType, initialize_agent, Tool
# from embeddings import llm
# from tools import rag_retrieve, web_search, run_code_python

# def build_agent(store):
#     tools = [
#         Tool(name="RAGRetriever", func=lambda q: rag_retrieve(q, store),
#              description="Retrieve from PDF images + OCR text."),
#         Tool(name="WebSearch", func=web_search,
#              description="Fetch fresh info from the web."),
#         Tool(name="PythonRunner", func=run_code_python,
#              description="Run Python code for calculations.")
#     ]
#     return initialize_agent(tools=tools, llm=llm,
#                             agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
#                             verbose=True)


# from langchain.agents import AgentType, initialize_agent, Tool
# from langchain_community.agent_toolkits import initialize_agent
# from langchain_core.tools import Tool
# from langchain.llms import HuggingFacePipeline
# from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
# from tools import rag_retrieve, web_search, run_code_python

# # Load open-source LLM (example: Mistral-7B-Instruct)
# model_name = "mistralai/Mistral-7B-Instruct-v0.2"

# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     device_map="auto",
#     torch_dtype="auto"
# )

# pipe = pipeline(
#     "text-generation",
#     model=model,
#     tokenizer=tokenizer,
#     max_new_tokens=512
# )

# llm = HuggingFacePipeline(pipeline=pipe)

# def build_agent(store):
#     tools = [
#         Tool(
#             name="RAGRetriever",
#             func=lambda q: rag_retrieve(q, store),
#             description="Retrieve from PDF images + OCR text."
#         ),
#         Tool(
#             name="WebSearch",
#             func=web_search,
#             description="Fetch fresh info from the web."
#         ),
#         Tool(
#             name="PythonRunner",
#             func=run_code_python,
#             description="Run Python code for calculations."
#         ),
#     ]
#     return initialize_agent(
#         tools=tools,
#         llm=llm,
#         agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
#         verbose=True
#     )

# from langchain_community.agent_toolkits import initialize_agent
# from langchain_core.tools import Tool
# from tools import rag_retrieve, web_search, run_code_python
# from embeddings import llm

# def build_agent(store):
#     tools = [
#         Tool(
#             name="RAGRetriever",
#             func=lambda q: rag_retrieve(q, store),
#             description="Retrieve from PDF images + OCR text."
#         ),
#         Tool(
#             name="WebSearch",
#             func=web_search,
#             description="Fetch fresh info from the web."
#         ),
#         Tool(
#             name="PythonRunner",
#             func=run_code_python,
#             description="Run Python code for calculations."
#         ),
#     ]
#     return initialize_agent(
#         tools=tools,
#         llm=llm,
#         agent_type="zero-shot-react-description",  # modern string style
#         verbose=True
#     )

# from langchain.agents import create_react_agent, AgentExecutor
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.tools import Tool

# def build_agent(store, llm):
#     tools = [
#         Tool(
#             name="RAGRetriever",
#             func=lambda q: rag_retrieve(q, store),
#             description="Retrieve from PDF images + OCR text."
#         ),
#         Tool(
#             name="WebSearch",
#             func=web_search,
#             description="Fetch fresh info from the web."
#         ),
#         Tool(
#             name="PythonRunner",
#             func=run_code_python,
#             description="Run Python code for calculations."
#         ),
#     ]

#     # Prompt template for ReAct agent
#     prompt = ChatPromptTemplate.from_messages([
#         ("system", "You are a helpful agent. Use tools when needed."),
#         ("human", "{input}"),
#         ("ai", "{agent_scratchpad}")
#     ])

#     agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
#     agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
#     return agent_executor

from langchain.agents import create_openai_functions_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import Tool

def build_agent(store, llm):
    tools = [
        Tool(
            name="RAGRetriever",
            func=lambda q: rag_retrieve(q, store),
            description="Retrieve from PDF images + OCR text."
        ),
        Tool(
            name="WebSearch",
            func=web_search,
            description="Fetch fresh info from the web."
        ),
        Tool(
            name="PythonRunner",
            func=run_code_python,
            description="Run Python code for calculations."
        ),
    ]

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful agent. Use tools when needed."),
        ("human", "{input}"),
        ("ai", "{agent_scratchpad}")
    ])

    agent = create_openai_functions_agent(llm=llm, tools=tools, prompt=prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)