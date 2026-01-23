# from langchain_openai import ChatOpenAI, OpenAIEmbeddings
# from sentence_transformers import SentenceTransformer
# from config import OPENAI_API_KEY

# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_API_KEY)
# text_embedder = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
# image_embedder = SentenceTransformer("clip-ViT-B-32")

from sentence_transformers import SentenceTransformer

# Text embeddings (open-source)
# Good general-purpose model: "all-MiniLM-L6-v2"
text_embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Image embeddings (CLIP)
image_embedder = SentenceTransformer("clip-ViT-B-32")
