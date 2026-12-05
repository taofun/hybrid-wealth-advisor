import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os, dashscope
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")
KB_PATH = os.getenv("KB_PATH", "kb/wealth_kb.txt")
INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "faiss_index")
os.makedirs(INDEX_PATH, exist_ok=True)
loader = TextLoader(KB_PATH, encoding="utf-8")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
splits = splitter.split_documents(docs)

embeddings = DashScopeEmbeddings(model="text-embedding-v2", dashscope_api_key=dashscope.api_key)
vector_db = FAISS.from_documents(splits, embeddings)
vector_db.save_local(INDEX_PATH)
print("RAG 索引构建完成")