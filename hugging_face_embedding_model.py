from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os 

load_dotenv()

print("env successully loaded",os.getenv("HUGGINGFACEHUB_API_TOKEN"))

embedding=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

res=embedding.embed_query("this is new delhi capital of indai")

print(res)