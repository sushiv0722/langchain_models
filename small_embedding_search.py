from langchain_huggingface  import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os 
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

print("env loaded :",os.getenv("HUGGINGFACEHUB_API_TOKEN"))

document=[
    "virat kohali is an indian crickted  he is right handed batsman , known for is 50 hundereds in ODI cricket",
    "Sachin tendulkar is know as GOD of cricket",
    "Jasprit bumrah is an indain fast bowler , how is know for his orthodox bowling action",
    "ravindra jadeja is indian allrounder , he is left arm spinner",
    "rohit sharma is an indain player , and he is former captian of india"
]
embedding_model=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

doc_embedding=embedding_model.embed_documents(document)

query="who is allrounder ?"

query_embedding=embedding_model.embed_query(query)


# calculating cosine similarity 

res_score=cosine_similarity([query_embedding],doc_embedding)[0]

print(res_score)

# sorting the score list 

index,score=sorted(list(enumerate(res_score)),key=lambda x: x[1])[-1]

print(index)

print(document[index])

