from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm=ChatOpenAI(model='gpt-4')

res=llm.invoke("what is capital of india ?")

print(res)