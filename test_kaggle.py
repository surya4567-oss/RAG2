import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    base_url=os.getenv("KAGGLE_LLM_BASE_URL"),
    api_key=os.getenv("KAGGLE_LLM_API_KEY"),
    model=os.getenv("KAGGLE_LLM_MODEL"),
    temperature=0,
    timeout=120
)

print("Connecting to Kaggle LLM...")

response = llm.invoke("What is Neo4j? Answer in two sentences.")

print("Connection successful!")
print(response.content)