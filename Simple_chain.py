from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
import os
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

model=HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.7,
    huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY")
)

chat=ChatHuggingFace(llm=model)

prompt=PromptTemplate(
    template="generate 5 lines about this {topic}",
    input_variables=["topic"]
)

parser=StrOutputParser()

chain= prompt | chat | parser

result=chain.invoke({"topic":"parallel dimension"})

print(result)