from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

chat=HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.7,
    huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY")
)

model=ChatHuggingFace(llm=chat)

prompt1=PromptTemplate(
    template="Give a report on this {topic}",
    input_variables=["topic"]
)


prompt2=PromptTemplate(
    template="Give a 5 line summary on this {text}",
    input_variables=["text"]
)

parser=StrOutputParser()


chain= prompt1 | model | parser | prompt2 | model | parser

response= chain.invoke({"topic":"NASA"})

print(response)