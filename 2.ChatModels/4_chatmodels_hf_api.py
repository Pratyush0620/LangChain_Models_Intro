from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of India")

print(result.content)


#HuggingFaceH4/zephyr-7b-beta
#meta-llama/Meta-Llama-3-8B-Instruct
##Above these two models are working fine.

#But when I am trying to use the below model, 
# I am getting an error. I have also tried with the HuggingFaceEndpoint but still getting the same error.
#TinyLlama/TinyLlama-1.1B-Chat-v1.0