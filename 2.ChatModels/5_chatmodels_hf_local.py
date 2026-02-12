from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline


#for explicitly storing the local model in any other directory instead of the C drive .use the below code and provide the path of the local model in the model_id parameter.
import os
os.environ['HF_HOME'] = 'D:/HFModels'  # Set this to your desired path

#For locally storing and then using the model, you can use the HuggingFacePipeline and provide the path of the local model in the model_id parameter.
llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs=dict(
        max_new_tokens=100,
        temperature=0.7,   
    )
)
model = ChatHuggingFace(llm=llm)
result = model.invoke("What is the capital of India")   
print(result.content)
