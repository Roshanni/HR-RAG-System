    # import os
# from dotenv import load_dotenv
# from langchain_community.document_loaders import TextLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
# from langchain_community.vectorstores import FAISS
# from langchain_core.prompts import PromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.runnables import RunnablePassthrough
# from ragas.metrics import faithfulness, answer_relevance, context_precision, context_recall 


# faithfulness = Faithfulness()
# answer_relevance = AnswerRelevance()
# context_precision = ContextPrecision()
# context_recall = ContextRecall()


# load_dotenv("/home/jupyter-roshanishaikh/langchain/.env")
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") 

# llm = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash" ,google_api_key=GOOGLE_API_KEY, tempreature = 0.4)
# embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview", google_api_key=GOOGLE_API_KEY)
# parser = StrOutputParser()

# index_path = "faiss_index"
# if os.path.exists(index_path):
#     vector_db = FAISS.load_local(
#     "faiss_index", 
#     embeddings, 
#     allow_dangerous_deserialization=True  # Required by LangChain to safely unpack local files
# )
# else:
#     file_paths = [
#         "./technical_doc.txt",
#         "./production_doc.txt",
#         "./test_company_policies.txt",
#         "./test_hr_guidelines.txt"
#     ]

# all_raw_documents = []
# for path in file_paths:
#     if os.path.exists(path):
#         loader = TextLoader(path)
#         all_raw_documents.extend(loader.load())

# # 4. Chunk all documents simultaneously
# text_splitter = RecursiveCharacterTextSplitter(
#     chunk_size=200,
#     chunk_overlap=50,
#     length_function=len
# )
# all_chunks = text_splitter.split_documents(all_raw_documents)


# vector_db = FAISS.from_documents(all_chunks, embeddings)
# vector_db.save_local("faiss_index")
# print(f"Success! Processed {len(all_raw_documents)} files into {len(all_chunks)} total chunks and saved to FAISS.")



# # 2. Define the user's query
# # query = "What is submission deadline of expense report?"

# # # 3. Perform the similarity search
# # # k=3 tells FAISS to retrieve the top 3 most relevant text chunks
# # matching_docs = vector_db.similarity_search(query, k=1)

# # # 4. Print the retrieved context chunks
# # print(f"--- Retrieved {len(matching_docs)} relevant context pieces ---")
# # for doc in matching_docs:
# #     print(doc.page_content)


# retriever = vector_db.as_retriever(search_kwargs={"k": 3})

# # 5. Create a strict RAG Prompt Template
# # This forces Gemini to only use the text chunks provided, preventing AI hallucinations.
# template = """You are a helpful, professional internal operations assistant for NexusCorp. 
# Your goal is to answer the employee's question thoroughly using only the facts provided in the reference context.

# Instructions:
# - Do not copy and paste the reference context directly word-for-word.
# - Analyze the information and rewrite it as a natural, conversational, yet authoritative answer.
# - Structure your answer cleanly with bullet points if explaining a process.
# - If the exact answer is not present in the reference context, politely say: "I cannot find specific guidance on that in our company documentation."

# Reference Context:
# {context}

# Employee Question: {question}

# Professional Answer:"""

# prompt = PromptTemplate.from_template(template)

# # Helper function to join the text of all retrieved chunks together
# def format_docs(docs):
#     return "\n\n".join(doc.page_content for doc in docs)

# # 6. Build the LangChain Expression Language (LCEL) RAG Chain
# rag_chain = (
#     {"context": retriever | format_docs, "question": RunnablePassthrough()}
#     | prompt
#     | llm
#     | parser
#     )
# test_queries = [
#     "What is submission deadline of expense report?",
#     "How many days of casual leave do employees get?"
# ]


# ground_truths = [
#     ["Expense reports must be submitted by the 25th of every month."],
#     ["Employees are allocated 12 days of casual leave per calendar year."]
# ]
# generated_answer =[]
# retrived_context = []

# for q in test_queries:
#     ans = llm.invoke(q)
#     generated_answer.append(ans)

#     s_doc = retriever.invoke(q)
#     final = [doc.page_content for doc in s_doc]
#     retrived_context.append(final)

# eval_data= {
#     "question" : test_queries,
#     "answer" : generated_answer,
#     "context" : retrived_context,
#     "ground_truths":  ground_truths
# }
# dataset = dataset.from_dict(eval_data)
# print("âš–ï¸ Evaluating metrics using Ragas LLM-as-a-Judge...")
# evaluation_results = evaluate(
#     dataset=dataset,
#     metrics=[
#         faithfulness,       # Checks for generation hallucinations
#         answer_relevance,   # Checks if answer matches the user query intent
#         context_precision,  # Checks if the vector store ranks true answers highest
#         context_recall      # Checks if the retriever missed any vital ground truth data
#     ],
#     llm=llm
# )

# # 8. View Results
# print("\n=== Ragas Overall Scores ===")
# print(evaluation_results)

# # Transform to a Pandas Dataframe for granular debugging
# df = evaluation_results.to_pandas()
# print("\n=== Per-Question Detailed Analysis ===")
# print(df[["question", "faithfulness", "answer_relevance", "context_precision", "context_recall"]])
# # # 7. Run the Application
# # if __name__ == "__main__":
# #     print("ðŸ¤– RAG System Initialized! Type 'exit' to quit.\n")

# # while True:
# #     user_query = input("Ask a question about company documents: ")
# #     if user_query.strip().lower() == 'exit':
# #         print("Goodbye!")
# #         break
        
# #     if user_query.strip() == "":
# #         continue
        
# #     print("\nSearching knowledge base and generating answer...")
# #     # response = rag_chain.invoke(user_query)
# #     for chunk in rag_chain.stream(user_query):
# #         print(chunk, end="", flush = True)
    
# #     print("\n--- NexusCorp AI Assistant ---")
# #     # print(response)
#     # print("-" * 30 + "\n")

import os
from dotenv import load_dotenv
from datasets import Dataset 
from ragas import evaluate  
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# Fixed imports: Ragas 0.4.3 moved metrics to ragas.metrics.collections and
# renamed AnswerRelevance -> AnswerRelevancy
from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings
from google import genai

load_dotenv("C:/Users/rosha/python/HR_RAG.py/.env")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") 

# Fixed typo: 'temperature' instead of 'tempreature'
llm = ChatGoogleGenerativeAI(model="models/gemini-3.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.0)
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview", google_api_key=GOOGLE_API_KEY)
parser = StrOutputParser()

# Ragas 0.4.3 collections metrics require a ragas InstructorLLM judge (not a
# LangChain chat model). Build a Gemini judge via llm_factory using the new
# google-genai SDK client.
judge_client = genai.Client(api_key=GOOGLE_API_KEY)
judge_llm = llm_factory("gemini-2.0-flash", provider="google", client=judge_client)
# AnswerRelevancy additionally needs a ragas embeddings object
judge_embeddings = GoogleEmbeddings(client=judge_client, model="gemini-embedding-001")

# Initialize Ragas metrics objects (each requires the judge llm)
faithfulness = Faithfulness(llm=judge_llm)
answer_relevance = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings)
context_precision = ContextPrecision(llm=judge_llm)
context_recall = ContextRecall(llm=judge_llm)

index_path = "faiss_index"
if os.path.exists(index_path):
    vector_db = FAISS.load_local(
        "faiss_index", 
        embeddings, 
        allow_dangerous_deserialization=True  
    )
else:
    # Fixed indentation: file_paths must be accessible to the loader logic below
    file_paths = [
        "./technical_doc.txt",
        "./production_doc.txt",
        "./test_company_policies.txt",
        "./test_hr_guidelines.txt"
    ]

    all_raw_documents = []
    for path in file_paths:
        if os.path.exists(path):
            loader = TextLoader(path)
            all_raw_documents.extend(loader.load())

    # Chunk all documents simultaneously
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        length_function=len
    )
    all_chunks = text_splitter.split_documents(all_raw_documents)

    vector_db = FAISS.from_documents(all_chunks, embeddings)
    vector_db.save_local("faiss_index")
    print(f"Success! Processed {len(all_raw_documents)} files into {len(all_chunks)} total chunks and saved to FAISS.")

retriever = vector_db.as_retriever(search_kwargs={"k": 3})

template = """You are a helpful, professional internal operations assistant for NexusCorp. 
Your goal is to answer the employee's question thoroughly using only the facts provided in the reference context.

Instructions:
- Do not copy and paste the reference context directly word-for-word.
- Analyze the information and rewrite it as a natural, conversational, yet authoritative answer.
- Structure your answer cleanly with bullet points if explaining a process.
- If the exact answer is not present in the reference context, politely say: "I cannot find specific guidance on that in our company documentation."

Reference Context:
{context}

Employee Question: {question}

Professional Answer:"""

prompt = PromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Build the LangChain Expression Language (LCEL) RAG Chain
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | parser
)

test_queries = [
    "What is submission deadline of expense report?",
    "How many days of casual leave do employees get?"
]

ground_truths = [
    ["Expense reports must be submitted by the 25th of every month."],
    ["Employees are allocated 12 days of casual leave per calendar year."]
]

generated_answers = []
retrieved_contexts = []

print("ðŸš€ Running evaluation queries through the RAG chain...")
for q in test_queries:
    # CRITICAL FIX: Run queries through rag_chain so it accesses FAISS context chunks
    # Using raw strings as output parser handles conversion
    ans = rag_chain.invoke(q) 
    generated_answers.append(ans)

    s_doc = retriever.invoke(q)
    final = [doc.page_content for doc in s_doc]
    retrieved_contexts.append(final)

# CRITICAL FIX: Standardized key names to meet exact Ragas specifications 
# ('contexts' instead of 'context', 'ground_truth' instead of 'ground_truths')
eval_data = {
    "question": test_queries,
    "answer": generated_answers,
    "contexts": retrieved_contexts,
    "ground_truth": ground_truths
}

# Fixed: Class initialization syntax from 'dataset.from_dict' to 'Dataset.from_dict'
dataset = Dataset.from_dict(eval_data)

print("âš–ï¸ Evaluating metrics using Ragas LLM-as-a-Judge...")
evaluation_results = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,       
        answer_relevance,   
        context_precision,  
        context_recall      
    ]
)

# 8. View Results
print("\n=== Ragas Overall Scores ===")
print(evaluation_results)

# Transform to a Pandas Dataframe for granular debugging
df = evaluation_results.to_pandas()
print("\n=== Per-Question Detailed Analysis ===")
print(df[["question", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]])