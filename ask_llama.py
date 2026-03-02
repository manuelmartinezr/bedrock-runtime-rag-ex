import json
import math
import boto3

from embed_docs import embedText
from embed_docs import bedrock

with open("vectors.json", "r") as f:
    documents = json.load(f)

user_question = "What are tomorrow's lottery ticket numbers?"

query_embedding = embedText(user_question)

def cosine_similarity(vec1, vec2):
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    return dot / (norm1 * norm2)

scored_docs = []

for doc in documents:
    score = cosine_similarity(doc["embedding"], query_embedding)
    scored_docs.append((score, doc))

scored_docs.sort(reverse=True, key= lambda x: x[0])

top_docs = [doc for _, doc in scored_docs[:2]]

context = "\n\n".join(doc["text"] for doc in top_docs)

def ask_llama(question, context):
    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}
"""

    body = {
        "prompt": prompt,
        "max_gen_len": 500,
        "temperature": 0.3
    }

    response = bedrock.invoke_model(
        modelId="meta.llama3-8b-instruct-v1:0",
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json"
    )

    response_body = json.loads(response["body"].read())
    return response_body["generation"]

print(ask_llama(user_question, context))
