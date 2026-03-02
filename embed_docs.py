import boto3
import json
import os

REGION = "us-east-1"
MODEL_ID = "amazon.titan-embed-text-v2:0"
DOCS_PATH = "./docs"
OUTPUT_FILE = "vectors.json"

bedrock = boto3.client("bedrock-runtime", region_name=REGION)

def embedText(text: str):
    response = bedrock.invoke_model(
        body= json.dumps({
            "inputText": text
        }),
        modelId= MODEL_ID,
        contentType= "application/json",
        accept= "application/json"
    )
    response_body = json.loads(response["body"].read())
    return response_body["embedding"]

vectors = []

for filename in os.listdir(DOCS_PATH):
    if filename.endswith(".txt"):
        with open(os.path.join(DOCS_PATH, filename), "r") as f:
            text = f.read()
        embedding = embedText(text)

        vectors.append({
            "filename": filename,
            "text": text,
            "embedding": embedding
        })
    
with open(OUTPUT_FILE, "w") as f:
    json.dump(vectors, f)

print("Stored embeddings into vectors.json okurr")