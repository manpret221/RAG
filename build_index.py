import pandas as pd
import json
import faiss 
import numpy as np 
from sentence_transformers import SentenceTransformer

df = pd.read_csv("uk_health_care.csv")
print(df.shape)
print(df.columns)
df = pd.read_csv("uk_health_care.csv", header=None, names=["text"])
print(df)

print("null values" ,df.isnull().sum())
df.dropna(inplace=True)

print("After droping null values" , df.isnull().sum())

records =[]
for _,row in df.iterrows():
     text="|" .join([f"{col}: {row[col]}" for col in df.columns])
     records.append(text)

json.dump(records,open("records.json" ,"w"))

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(records)
np.save("embeddings.npy", embeddings)

dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)
faiss.write_index(index, "faiss.index")

print("Index created successfully!")

