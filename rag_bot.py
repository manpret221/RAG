import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import pandas as pd
records = json.load(open("records.json"))
index = faiss.read_index("faiss.index")
df = pd.DataFrame(records, columns=["text"])  

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
'''
def rag_search(query, top_k=3):
    q_embed = embed_model.encode([query])
    distances, indices = index.search(np.array(q_embed), top_k)

    results = [records[i] for i in indices[0]]
    return results'''

def rag_search(query):
    query_embedding = embed_model.encode([query])
    distances, indices = index.search(query_embedding, 1)

    best_match = df.iloc[indices[0][0]]["text"]

    summary = summarize_text(best_match)

    return summary, best_match


import speech_recognition as sr

def listen_voice():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print(" Speak now...")
        audio = r.listen(source)

    try:
        text = r.recognize_google(audio)
        print("You said:", text)
        return text
    except:
        print(" Could not understand. Try again.")
        return ""

import pyttsx3


def speak(text):
    engine = pyttsx3.init()

    voices = engine.getProperty('voices')#with this you can get available voices
    
    engine.setProperty('voice', voices[1].id)  # set female voic

    print("Bot:", text)
    engine.say(text)
    engine.runAndWait()
'''

def summarize_text(text, max_words=40):
    words = text.split()
    if len(words) <= max_words:
        return text  # already short
    return " ".join(words[:max_words]) + "..."
'''
from transformers import pipeline

# Load summarization pipeline once
summarizer = pipeline("summarization", model="t5-small")

def summarize_text(text):
    """
    Generate a detailed, long summary of the input text using a local Hugging Face model.
    """
    summary = summarizer(
        text,
        max_length=150,  # adjust for longer summaries
        min_length=50,
        do_sample=False
    )[0]['summary_text']
    return summary



def exact_search(query):
    query_lower = query.lower().strip()
    
    # Search for rows that contain the exact query
    matches = df[df['text'].str.lower().str.contains(query_lower, regex=False)]
    
    if len(matches) == 0:
        return "Sorry, no exact match found in the dataset."
    else:
        # Return the first exact match
        return matches.iloc[0]["text"]
