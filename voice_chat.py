from rag_bot import rag_search, listen_voice, speak

while True:
    query = listen_voice()

    if not query.strip():
        continue

    results = rag_search(query)

    if len(results) == 0:
        answer = "Sorry, no related information found in the dataset."
    else:
        answer = results[0]

    speak(answer)
