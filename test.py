from rag_bot import rag_search

while True:
    q = input("Ask: ")

    result = rag_search(q)

    print("\nTop Matches:\n")
    for i, res in enumerate(result):
        print(f"{i+1}. {res}\n")
