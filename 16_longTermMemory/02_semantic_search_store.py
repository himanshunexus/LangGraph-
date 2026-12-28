from langgraph.store.memory import InMemoryStore

from memory_utils import create_embeddings, memory_index


def build_store(embeddings=None):
    # Gemini embeddings are reduced to 768 dimensions for the vector index.
    store = InMemoryStore(index=memory_index(embeddings or create_embeddings()))
    user_namespace = ("users", "u1")
    sample_memories = {
        "learning": "The user is currently learning Python and LangGraph.",
        "work": "The user works on AI chatbot projects.",
        "style": "The user prefers practical, beginner-friendly explanations.",
    }
    for key, data in sample_memories.items():
        store.put(user_namespace, key, {"data": data})
    return store


def main():
    store = build_store()
    user_namespace = ("users", "u1")

    matches = store.search(
        user_namespace,
        query="What is the user currently learning?",
        limit=1,
    )
    print("Most relevant memory:")
    for memory in matches:
        print(f"- {memory.value['data']}")


if __name__ == "__main__":
    main()
