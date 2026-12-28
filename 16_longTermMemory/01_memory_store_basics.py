from langgraph.store.memory import InMemoryStore


def main():
    store = InMemoryStore()
    user_namespace = ("users", "u1")

    # Long-term records use a user namespace, not a conversation thread ID.
    store.put(
        user_namespace,
        "profile",
        {"name": "Mahi", "city": "Pune"},
    )
    store.put(
        user_namespace,
        "preferences",
        {"data": "Prefers concise explanations and Python examples."},
    )

    profile = store.get(user_namespace, "profile")
    print("Profile:", profile.value)

    memories = store.search(user_namespace, limit=10)
    print("User memories:")
    for memory in memories:
        print(f"- key={memory.key}: {memory.value}")

    print("The same namespace can be used by thread-1 and thread-2.")
    print("A different user gets a different namespace:", store.search(("users", "u2")))


if __name__ == "__main__":
    main()
