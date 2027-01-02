"""Перевірка ChromaDB та двох моделей у локальному Ollama."""
import sys

import config


def main() -> int:
    try:
        import chromadb
        import ollama
    except ImportError as exc:
        print(f"[FAIL] Не вдалося імпортувати пакет {exc.name}: {exc}")
        return 1

    print(f"[OK] chromadb {chromadb.__version__}")
    client = ollama.Client(host=config.OLLAMA_HOST)

    try:
        response = client.embed(model=config.EMBED_MODEL, input=["test"])
        vector = response["embeddings"][0]
        print(f"[OK] Ембединги {config.EMBED_MODEL}: розмірність {len(vector)}")

        response = client.chat(
            model=config.LLM_MODEL,
            messages=[
                {"role": "user", "content": "Відповідай одним словом: готовий?"}
            ],
        )
        print(f"[OK] LLM {config.LLM_MODEL}: {response['message']['content'].strip()}")
    except Exception as exc:
        print(f"[FAIL] Ollama: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
