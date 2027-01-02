"""Запуск: python 6_ollama.py image.jpg"""

import argparse
from pathlib import Path

import ollama

MODELS = {
    "qwen2.5vl:3b": "qwen2_5vl_3b",
    "gemma3:4b": "gemma3_4b",
}
OPTIONS = {"temperature": 0, "num_predict": 350}
CHAT_QUESTIONS = (
    "Поясни українською, що робить DNS, двома реченнями.",
    "Наведи один приклад роботи служби, про яку ми щойно говорили. "
    "Відповідай українською.",
)
TEXT_PROMPT = (
    "Напиши українською коротке оголошення для працівників про резервне "
    "копіювання файлів. Дай рівно три речення. Укажи, що копію слід "
    "зберігати окремо від оригіналу й перевіряти, чи можна відновити файли."
)
IMAGE_PROMPT = (
    "Опиши зображення українською у двох реченнях. Назви основні предмети, "
    "їхні кольори й розташування в кадрі."
)


def run_model(client, model, image_path, image_bytes):
    history = []
    report = [f"Модель — {model}", "\n1. Чат із двох реплік"]

    for question in CHAT_QUESTIONS:
        history.append({"role": "user", "content": question})
        reply = client.chat(model=model, messages=history, options=OPTIONS)
        answer = reply.message.content
        history.append({"role": "assistant", "content": answer})
        report.extend([f"Запит — {question}", f"Відповідь — {answer}"])

    text = client.generate(model=model, prompt=TEXT_PROMPT, options=OPTIONS)
    report.extend([
        "\n2. Генерація тексту",
        f"Запит — {TEXT_PROMPT}",
        f"Відповідь — {text.response}",
    ])

    image_reply = client.chat(
        model=model,
        messages=[{
            "role": "user",
            "content": IMAGE_PROMPT,
            "images": [image_bytes],
        }],
        options=OPTIONS,
        keep_alive=0,
    )
    report.extend([
        "\n3. Аналіз зображення",
        f"Файл — {image_path.name}",
        f"Запит — {IMAGE_PROMPT}",
        f"Відповідь — {image_reply.message.content}",
    ])
    return "\n".join(report) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Порівняння двох моделей Ollama")
    parser.add_argument("image", type=Path, help="шлях до зображення JPG або PNG")
    args = parser.parse_args()

    try:
        image_bytes = args.image.read_bytes()
    except OSError as error:
        parser.error(f"Не вдалося прочитати зображення: {error}")

    client = ollama.Client(host="http://localhost:11434")
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)

    for model, filename in MODELS.items():
        print(f"Запускаю {model}…", flush=True)
        try:
            report = run_model(client, model, args.image, image_bytes)
        except ConnectionError:
            parser.exit(1, "Немає з’єднання з Ollama. Відкрий застосунок Ollama.\n")
        except ollama.ResponseError as error:
            parser.exit(1, f"Помилка Ollama для {model}: {error}\n")

        output_path = results_dir / f"{filename}.txt"
        output_path.write_text(report, encoding="utf-8")
        print(f"Збережено {output_path}", flush=True)


if __name__ == "__main__":
    main()
