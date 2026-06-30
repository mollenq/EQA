from transformers import pipeline

models = [
    "deepset/roberta-base-squad2",
    "distilbert/distilbert-base-cased-distilled-squad",
    "google-bert/bert-large-uncased-whole-word-masking-finetuned-squad"
]

# читаем статью
with open("elonmusk.txt", "r", encoding="utf-8") as f:
    context = f.read()

# вопросы по статье
questions = [
    "When was Elon Musk born?",
    "Where was Elon Musk born?",
    "What university did Elon Musk attend?",
    "Which company did Elon Musk found?",
    "When did Elon Musk become CEO of Tesla?"
]

all_results = {}

for model_name in models:
    print("\n" + "=" * 60)
    print("MODEL:", model_name)

    qa = pipeline(
        "question-answering",
        model=model_name
    )

    model_results = []

    for q in questions:
        result = qa(question=q, context=context)

        answer = result["answer"]

        print(f"Q: {q}")
        print(f"A: {answer}")
        print("-" * 40)

        model_results.append({
            "question": q,
            "answer": answer,
            "score": result["score"]
        })

    all_results[model_name] = model_results

# сохраняем в файл
with open("results_musk.txt", "w", encoding="utf-8") as f:
    for model_name, results in all_results.items():
        f.write("\n" + "=" * 50 + "\n")
        f.write(model_name + "\n")

        for r in results:
            f.write(f"Q: {r['question']}\n")
            f.write(f"A: {r['answer']}\n")
            f.write(f"Score: {r['score']}\n\n")

print("Saved to results.txt")

