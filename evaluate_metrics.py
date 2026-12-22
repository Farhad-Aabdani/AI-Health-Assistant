from src.rag_pipeline import (
    load_vector_store,
    get_relevant_context,
    classify_and_rewrite_query,
)


DIABETES = "6392-2"
CDC = "cdc_55506"
DIET = "healthy-diet"
HEART = "How-the-heart"
ATTACK = "bhf0090"
NUTRIENT = "9789240101876"
ACTIVITY = "Physical_Activity"

# adding questions: (question, expected file, text that the chunk must have)
QUESTIONS = [
    ("How much oily fish should a diabetic eat?", DIABETES, "oily fish"),
    ("What is glycaemic index?", DIABETES, "glycaemic index"),
    ("How much salt should I eat per day?", DIET, "less than 5 g"),
    ("What is the limit for free sugars?", NUTRIENT, "free sugars"),
    ("How much dietary fibre do adults need?", NUTRIENT, "25 grams"),
    ("How much physical activity should adults do?", ACTIVITY, "150 minutes"),
    ("How active should children and teenagers be?", ACTIVITY, "60 minutes"),
    ("Why is muscle-strengthening activity important?", ACTIVITY, "muscle-strengthening"),
    ("How many chambers does the heart have?", HEART, "four chambers"),
    ("What is the normal heart rate of an adult?", HEART, "60 to 100"),
    ("What happens during a heart attack?", ATTACK, "supply of blood"),
    ("What increases the risk of coronary heart disease?", ATTACK, "increase the risk"),
    ("What are the diabetes ABCs?", CDC, "diabetes ABCs"),
    ("How often should the A1C test be done?", CDC, "A1C test"),
    # Roman Urdu questions
    ("Sugar ke mareez ko machli kitni khani chahiye?", DIABETES, "oily fish"),
    ("Aik din mein kitna namak khana chahiye?", DIET, "less than 5 g"),
    ("Baron ko haftay mein kitni exercise karni chahiye?", ACTIVITY, "150 minutes"),
    ("Dil ke kitne khanay hote hain?", HEART, "four chambers"),
]

# adding questions that are not in the documents (should return nothing)
OUT_OF_SCOPE = [
    "How do I fix a flat bicycle tyre?",
    "Who won the cricket world cup?",
    "What is the treatment for malaria?",
    "How is a broken arm treated?",
    "What is the dose of amoxicillin?",
    "Python mein list kaise banate hain?",
]


def evaluate():
    index, chunks = load_vector_store()

    # rewriting every question once, same as the app does
    rewritten = {}
    all_questions = [q for q, _, _ in QUESTIONS] + OUT_OF_SCOPE

    for question in all_questions:
        print("rewriting:", question)
        _, rewritten[question] = classify_and_rewrite_query(question, "")

    # trying different thresholds
    for min_score in [0.75, 0.78, 0.80, 0.82, 0.85]:
        hits = 0
        total_rank = 0
        refused = 0
        missed = []

        for question, source, text in QUESTIONS:
            results = get_relevant_context(rewritten[question], index, chunks, min_score)

            # finding the rank of the correct chunk
            for rank, result in enumerate(results, start=1):
                if source in result["source"] and text.lower() in " ".join(result["content"].lower().split()):
                    hits += 1
                    total_rank += 1 / rank
                    break
            else:
                missed.append(question)

        # counting correct refusals
        for question in OUT_OF_SCOPE:
            if not get_relevant_context(rewritten[question], index, chunks, min_score):
                refused += 1

        print(f"\nmin_score = {min_score}")
        print(f"hit@5   : {hits / len(QUESTIONS):.2f}")
        print(f"MRR     : {total_rank / len(QUESTIONS):.2f}")
        print(f"refusal : {refused / len(OUT_OF_SCOPE):.2f}")
        print("missed  :", missed)


if __name__ == "__main__":
    evaluate()
