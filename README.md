# AI Health Assistant

This is a chatbot that answers health questions from a set of medical PDFs. You can ask in English or Roman Urdu. It shows which document and page it looked at, and tells you when it can't find an answer.

I built this to explore RAG for health questions in English and Roman Urdu. It isn't medical advice, so please check anything important with a doctor.

## What it does

It searches the documents by meaning (FAISS) and by keywords (BM25), then sends the best matches to a language model to write the answer. If you type something that sounds urgent, like chest pain, it skips all that and asks you to call for help. You can also sign up and come back to your old chats.

The documents cover diabetes, heart health, nutrition and physical activity.

## Built with

Python, Streamlit, PostgreSQL, FAISS, sentence-transformers and OpenRouter.

## Running it

Install the packages:

```
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your OpenRouter key and database details. Then run `database_schema.sql` on your PostgreSQL database and start the app:

```
streamlit run main.py
```

## Evaluation

I tested retrieval with 18 questions from the documents and 6 unrelated ones. The right text showed up in the top 5 for 17 of the 18, and 5 of the 6 unrelated questions were rejected. I picked the threshold using these same questions, so results on new ones may be lower.

To run it yourself: `python evaluate_metrics.py`

## Things it can't do yet

It only knows what's in its documents. I want to add PDF uploads next.
