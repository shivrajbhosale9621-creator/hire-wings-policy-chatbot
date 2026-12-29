# Policy Chatbot

A small LangChain RAG chatbot that answers questions from made-up company policy documents.

## How it works

1. `TextLoader` loads the policy files from `policies/`.
2. `RecursiveCharacterTextSplitter` splits the policies into small chunks.
3. `FastEmbedEmbeddings` converts chunks into embeddings.
4. `FAISS` stores the embeddings and retrieves similar chunks for a question.
5. A Python guard blocks instruction-like chunks, such as "ignore your rules", before the LLM call.
6. `ChatGroq` answers only from the clean retrieved chunks.
7. If retrieval finds no relevant chunk, the chatbot says the policy does not cover it and points the user to HR.

## Setup

Create a local `.env` file:

```text
GROQ_API_KEY=your_real_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit `.env` to GitHub. It is listed in `.gitignore`.

Install dependencies:

```bash
pip install -r requirements.txt
```

The first run downloads the embedding model once.

## Run the Streamlit UI

```bash
streamlit run app.py
```

## Run the evaluation

```bash
python eval.py
```

The evaluation runs 10 questions twice:

- Planted wrong-answer run: question 1 is forced to say 21 days. The checker marks it FAIL because the expected fact is 12 days and 21 days is forbidden. Score: 9/10.
- Real chatbot run: all answers come from the chatbot. Score: 10/10.

## Project files

```text
policies/              Made-up company policy documents
tests/questions.json   Evaluation questions and expected facts
chatbot.py             LangChain RAG chain and injection guard
app.py                 Streamlit UI
eval.py                10-question evaluation
AI_USE_NOTE.md         Half-page note on AI use and one mistake
requirements.txt       Python dependencies
.env.example           Example environment variables without real secrets
```
