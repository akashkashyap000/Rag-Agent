# RAG Agent

A chatbot that answers questions from a set of PDFs and tells you which page each answer came from.

Live app:https://rag-agent-xbcydhgvbzyldbchlhetqs.streamlit.app/

## Why I built this

I wanted to see how a RAG pipeline works end to end instead of just reading about it. Asking an LLM about a long document usually ends in confident answers you can't check. So I built something where the answer comes from the document itself, and every reply points to a page number you can open and verify.

## What it does

- Reads 4 PDFs (850+ pages) and splits them into around 2,300 chunks that can be searched
- Finds the most relevant chunks for a question and gives them to the LLM as context
- Rewrites follow-up questions so they make sense on their own. If you ask "and what are its limits?", it first works out what "its" refers to from the chat history, then searches
- Shows the PDF page numbers behind every answer
- Keeps API keys in Streamlit secrets, so nothing sensitive is in the repo

## Stack

- Python
- LangChain
- Gemini Embeddings for the vectors
- Grok (xAI) for generating answers
- Streamlit for the UI, hosted on Streamlit Cloud
- <!-- TODO: add your vector store, Chroma -->

## How it works

1. Each PDF is loaded page by page, so the page number stays attached to its text.
2. The text is split into chunks and embedded with Gemini.
3. When you ask something, a follow-up gets rewritten into a standalone question using the chat history.
4. The closest chunks are retrieved.
5. Grok answers using only those chunks.
6. The page numbers from the chunks are shown under the answer.

## Running it locally

```bash
git clone https://github.com/akashkashyap000/Rag-Agent # Repo URL
cd Rag-Agent # Repo Name
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` and add your keys:

```toml
# Add your API Keys
GOOGLE_API_KEY = "..."
XAI_API_KEY = "..."
```
Then start the app:

```bash
streamlit run app.py
```

To deploy on Streamlit Cloud, push the repo (keep `secrets.toml` in `.gitignore`) and paste the same keys under App settings > Secrets.

## Things to know

- It only works as well as the PDFs you give it. Scanned PDFs with no selectable text won't be read.
- If the answer isn't in the documents, it's supposed to say so, but it can still get things wrong sometimes. That's why the page citations are there.
- <!-- TODO: add one real problem you hit while building this and how you fixed it. This is the part recruiters actually like to read. -->

## What I'd like to add

- Uploading your own PDFs from the app
- Better ranking of the retrieved chunks
- A small set of test questions to measure answer quality

## Contact

Akash Kashyap
akashkashyap2799@gmail.com
GitHub: (https://github.com/akashkashyap000)
LinkedIn: https://www.linkedin.com/in/akash-kashyap-1357a3321/  check this readme is good# Rag Agent
