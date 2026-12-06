# RAG Agent

A chatbot that answers questions from a set of PDFs and tells you which page each answer came from.

**Live app:** [rag-agent.streamlit.app](https://rag-agent-xbcydhgvbzyldbchlhetqs.streamlit.app/)
(The app sleeps when nobody has used it for a while. If you see a "wake up" button, click it and give it a few seconds.)

![Chat](UI/CHAT.png)
![Follow-up question](UI/Follow-up.png)
![Answer with page citations](UI/Sources.png)

## Why I built this

I wanted to see how a RAG pipeline works end to end instead of just reading about it. Asking an LLM about a long document usually ends in confident answers you can't check. So I built something where the answer comes from the document itself, and every reply points to a page number you can open and verify.

## What it does

- Reads 5 PDFs (1,000+ pages) and splits them into 3,093 chunks that can be searched
- Finds the most relevant chunks for a question and gives them to the LLM as context
- Rewrites follow-up questions so they make sense on their own. If you ask "and what are its limits?", it first works out what "its" refers to from the chat history, then searches
- Shows the PDF page numbers behind every answer
- Lets you change how many chunks are retrieved (retrieval depth) from the sidebar
- Has suggested starter questions and a button to clear the conversation
- Keeps API keys in Streamlit secrets, so nothing sensitive is in the repo

## Stack

- Python
- LangChain
- Gemini Embeddings for the vectors
- Chroma as the vector store
- Grok (xAI) for generating answers
- Streamlit for the UI, hosted on Streamlit Cloud

## How it works

1. Each PDF is loaded page by page, so the page number stays attached to its text.
2. The text is split into chunks and embedded with Gemini.
3. When you ask something, a follow-up gets rewritten into a standalone question using the chat history.
4. The closest chunks are retrieved.
5. Grok answers using only those chunks.
6. The page numbers from the chunks are shown under the answer.

## Project structure

```
Data/                      source PDFs (the SQL book is not included)
UI/                        screenshots of the app
chroma_db/                 saved vector store
App.py                     Streamlit app
Ingest_Retrieval.ipynb     notebook for loading, chunking, embedding and retrieval
RagChain.ipynb             notebook for the full question-answer chain
requirements.txt
```

The vector store in `chroma_db/` was built from all 5 PDFs, so the app works without the SQL book file being in the repo.

## Running it locally

```bash
git clone https://github.com/akashkashyap000/Rag-Agent
cd Rag-Agent
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` and add your own keys:

```toml
GOOGLE_API_KEY = "..."
XAI_API_KEY = "..."
```

Then start the app:

```bash
streamlit run App.py
```

To deploy on Streamlit Cloud, push the repo (keep `secrets.toml` in `.gitignore`), set the main file to `App.py`, and paste the same keys under App settings > Secrets.

## Things to know

- It only works as well as the PDFs you give it. Scanned PDFs with no selectable text won't be read.
- If the answer isn't in the documents, it's supposed to say so, but it can still get things wrong sometimes. That's why the page citations are there.

## What I'd like to add

- Uploading your own PDFs from the app
- Better ranking of the retrieved chunks
- A small set of test questions to measure answer quality

## Contact

- Akash Kashyap
- akashkashyap2799@gmail.com
- [GitHub](https://github.com/akashkashyap000)
- [LinkedIn](https://www.linkedin.com/in/akash-kashyap-1357a3321/)
