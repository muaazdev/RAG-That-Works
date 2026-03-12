# Star Wars RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that lets you ask questions about the Star Wars original trilogy — answered strictly from the actual movie scripts.

## How it works

1. **Scrapes** the original trilogy scripts (Episodes IV, V, VI) from [imsdb.com](https://www.imsdb.com) using `requests` + `BeautifulSoup4`
2. **Chunks** each script using `RecursiveCharacterTextSplitter` with scene-aware separators (`INT.`/`EXT.` markers)
3. **Embeds** chunks with OpenAI `text-embedding-3-small` and stores them in a local **Qdrant** vector database (`.db/`)
4. On subsequent runs, the existing collection is reused — no re-scraping needed
5. **Retrieves** the top-15 most relevant chunks per query and feeds them to GPT as context
6. Answers are grounded in the scripts — if it's not in the scripts, the bot says so

## Tech Stack

| Layer | Library |
|---|---|
| LLM & Embeddings | `langchain-openai` (GPT + `text-embedding-3-small`) |
| Orchestration | `langchain`, `langchain-core` |
| Text Splitting | `langchain-text-splitters` |
| Vector Store | `qdrant-client` + `langchain-qdrant` (local persistence) |
| Web Scraping | `requests` + `beautifulsoup4` |
| Config | `python-dotenv` |
| Package Manager | `uv` |
| Python | `>=3.12` |

## Setup

1. **Install dependencies** (using [uv](https://github.com/astral-sh/uv)):
   ```bash
   uv sync
   ```

2. **Set your OpenAI API key** in a `.env` file:
   ```
   OPENAI_API_KEY=sk-...
   ```

3. **Run the chatbot:**
   ```bash
   uv run main.py
   ```

   On first run, the scripts are scraped, chunked, embedded, and stored locally. Subsequent runs load directly from the `.db/` cache.

## Usage

```
You: Who is Luke Skywalker's father?
Star Wars Movie Expert: ...

You: What does Yoda say about the Force?
Star Wars Movie Expert: ...

You: exit
```

Type `exit` or `quit` to stop.

## Scripts Indexed

- Star Wars: A New Hope (Episode IV)
- Star Wars: The Empire Strikes Back (Episode V)
- Star Wars: Return of the Jedi (Episode VI)
