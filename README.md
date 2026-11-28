# Chat with PDF (RAG)

Upload a PDF and ask questions about it. Answers come only from the document, with page numbers.

## How it works

PDF → text per page → overlapping chunks → embeddings (Gemini) → stored in Qdrant → question embedded → top matching chunks retrieved → LLM answers using only those chunks.

## Tech stack

Node.js, Express, Google Gemini API, Qdrant (vector database), pdf-parse, Multer

## Features

- Separate upload (index once) and ask endpoints
- Overlapping chunking with page numbers stored
- Answers filtered per document (no mixing between PDFs)
- Similarity threshold, so unrelated questions get "I don't know"
- Source pages returned with every answer
- Simple chat frontend with conversation history
- Rate limiting, file type check, 10 MB upload limit

## Run it locally

1. Clone the repo and go into the server folder:
   ```bash
   git clone https://github.com/ajayydubey/chat-with-pdf-rag.git
   cd chat-with-pdf-rag/server
   npm install
   ```
2. Copy `.env.example` to `.env` and fill in your Gemini and Qdrant keys.
3. Start the server:
   ```bash
   node index.js
   ```
4. Open http://localhost:3000

## Evaluation

[Write your result here once you run eval.js, for example: "Correct page retrieved in the top 4 for 15/17 test questions."]

## Limitations

- Scanned PDFs (images of text) are not supported, because there is no OCR
- Tables and images inside PDFs are not understood
- Retrieval quality depends on chunk size, which is not tuned yet
- Only plain text answers, with no streaming

## Possible improvements

Streaming responses, OCR support, re-ranking, user accounts.