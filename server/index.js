require('dotenv').config();
const express = require('express');
const multer = require('multer');
const { PDFParse } = require('pdf-parse');
const fs = require('fs');
const crypto = require('crypto');
const cors = require('cors');
const rateLimit = require('express-rate-limit');
const { GoogleGenAI } = require('@google/genai');
const { QdrantClient } = require('@qdrant/js-client-rest');

const COLLECTION = 'pdf-docs';
const EMBED_MODEL = process.env.EMBED_MODEL;
const EMBED_DIM = Number(process.env.EMBED_DIM);
const CHAT_MODEL = process.env.CHAT_MODEL;
const MIN_SCORE = Number(process.env.MIN_SCORE || 0.3);

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static('public')); // serves the simple frontend
app.use(rateLimit({ windowMs: 60 * 1000, limit: 30 })); // 30 requests/min per user

// Only accept PDFs, max 10 MB
const upload = multer({
  dest: 'uploads/',
  limits: { fileSize: 10 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    if (file.mimetype === 'application/pdf') cb(null, true);
    else cb(new Error('Only PDF files are allowed'));
  },
});

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const qdrant = new QdrantClient({
  url: process.env.QDRANT_URL,
  apiKey: process.env.QDRANT_API_KEY,
  checkCompatibility: false,
});

// ---------- Helpers ----------

async function createEmbedding(text) {
  const response = await ai.models.embedContent({
    model: EMBED_MODEL,
    contents: text,
  });
  return response.embeddings[0].values;
}

// Embed several chunks at a time (5 in parallel) to be faster but avoid rate limits
async function embedMany(texts, batchSize = 5) {
  const out = [];
  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize);
    const vectors = await Promise.all(batch.map(createEmbedding));
    out.push(...vectors);
  }
  return out;
}

// Split text into ~800 character pieces that overlap by 150 characters
function chunkText(text, size = 800, overlap = 150) {
  const clean = text.replace(/\s+/g, ' ').trim();
  const chunks = [];
  let start = 0;
  while (start < clean.length) {
    chunks.push(clean.slice(start, start + size));
    if (start + size >= clean.length) break;
    start += size - overlap;
  }
  return chunks;
}

// Create the Qdrant collection on startup if it doesn't exist
async function setupQdrant() {
  const { exists } = await qdrant.collectionExists(COLLECTION);
  if (!exists) {
    await qdrant.createCollection(COLLECTION, {
      vectors: { size: EMBED_DIM, distance: 'Cosine' },
    });
    await qdrant.createPayloadIndex(COLLECTION, {
      field_name: 'docId',
      field_schema: 'keyword',
    });
    console.log('Collection created');
  }
}

// ---------- Routes ----------

// 1) Index a PDF (do this once per PDF)
app.post('/upload', upload.single('pdf'), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: 'No PDF file uploaded' });

  let parser;
  try {
    const buffer = fs.readFileSync(req.file.path);
    parser = new PDFParse({ data: buffer });
    const result = await parser.getText();
    await parser.destroy();
    parser = null;

    // Use per-page text if available so we can store page numbers
    const pages = result.pages?.length
      ? result.pages
      : [{ num: 1, text: result.text }];

    const records = [];
    for (const page of pages) {
      for (const chunk of chunkText(page.text || '')) {
        if (chunk.length > 30) records.push({ text: chunk, page: page.num });
      }
    }

    if (records.length === 0) {
      return res.status(422).json({ error: 'No readable text found (scanned PDF?)' });
    }

    const docId = crypto.randomUUID();
    const vectors = await embedMany(records.map((r) => r.text));

    const points = records.map((r, i) => ({
      id: crypto.randomUUID(),
      vector: vectors[i],
      payload: {
        docId,
        filename: req.file.originalname,
        page: r.page,
        text: r.text,
      },
    }));

    for (let i = 0; i < points.length; i += 100) {
      await qdrant.upsert(COLLECTION, { wait: true, points: points.slice(i, i + 100) });
    }

    res.json({ docId, filename: req.file.originalname, chunks: points.length });
  } catch (error) {
    console.error('Upload error:', error);
    res.status(500).json({ error: 'Failed to process PDF' });
  } finally {
    if (parser) await parser.destroy().catch(console.error);
    fs.unlink(req.file.path, (err) => {
      if (err) console.error('File cleanup error:', err);
    });
  }
});

// 2) Ask a question about an indexed PDF
app.post('/ask', async (req, res) => {
  const { docId, question, history = [] } = req.body;

  if (!docId || !question || !question.trim()) {
    return res.status(400).json({ error: 'docId and question are required' });
  }

  try {
    const questionVector = await createEmbedding(question);

    const search = await qdrant.query(COLLECTION, {
      query: questionVector,
      filter: { must: [{ key: 'docId', match: { value: docId } }] },
      limit: 4,
      with_payload: true,
    });

    const hits = search.points.filter((p) => p.score >= MIN_SCORE);
    if (hits.length === 0) {
      return res.json({ answer: "I couldn't find anything relevant in this PDF.", sources: [] });
    }

    const context = hits
      .map((h) => `[Page ${h.payload.page}] ${h.payload.text}`)
      .join('\n\n');

    const chatHistory = history
      .slice(-6)
      .map((m) => `${m.role}: ${m.text}`)
      .join('\n');

    const prompt = `You are a helpful assistant answering questions about a PDF.
Use ONLY the context below. If the answer is not in the context, say "I don't know based on this document."
Mention page numbers when helpful.
Reply in plain text only. Do not use markdown, asterisks, or bullet symbols.

Context:
${context}

Conversation so far:
${chatHistory}

Question: ${question}`;

    const response = await ai.models.generateContent({
      model: CHAT_MODEL,
      contents: prompt,
    });

    const answer = response.text;
    const notFound = answer.toLowerCase().includes("i don't know");

    res.json({
      answer,
      sources: notFound
        ? []
        : hits.map((h) => ({
            page: h.payload.page,
            score: Number(h.score.toFixed(3)),
            text: h.payload.text.slice(0, 200),
          })),
    });
  }catch (error) {
    console.error('Ask error:', error);
    res.status(500).json({ error: 'Failed to answer question' });
  }
});

// Handle upload errors (wrong file type, too large)
app.use((err, req, res, next) => {
  res.status(400).json({ error: err.message });
});

setupQdrant()
  .then(() => app.listen(3000, () => console.log('Server running on http://localhost:3000')))
  .catch((err) => {
    console.error('Startup failed:', err);
    process.exit(1);
  });