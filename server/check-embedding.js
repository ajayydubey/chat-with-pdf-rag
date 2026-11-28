require('dotenv').config();
const { GoogleGenAI } = require('@google/genai');
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

(async () => {
  const r = await ai.models.embedContent({
    model: process.env.EMBED_MODEL,
    contents: 'Hello world by AJ',
  });
  console.log('Vector size is:', r.embeddings[0].values.length);
})();