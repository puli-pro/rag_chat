const express = require("express");
const cors = require("cors");
const dotenv = require("dotenv");
const { AzureOpenAI } = require("openai");
const { SearchClient, AzureKeyCredential } = require("@azure/search-documents");

dotenv.config();

const app = express();

app.use(cors());
app.use(express.json());
function normalizeOpenAIEndpoint(endpoint) {
  if (!endpoint) {
    throw new Error("AZURE_OPENAI_ENDPOINT is not set.");
  }

  return endpoint
    .trim()
    .replace(/\/openai\/deployments\/.*$/, "")
    .replace(/\/chat\/completions.*$/, "")
    .replace(/\/$/, "");
}

const openaiClient = new AzureOpenAI({
  endpoint: normalizeOpenAIEndpoint(process.env.AZURE_OPENAI_ENDPOINT),
  apiKey: process.env.AZURE_OPENAI_API_KEY,
  apiVersion: process.env.AZURE_OPENAI_API_VERSION
});

const searchClient = new SearchClient(
  process.env.AZURE_SEARCH_ENDPOINT,
  process.env.AZURE_SEARCH_INDEX,
  new AzureKeyCredential(process.env.AZURE_SEARCH_KEY)
);

async function createEmbedding(text) {
  const response = await openaiClient.embeddings.create({
    model: process.env.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
    input: text
  });

  return response.data[0].embedding;
}

async function hybridSearch(question) {
  const questionVector = await createEmbedding(question);

  const searchResults = await searchClient.search(question, {
    top: 5,
    vectorSearchOptions: {
      queries: [
        {
          kind: "vector",
          vector: questionVector,
          fields: ["text_vector"],
          kNearestNeighborsCount: 5
        }
      ]
    },
    select: ["chunk_id", "chunk", "title"]
  });

  const documents = [];

  for await (const result of searchResults.results) {
    documents.push({
      score: result.score,
      chunk_id: result.document.chunk_id,
      content: result.document.chunk || result.document.content || "",
      source: result.document.title || result.document.source || "Unknown source",
      date: result.document.date || null,
      access_group: result.document.access_group || null
    });
  }

  return documents;
}

async function generateAnswer(question, documents) {
  const context = documents
    .map((doc, index) => {
      return `Source ${index + 1}: ${doc.source || "Unknown source"}\n${doc.content}`;
    })
    .join("\n\n");

  const response = await openaiClient.chat.completions.create({
    model: process.env.AZURE_OPENAI_CHAT_DEPLOYMENT,
    messages: [
      {
        role: "system",
        content:
          "You are a corporate policy chatbot. Answer only from the provided context. If the answer is not available in the context, say: The information is not available in the uploaded documents. Include source names when available."
      },
      {
        role: "user",
        content: `Question: ${question}\n\nContext:\n${context}`
      }
    ],
    temperature: 0.2,
    max_tokens: 700
  });

  return response.choices[0].message.content;
}

app.post("/ask", async (req, res) => {
  try {
    const { question } = req.body;

    if (!question || question.trim() === "") {
      return res.status(400).json({
        error: "Question is required"
      });
    }

    const documents = await hybridSearch(question);
    const answer = await generateAnswer(question, documents);

    res.json({
      question,
      answer,
      sources: documents.map((doc) => ({
        source: doc.source,
        chunk_id: doc.chunk_id,
        score: doc.score
      }))
    });
  } catch (error) {
    console.error("Application error:", error);

    res.status(500).json({
      error: "Something went wrong while processing the request.",
      details: error.message
    });
  }
});

app.get("/", (req, res) => {
  res.send("Hybrid RAG backend is running.");
});

const port = process.env.PORT || 3000;

app.listen(port, () => {
  console.log(`Hybrid RAG backend running on port ${port}`);
});
