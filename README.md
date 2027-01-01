# Edith: Beginner-Friendly AI Study Assistant (RAG)

Welcome to **Edith**! Edith is an educational, production-style AI study companion built with **Java 21/25**, **Spring Boot 3.3.5**, **Apache PDFBox**, and **Spring AI**.

The core mission of Edith is to allow students to upload course materials or textbook chapters in PDF format, index the concepts using vector embeddings, and ask natural-language questions to receive accurate, context-aware answers grounded strictly in the source material (avoiding hallucinations).

---

## 🏛️ High-Level System Architecture

Edith follows a **Layered Monolith Architecture**. We intentionally avoid microservices and distributed complexity so that every step of the Retrieval-Augmented Generation (RAG) lifecycle is clear, transparent, and debuggable in pure Java.

```
+-------------------------------------------------------------------------+
|                          Web / Browser Client                           |
|      (Vanilla HTML5, CSS3, JavaScript Fetch API - No Node/Webpack)      |
+------------------------------------+------------------------------------+
                                     |  HTTP REST
                                     v
+-------------------------------------------------------------------------+
|                           Presentation Layer                            |
|  - DocumentController (PDF Upload)                                      |
|  - QueryController    (Question Answering)                              |
|  - HealthController   (System Status & Diagnostics)                     |
+------------------------------------+------------------------------------+
                                     |  DTOs / Method Calls
                                     v
+-------------------------------------------------------------------------+
|                             Service Layer                               |
|  - PdfService         (Parses & sanitizes raw PDF text via PDFBox)      |
|  - ChunkingService    (Splits text into overlapping semantic windows)   |
|  - RagService         (Coordinates retrieval and LLM prompt synthesis)  |
+------------------------------------+------------------------------------+
                                     |  Domain Objects
                                     v
+-------------------------------------------------------------------------+
|                     AI & Vector Store Integration                       |
|  - SimpleVectorStore  (In-memory cosine similarity vector index)        |
|  - EmbeddingModel     (Gemini + local lexical fallback + disk cache)    |
|  - ChatModel          (Gemini + automatic Groq failover)                |
+-------------------------------------------------------------------------+
```

---

## 🔄 Core RAG Lifecycle

Edith executes two primary data workflows:

### 1. Ingestion Pipeline (Upload -> Index)
1. **PDF Upload**: User uploads a document via `POST /api/documents/upload`.
2. **Text Extraction**: `PdfService` parses the document using Apache PDFBox 3.
3. **Chunking**: `ChunkingService` breaks continuous text into uniform chunks (default `1600` characters with a `160`-character overlap) to preserve contextual boundaries.
4. **Vector Embedding**: Each chunk is transformed into a dense numerical vector via the `EmbeddingModel`.
5. **Vector Indexing**: Chunks and their vectors are stored in memory using `SimpleVectorStore`.

### 2. Retrieval & Generation Pipeline (Query -> Answer)
1. **User Query**: Student submits a question via `POST /api/query`.
2. **Query Embedding**: The user's question is converted into a vector in the same semantic space.
3. **Similarity Search**: Cosine similarity matches the top $k$ most relevant text chunks from the vector store.
4. **Prompt Augmentation**: A structured prompt is synthesized containing:
   - System instructions ("Answer strictly using the provided context").
   - Retrieved context chunks.
   - Student's question.
5. **Generation**: The `ChatModel` generates a grounded response, citing relevant context.

---

## 📋 Implementation Roadmap

| Stage | Focus Area | Status | Description |
|---|---|---|---|
| **Stage 1** | **Spring Boot Foundation** | **Completed** | Maven setup, application configuration, diagnostic health endpoint, initial tests. |
| **Stage 2** | **PDF Upload & Text Extraction** | **Completed** | Multipart upload, Apache PDFBox 3 integration, magic byte validation, page-level text extraction. |
| **Stage 3** | **Text Chunking Strategy** | **Completed** | Sliding window algorithm, configurable overlap, InMemoryDocumentStore, chunk inspection endpoint. |
| **Stage 4** | **Embeddings & Vector Storage** | **Completed** | Spring AI `SimpleVectorStore` with batched indexing, persistent SHA-256 embedding cache, Gemini → local lexical embedding fallback, top-k similarity search, stale chunk eviction. |
| **Stage 5** | **RAG Question Answering** | **Completed** | Prompt templating, RagService, QueryController, grounded answer synthesis, Gemini → Groq chat failover (`FallbackChatModel`), authoritative Java citations, insufficient-context guardrails. |
| **Stage 6** | **Simple Frontend** | **Completed** | Clean AI dashboard in vanilla HTML5/CSS3/JS (edith-frontend), drag-and-drop PDF upload, indexing action, citation drawer, provider/fallback badge, auto local/deployed API URL detection, CORS enablement. |
| **Stage 7** | **Testing & Integration** | **Completed** | Comprehensive 109-test regression suite, native Gemini and Groq failover unit tests, local embedding fallback pinning tests, evidence sufficiency heuristic, encrypted PDF detection, automated E2E script. |
| **Stage 8** | **Interview Preparation Guide** | *Upcoming* | Deep architectural Q&A, trade-off analysis, resume-ready bullet points. |

---

## 🚀 Running & Testing the Application

### Prerequisites
- **Java 21+** (or Java 25 LTS)
- Maven (or bundled `./mvnw` / `mvnw.cmd`)
- Python 3 (or any static HTTP server for serving the frontend)

### Running the Full Automated Backend Test Suite (109 Tests)
```bash
# Windows
.\mvnw.cmd test

# Linux / macOS
./mvnw clean test
```

### Running the End-to-End Pipeline Integration Test (HTTP Lifecycle)
When the Spring Boot backend is running on `http://localhost:8080`:
```bash
python test_e2e_pipeline.py
```

### AI Mode Configuration (`gemini`, `groq`, or `offline`)

Edith supports three Spring profiles, plus automatic Gemini → Groq chat fallback in the default `gemini` profile:

1. **Gemini Mode (Default) + Optional Groq Chat Fallback:** Uses Google Gemini's native REST API (`gemini-3.5-flash-lite` + `gemini-embedding-001` via `batchEmbedContents`).
   Get a free API key from Google AI Studio and set it in your environment (never commit or hardcode keys):
   ```powershell
   # Windows PowerShell
   $env:GEMINI_API_KEY="your-gemini-api-key"
   # Optional overrides:
   # $env:GEMINI_CHAT_MODEL="gemini-3.5-flash-lite"
   # $env:GEMINI_EMBEDDING_MODEL="gemini-embedding-001"
   # $env:GEMINI_LOCAL_EMBEDDING_FALLBACK="true"      # Set to false to disable local embedding fallback

   # Optional automatic Groq chat fallback whenever Gemini chat fails (rate limit, quota, 5xx, timeout):
   $env:GROQ_API_KEY="your-groq-api-key"
   # Optional Groq overrides:
   # $env:GROQ_BASE_URL="https://api.groq.com/openai/v1" # Any OpenAI-compatible base URL
   # $env:GROQ_CHAT_MODEL="openai/gpt-oss-120b"
   # $env:GROQ_FALLBACK_ENABLED="true"                  # Set to false to disable fallback
   ```
   ```bash
   # Linux / macOS
   export GEMINI_API_KEY="your-gemini-api-key"
   # Optional Groq chat fallback:
   export GROQ_API_KEY="your-groq-api-key"
   ```
   When Gemini fails on chat generation, Edith automatically answers using Groq and marks the response with `provider: "groq"` and `usedFallback: true` (shown as a **Groq (fallback)** badge in the UI). Because GroqCloud does not provide a native embeddings API, when Gemini's embedding quota is exhausted during PDF indexing, Edith automatically falls back to `DeterministicLocalEmbeddingModel` (`GEMINI_LOCAL_EMBEDDING_FALLBACK=true` by default) so indexing succeeds and Q&A still runs on Groq. Searches for a locally-indexed document stay pinned to local embeddings; if Gemini fails while searching a Gemini-indexed document, Edith returns HTTP `503` prompting you to click **Re-index Document** instead of mixing vector spaces. If `GEMINI_API_KEY` is blank and `GROQ_API_KEY` is set, Edith starts with Groq chat paired with `DeterministicLocalEmbeddingModel`.

2. **Standalone Groq Mode:** Uses Groq's OpenAI-compatible REST API (`openai/gpt-oss-120b`) for chat paired with `DeterministicLocalEmbeddingModel` for local lexical embeddings (no Gemini key required).
   ```powershell
   # Windows PowerShell
   $env:GROQ_API_KEY="your-groq-api-key"
   .\mvnw.cmd spring-boot:run "-Dspring-boot.run.profiles=groq"
   ```
   ```bash
   # Linux / macOS
   export GROQ_API_KEY="your-groq-api-key"
   ./mvnw spring-boot:run -Dspring-boot.run.profiles=groq
   ```

3. **Offline Mode (No API key required):** Uses `DeterministicLocalChatModel` and `DeterministicLocalEmbeddingModel` (`@Profile("offline")`) for offline demos and CI. All Spring Boot integration tests run automatically under the `offline` profile.
   ```powershell
   # Windows PowerShell
   .\mvnw.cmd spring-boot:run "-Dspring-boot.run.profiles=offline"
   ```
   ```bash
   # Linux / macOS
   ./mvnw spring-boot:run -Dspring-boot.run.profiles=offline
   ```

### 1. Starting the Spring Boot Backend (Port 8080)
```bash
# Windows
.\mvnw.cmd spring-boot:run

# Linux / macOS
./mvnw spring-boot:run
```

> **IntelliJ IDEA shortcut:** Open the project folder, select **JDK 21** (or 25) in *Project Structure* and **Bundled (Maven 3)** in *Settings → Build Tools → Maven*. In *Edit Configurations → EdithApplication → Modify options → Environment variables*, set `GEMINI_API_KEY=...` (and optionally `GROQ_API_KEY=...`, or set *Active profiles* to `groq` / `offline`), and run `EdithApplication`. Right-click `edith-frontend/index.html` → **Open In → Browser** without needing Python.

### 2. Starting the Frontend Dashboard (Port 3000)
In a separate terminal window:
```bash
python -m http.server 3000 --directory edith-frontend
```
Then open your browser and navigate to: **`http://localhost:3000`**

### Deployment
- **Backend (Render via `Dockerfile`):** Builds with Maven + Java 21 and runs on `eclipse-temurin:21-jre` using `PORT` (default `8080`), `GEMINI_API_KEY` (and optional `GROQ_API_KEY`, or `SPRING_PROFILES_ACTIVE=groq`/`offline`), and `CORS_ALLOWED_ORIGINS`.
- **Frontend (Netlify via `netlify.toml`):** Publishes `edith-frontend/` directly with no build step; `edith-frontend/js/config.js` automatically selects `http://localhost:8080` on `localhost`/`127.0.0.1`/`file://` and `https://edith-xk46.onrender.com` when deployed.

---

## 📡 API Endpoints

### 1. Diagnostic Health Check
- **Endpoint:** `GET /api/health`
- **Response:** `200 OK`
```json
{
  "status": "UP",
  "appName": "edith",
  "timestamp": "2026-10-17T14:48:00.000Z",
  "stage": "Gemini (gemini-3.5-flash-lite / gemini-embedding-001) + Groq chat fallback (openai/gpt-oss-120b) + local embedding fallback"
}
```

### 2. Document Upload & Text Extraction
- **Endpoint:** `POST /api/documents/upload`
- **Content-Type:** `multipart/form-data`
- **Parameter:** `file` (a valid `.pdf` binary)

#### cURL Example:
```bash
curl -X POST http://localhost:8080/api/documents/upload \
  -F "file=@/path/to/lecture-notes.pdf"
```

#### Success Response (`200 OK`):
```json
{
  "filename": "lecture-notes.pdf",
  "totalPages": 2,
  "totalCharacters": 1540,
  "pages": [
    {
      "pageNumber": 1,
      "characterCount": 820,
      "preview": "Chapter 1: Object-Oriented Principles. Encapsulation hide internal state..."
    },
    {
      "pageNumber": 2,
      "characterCount": 720,
      "preview": "Polymorphism allows subclasses to define customized behavior while..."
    }
  ],
  "message": "Successfully parsed 2 pages (1540 characters). Ready for chunking."
}
```

#### Error Responses:
- **`400 Bad Request`**: Missing file, non-PDF extension, or magic byte header mismatch (disguised text files).
  ```json
  {
    "timestamp": "2026-10-17T14:48:21.000Z",
    "status": 400,
    "error": "Bad Request",
    "message": "File header is not a valid PDF document (magic byte signature mismatch).",
    "path": "/api/documents/upload"
  }
  ```
- **`413 Payload Too Large`**: Uploaded file exceeds the 20MB limit configured in `application.yml`.
- **`422 Unprocessable Entity`**: Corrupted PDF binary stream, password-protected PDF, or textless scanned/image-only PDF.
  ```json
  {
    "timestamp": "2026-10-17T14:48:21.000Z",
    "status": 422,
    "error": "Unprocessable Entity",
    "message": "The uploaded PDF does not contain extractable text. Scanned image-only PDFs without an OCR text layer are not supported.",
    "path": "/api/documents/upload"
  }
  ```

### 3. Chunk Inspection Endpoint (Stage 3)
- **Endpoint:** `GET /api/documents/chunks`
- **Description:** Returns the text chunks, window metrics, and page citations generated from the active document held in `InMemoryDocumentStore`.

#### cURL Example:
```bash
curl -X GET http://localhost:8080/api/documents/chunks
```

#### Success Response (`200 OK`):
```json
{
  "filename": "lecture-notes.pdf",
  "totalPages": 2,
  "totalChunks": 4,
  "chunkSize": 1600,
  "overlap": 160,
  "chunks": [
    {
      "chunkId": "lecture-notes.pdf-p1-c0",
      "text": "Chapter 1: Principles of Object-Oriented Programming...",
      "pageNumber": 1,
      "chunkIndex": 0,
      "sourceFilename": "lecture-notes.pdf",
      "characterCount": 500
    },
    {
      "chunkId": "lecture-notes.pdf-p1-c1",
      "text": "...Programming language paradigms and encapsulation...",
      "pageNumber": 1,
      "chunkIndex": 1,
      "sourceFilename": "lecture-notes.pdf",
      "characterCount": 370
    }
  ],
  "message": "Generated 4 chunks from 2 pages with chunk-size=1600 and overlap=160."
}
```

#### No Document Uploaded Response (`404 Not Found`):
```json
{
  "timestamp": "2026-10-17T16:20:00.000Z",
  "status": 404,
  "error": "Not Found",
  "message": "No document has been uploaded yet. Please upload a PDF first via POST /api/documents/upload",
  "path": "/api/documents/chunks"
}
```

### 4. Vector Store Indexing (Stage 4)
- **Endpoint:** `POST /api/documents/index`
- **Description:** Takes the active document from `InMemoryDocumentStore`, chunks it, converts chunks to Spring AI `Document` entities with citation metadata, and indexes them in `SimpleVectorStore`. If an older document was previously indexed, its vectors are automatically evicted to prevent stale results.

#### cURL Example:
```bash
curl -X POST http://localhost:8080/api/documents/index
```

#### Success Response (`200 OK`):
```json
{
  "documentId": "doc-7f1a3b8c",
  "filename": "lecture-notes.pdf",
  "totalChunksIndexed": 4,
  "message": "Successfully indexed 4 chunks for document 'lecture-notes.pdf'. Ready for vector search."
}
```

### 5. Semantic Similarity Search (Stage 4)
- **Endpoint:** `POST /api/documents/search`
- **Content-Type:** `application/json`
- **Description:** Performs top-$k$ similarity search against indexed vector chunks using the active embedding model (Gemini or Local).

#### Request Body (`SearchQueryRequest`):
```json
{
  "query": "What is encapsulation in object-oriented programming?",
  "topK": 3,
  "minThreshold": 0.0
}
```

#### Success Response (`200 OK`):
```json
{
  "query": "What is encapsulation in object-oriented programming?",
  "documentId": "doc-7f1a3b8c",
  "totalMatches": 2,
  "results": [
    {
      "chunkId": "doc-7f1a3b8c-lecture-notes_pdf-p1-c0",
      "documentId": "doc-7f1a3b8c",
      "text": "Chapter 1: Principles of Object-Oriented Programming. Encapsulation hides internal state...",
      "pageNumber": 1,
      "chunkIndex": 0,
      "sourceFilename": "lecture-notes.pdf",
      "score": 0.8421
    },
    {
      "chunkId": "doc-7f1a3b8c-lecture-notes_pdf-p1-c1",
      "documentId": "doc-7f1a3b8c",
      "text": "...Programming language paradigms and encapsulation restrict direct access...",
      "pageNumber": 1,
      "chunkIndex": 1,
      "sourceFilename": "lecture-notes.pdf",
      "score": 0.6514
    }
  ]
}
```

### 6. RAG Question Answering (Stage 5)
- **Endpoint:** `POST /api/query`
- **Content-Type:** `application/json`
- **Description:** Takes a student's natural-language question, retrieves the most relevant chunks from the indexed document via `VectorStoreService`, formats an augmented prompt with strict grounding rules, queries the `ChatModel`, and returns an authoritative answer with page citations.

#### cURL Example:
```bash
curl -X POST http://localhost:8080/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is encapsulation in object-oriented programming?",
    "topK": 2,
    "minThreshold": 0.0
  }'
```

#### Success Response (`200 OK`):
```json
{
  "question": "What is encapsulation in object-oriented programming?",
  "answer": "Based on [Page 1], Principles of Object-Oriented Programming. Encapsulation hides internal object state.",
  "citations": [
    {
      "pageNumber": 1,
      "sourceFilename": "oop-study-guide.pdf",
      "chunkId": "doc-7f1a3b8c-oop-study-guide_pdf-p1-c0",
      "score": 0.8523,
      "textPreview": "Principles of Object-Oriented Programming. Encapsulation hides internal object state..."
    }
  ],
  "documentId": "doc-7f1a3b8c",
  "hasSufficientContext": true,
  "provider": "gemini",
  "usedFallback": false
}
```
*(If Gemini fails and Groq answers, `"provider"` is `"groq"` and `"usedFallback"` is `true`.)*

#### Insufficient Context Response (`200 OK`):
When the uploaded document does not contain relevant information for the question (e.g. asking about Quantum Physics against a Cooking recipe PDF):
```json
{
  "question": "What is quantum entanglement?",
  "answer": "The uploaded study document does not contain relevant information to answer this question.",
  "citations": [],
  "documentId": "doc-7f1a3b8c",
  "hasSufficientContext": false,
  "provider": null,
  "usedFallback": false
}
```

#### Error Responses:
- **`400 Bad Request`**: Blank or missing question string.
- **`404 Not Found`**: No document has been indexed yet.
- **`429 Too Many Requests`**: Upstream AI provider rate limit or daily quota exceeded (when no fallback succeeds or fallback is disabled).
- **`503 Service Unavailable`**: Gemini embeddings failed while searching a document indexed with Gemini embeddings; re-index the document to switch cleanly to local lexical embeddings.




