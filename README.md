<div align="center">

# 📚 DocLens RAG

### Your documents. Clearer answers.

Ask questions, explore diagrams, and summarize documents — with sources you can inspect.

<p>
  <img src="https://img.shields.io/badge/Python-3.13%2B-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white" alt="Python 3.13 or later" />
  <img src="https://img.shields.io/badge/Streamlit-Interface-FF4B4B?style=for-the-badge&amp;logo=streamlit&amp;logoColor=white" alt="Streamlit interface" />
  <img src="https://img.shields.io/badge/Groq-LLM_%2B_Vision-F55036?style=for-the-badge" alt="Groq LLM and vision" />
  <img src="https://img.shields.io/badge/ChromaDB-Vector_Search-7C3AED?style=for-the-badge" alt="ChromaDB vector search" />
</p>

**PDF · Word · CSV · TXT** &nbsp; / &nbsp; **Local OCR** &nbsp; / &nbsp; **Visual interpretation**

[Explore features](#-built-for-more-than-plain-text) · [Get started](#-quick-start) · [How it works](#-under-the-hood) · [Configuration](#-configuration)

</div>

---

## ✨ Built for more than plain text

Useful information is often buried in scanned pages, screenshots, tables, and diagrams. **DocLens RAG** brings those pieces into a document Q&A workflow: extract the content, inspect what was read, and ask questions with source references.

| 🔎 Ask with context | 👁️ Read beyond selectable text | 📝 Get the bigger picture |
| :--- | :--- | :--- |
| Search document chunks using semantic similarity and generate answers with source citations. | Combine local OCR with Groq visual descriptions of screenshots, controls, arrows, and diagrams. | Generate document summaries from extracted content through a map/reduce workflow. |
| **Check the evidence:** expand retrieved sources to see excerpts and locations. | **Inspect extraction:** preview text, OCR/vision status, and warnings before relying on an answer. | **Choose your workflow:** RAG, Summarization, or Both. |

### Questions you can explore

> “What steps does the screenshot show for adding a user?”
>
> “What does the arrow in this diagram connect?”
>
> “Summarize the key ideas and conclusions in this document.”

Answers depend on the extracted evidence. Visual interpretations are labeled as model-generated so you can verify them against the original.

## 🚀 Quick start

**Prerequisites:** Python **3.13+**, `uv`, and a Groq API key for answers, summaries, and vision. The commands below use **Windows PowerShell** from the project directory.

### 01 · Install

```powershell
uv sync --no-install-project
```

### 02 · Configure

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Optional model overrides are listed in [Configuration](#-configuration).

### 03 · Prepare OCR

```powershell
.venv\Scripts\python.exe setup_ocr.py
```

This downloads English Tesseract language data. PyMuPDF supplies the OCR engine, so no separate Tesseract executable is required.

### 04 · Launch

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

> [!TIP]
> The first embedding-model load may download model files. Subsequent loads can reuse the local model cache.

<details>
<summary><strong>Prefer pip?</strong></summary>

Create and activate a Python environment, then install the application dependencies:

```powershell
python -m pip install -r requirements_app.txt
python setup_ocr.py
python -m streamlit run app.py
```

</details>

## 💬 From upload to answer

| Step | What to do |
| :--- | :--- |
| **1 · Choose** | Select **RAG**, **Summarization**, or **Both**. |
| **2 · Upload** | Add PDF, DOCX, CSV, or TXT files. |
| **3 · Process** | Set extraction options and click **Process documents**. |
| **4 · Inspect** | Enable **Show extraction preview** to review text and warnings. |
| **5 · Explore** | Ask a question or click **Summarize documents**. |
| **6 · Verify** | Expand **Retrieved sources** and compare important details with the original. |

The **Read Images and Diagrams (OCR + Groq vision)** checkbox controls both local OCR and hosted visual analysis. Reprocess files after changing extraction settings, or after switching from Summarization to a mode that requires indexing.

## 🧠 Under the hood

```mermaid
flowchart TD
    A["PDF · DOCX · CSV · TXT"] --> B["Extract document content"]
    B --> C["Native text + local OCR"]
    B -. "Image-bearing PDF pages / Word images" .-> D["Groq visual interpretation"]
    C --> E["Extracted documents + source locations"]
    D --> E
    E --> F["Extraction preview"]
    E --> G["Split into chunks"]
    G --> H["MiniLM embeddings"]
    H --> I[("Local ChromaDB")]
    Q["Your question"] --> R["Embed + retrieve"]
    I --> R
    R --> S["Groq answer + source references"]
    E --> T["Map/reduce document summary"]

    classDef input fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef local fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef hosted fill:#ffedd5,stroke:#ea580c,color:#431407
    classDef output fill:#dcfce7,stroke:#16a34a,color:#14532d
    class A,Q input
    class B,C,E,G,H,I,R local
    class D hosted
    class F,S,T output
```

**Local processing:** extraction, OCR, embeddings, and vector storage.

**Hosted generation:** Groq answers, summaries, and visual interpretation.

## 📂 Four formats, meaningful source locations

| Format | What gets extracted | How sources are identified |
| :--- | :--- | :--- |
| **PDF** | Selectable text, scanned text, and optional visual descriptions | Page number |
| **Word `.docx`** | Body paragraphs, tables, and embedded raster images | Body block |
| **CSV** | String values, including quoted multiline fields | Logical record |
| **TXT** | Plain text, preserving paragraphs and line breaks | Text document |

<details>
<summary><strong>Format details and boundaries</strong></summary>

- TXT supports UTF-8, BOM-marked UTF-16/UTF-32, and inferred Windows-1252 with a warning. Text files use no OCR or vision calls and work with previews, Q&A, and summaries.
- Convert legacy `.doc` files to `.docx` before uploading.
- Word headers, footers, comments, and automatic list numbering are not extracted.
- For Word diagrams with separate shapes or overlaid arrows, export to PDF to analyze the composed page.
- CSV values remain strings, preserving identifiers and leading zeros.
- CSV retrieval works with selected records; it is not a full-dataset calculation engine.
- Blurry screenshots and small labels may be misread. Check extraction warnings and the original document.

</details>

## ⚙️ Configuration

API credentials and model choices live in your environment or `.env` file, keeping the sidebar focused on document processing.

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | Authenticate hosted generation and vision | Required for Groq features |
| `GROQ_MODEL` | Answer and summary model | `openai/gpt-oss-20b` |
| `GROQ_VISION_MODEL` | Image-capable model for visual interpretation | `qwen/qwen3.8-27b` |
| `TESSDATA_PREFIX` | Custom OCR language-data directory | `app_data/tessdata` |

These are application defaults; model availability depends on your Groq account. Set an accessible image-capable model for vision. Restart the app after editing `.env`.

<details>
<summary><strong>Example configuration</strong></summary>

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
GROQ_VISION_MODEL=qwen/qwen3.8-27b
```

</details>

<details>
<summary><strong>Additional OCR languages</strong></summary>

Place the matching `.traineddata` files in `app_data/tessdata`, or point `TESSDATA_PREFIX` to your language-data folder. Enter the desired codes in the sidebar, for example `eng+hin`.

English data is installed by `setup_ocr.py` from the official Tesseract `tessdata_fast` repository.

</details>

## 🛠️ The stack

| Layer | Tools |
| :--- | :--- |
| **Interface** | Streamlit |
| **Extraction** | PyMuPDF · Python XML/ZIP · Python CSV |
| **OCR** | PyMuPDF OCR · Tesseract language data |
| **Embeddings** | Sentence Transformers · `all-MiniLM-L6-v2` |
| **Retrieval** | ChromaDB · cosine similarity |
| **Chunking** | LangChain text splitters |
| **Generation** | Groq · LangChain Groq integration |

<details>
<summary><strong>Explore the project structure</strong></summary>

```text
doclens-rag/
├── app.py                    # Streamlit interface
├── rag_backend.py            # Indexing, retrieval, answers, summaries
├── document_extraction.py    # Format routing, DOCX, CSV and TXT extraction
├── pdf_extraction.py         # PDF text extraction and OCR
├── vision_extraction.py      # Groq vision and per-run image caching
├── setup_ocr.py              # English OCR data setup
├── tests/                    # Parser, OCR, indexing, and vision tests
├── requirements_app.txt      # Alternative pip dependencies
├── pyproject.toml            # Project dependencies
└── uv.lock                   # Locked dependency resolution
```

</details>

## 🧪 Verification

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite exercises document parsing, real local OCR, indexing metadata and replacement, and mocked Groq vision requests. Install English OCR data before running the full suite. Tests use generated documents and do not require live LLM calls.

## 🔐 Data flow & current boundaries

> [!IMPORTANT]
> OCR and embeddings run locally. Retrieved text and summary excerpts are sent to Groq. When vision is enabled, rendered PDF pages or embedded Word images are sent to Groq as well.

This project is a **local prototype**. Keep these constraints in mind:

- **Shared document corpus:** uploads and vectors persist on disk. Retrieval searches the shared index, including documents from earlier sessions, without user isolation.
- **Index lifecycle:** uploading an edited file can leave the previous version searchable. Replacement is not transactional.
- **Answer context:** generation uses at most five retrieved chunks and the first 1,100 characters of each, even when more sources are displayed.
- **Visual uncertainty:** OCR and visual descriptions can be wrong. Vision failures retain extracted text and produce warnings.
- **API usage:** reprocessing may make additional paid calls. Image results are cached only within a processing run.
- **Deployment scope:** authentication and multi-user document-management controls are not included.

<details>
<summary><strong>Publishing this repository safely</strong></summary>

Keep `.env`, uploaded files, local databases, encryption keys, and private documents out of Git. Ignore rules do not remove files that are already staged or tracked; inspect the Git index before pushing.

</details>

## 🖥️ App preview

![Document RAG Assistant — document upload, extraction preview, and Q&A](./docs/images/document-rag-assistant.png)

*Upload your documents, choose a workflow, and start asking questions.*

---

<div align="center">

**Upload. Inspect. Ask. Verify.**

<sub>DocLens RAG · Document questions with inspectable evidence.</sub>

</div>
