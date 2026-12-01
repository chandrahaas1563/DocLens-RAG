"""Streamlit UI for PDF RAG, summarization, or both."""
import hashlib
import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from rag_backend import (
    generate_answer, get_collection, ingest_pdf, load_embedding_model,
    retrieve, summarize_pdf,
)

from document_extraction import load_documents, source_location
from vision_extraction import create_vision_reader

load_dotenv()
api_key = os.getenv('GROQ_API_KEY', '')
groq_model = os.getenv('GROQ_MODEL', 'openai/gpt-oss-20b')
BASE = Path(__file__).resolve().parent
UPLOAD_DIR = BASE / 'uploads'
DB_DIR = BASE / 'chroma_db'
UPLOAD_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title='Document RAG Assistant', page_icon='📚', layout='wide')
st.title('📚 Document RAG Assistant')
st.caption('Read PDF, Word (.docx), CSV, and TXT files, preview extracted text, and ask questions.')

@st.cache_resource(show_spinner='Loading embedding model...')
def cached_model():
    return load_embedding_model()

@st.cache_resource
def cached_collection():
    return get_collection(str(DB_DIR))

if 'extractions' not in st.session_state:
    st.session_state.extractions = {}
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'indexing_done' not in st.session_state:
    st.session_state.indexing_done = False
if 'saved_pdfs' not in st.session_state:
    st.session_state.saved_pdfs = {}
if 'pdf_summaries' not in st.session_state:
    st.session_state.pdf_summaries = {}

with st.sidebar:
    st.header('⚙️ Settings')
    enable_ocr = st.checkbox('Read Images and Diagrams (OCR + Groq vision)', value=True,
                             help='Runs OCR locally and sends rendered pages or embedded Word images to Groq to interpret arrows, diagrams and controls.')
    ocr_language = st.text_input('OCR language', value='eng', disabled=not enable_ocr,
                                 help='Tesseract language codes, for example eng or eng+hin. Matching language data must be installed.')
    st.caption('After changing OCR settings, click Process documents again to update searchable text.')
    chunk_size = st.slider('Chunk size (characters)', 300, 2000, 1000, step=100)
    chunk_overlap = st.slider('Chunk overlap (characters)', 0, min(500, chunk_size - 1), min(200, chunk_size - 1), step=50)
    csv_header = st.checkbox('CSV first record contains column names', value=True)
    top_k = st.slider('Number of retrieved chunks', 1, 10, 3)
    min_score = st.slider('Minimum cosine similarity', -1.0, 1.0, 0.2, step=0.05)
    if st.button('Clear chat history', width='stretch'):
        st.session_state.messages = []
        st.session_state.pdf_summaries = {}
        st.rerun()

mode = st.radio('Select application', ['RAG', 'Summarization', 'Both'], horizontal=True)
uses_rag = mode in ('RAG', 'Both')
uses_summary = mode in ('Summarization', 'Both')

collection = None
if uses_rag:
    try:
        collection = cached_collection()
    except Exception as exc:
        st.error(f'Cannot initialize ChromaDB: {exc}')
        st.stop()

st.header('📄 Upload & Add your documents')
# st.subheader('Add your documents')
uploaded_files = st.file_uploader('Choose PDF, Word (.docx), CSV, or TXT files', type=['pdf', 'docx', 'csv', 'txt'], accept_multiple_files=True)

if st.button('Process documents', type='primary', disabled=not uploaded_files):
    successful = 0
    errors = []
    st.session_state.saved_pdfs = {}
    st.session_state.extractions = {}
    st.session_state.pdf_summaries = {}
    vision_reader = create_vision_reader(api_key) if enable_ocr else None
    with st.spinner('Processing documents...'):
        for uploaded in uploaded_files:
            try:
                data = uploaded.getvalue()
                if Path(uploaded.name).suffix.lower() == '.pdf' and not data.startswith(b'%PDF-'):
                    raise ValueError('Not a valid PDF header')
                digest = hashlib.sha256(data).hexdigest()[:16]
                safe_name = Path(uploaded.name).name
                stored_path = UPLOAD_DIR / f'{digest}_{safe_name}'
                stored_path.write_bytes(data)
                docs = load_documents(stored_path, enable_ocr=enable_ocr, ocr_language=ocr_language,
                                      csv_header=csv_header, vision_reader=vision_reader)
                st.session_state.extractions[str(stored_path)] = {'name': safe_name, 'docs': docs}
                for doc in docs:
                    if doc.metadata.get('warning'):
                        st.warning(f'{safe_name} — {source_location(doc.metadata)}: {doc.metadata["warning"]}')
                if not any(d.page_content.strip() for d in docs):
                    raise ValueError('No readable text found; inspect the extraction preview.')
                if uses_rag:
                    result = ingest_pdf(stored_path, safe_name, cached_model(), collection, chunk_size, chunk_overlap,
                                        enable_ocr=enable_ocr, ocr_language=ocr_language, documents=docs)
                    if result['chunks'] == 0:
                        raise ValueError('No extractable text found')
                    st.write(f'{safe_name}: {result["pages"]} extraction units, {result["chunks"]} chunks, '
                             f'OCR processed {result["ocr_pages"]} units.')
                st.session_state.saved_pdfs[str(stored_path)] = safe_name
                successful += 1
            except Exception as exc:
                errors.append(f'{uploaded.name}: {exc}')
    for error in errors:
        st.error(error)
    st.session_state.indexing_done = successful > 0

if st.session_state.indexing_done:
    st.success('Documents processed! You can now ask your query.')

show_extraction_preview = st.checkbox(
    'Show extraction preview', value=False, key='show_extraction_preview',
    help='Show or hide extracted text. Document processing and answers work either way.',
)

if show_extraction_preview and st.session_state.extractions:
    st.header('Extraction preview')
    st.caption('Exact extracted text used for indexing and summaries. OCR and vision status indicate processing, not accuracy. Visual interpretations are model-generated.')
    selected = st.selectbox('Preview file', list(st.session_state.extractions),
                            format_func=lambda key: st.session_state.extractions[key]['name'])
    entry = st.session_state.extractions[selected]
    docs = entry['docs']
    if docs:
        unit = st.selectbox('Page / paragraph / record', range(len(docs)),
                            format_func=lambda i: source_location(docs[i].metadata))
        doc = docs[unit]
        st.caption(f"{source_location(doc.metadata)} · OCR: {'Used' if doc.metadata.get('ocr_used') else 'Not used'} · Vision: {'Used' if doc.metadata.get('vision_used') else 'Not used'} · {len(doc.page_content)} characters")
        if doc.metadata.get('warning'):
            st.warning(doc.metadata['warning'])
        if not doc.page_content.strip():
            st.warning('No readable text found in this unit.')
        st.text_area('Extracted text', value=doc.page_content, height=300, disabled=True,
                     key=f'preview_text_{selected}_{unit}_{hashlib.sha256(doc.page_content.encode()).hexdigest()[:12]}')
        st.download_button('Download extracted text',
                           '\n\n'.join(f"[{source_location(d.metadata)}]\n{d.page_content}" for d in docs),
                           file_name=entry['name'] + '.txt', mime='text/plain')
    else:
        st.warning('The file contains no extractable units.')

if uses_summary:
    st.divider()
    st.header('📝 Document summaries')
    st.caption('Summarize the full text of each processed document, including its key ideas, important details, and conclusions.')
    if not st.session_state.saved_pdfs:
        st.info('Upload your documents and click Process documents first.')
    rendered_summaries = set()
    if st.button('Summarize documents', type='primary', disabled=not st.session_state.saved_pdfs):
        if not api_key.strip():
            st.error('Set GROQ_API_KEY in your .env file to generate summaries.')
        else:
            st.session_state.pdf_summaries = {}
            for pdf_path, filename in st.session_state.saved_pdfs.items():
                try:
                    with st.spinner(f'Summarizing {filename}...'):
                        summary = summarize_pdf(Path(pdf_path), api_key, groq_model,
                                                enable_ocr=enable_ocr, ocr_language=ocr_language,
                                                documents=st.session_state.extractions[pdf_path]['docs'])
                        if not summary.strip():
                            raise ValueError('The model returned an empty summary. Please try again.')
                        st.session_state.pdf_summaries[pdf_path] = summary
                    st.subheader(filename)
                    st.markdown(summary)
                    rendered_summaries.add(pdf_path)
                except Exception as exc:
                    st.error(f'Unable to summarize {filename}: {exc}')
    for pdf_path, summary in st.session_state.pdf_summaries.items():
        if pdf_path in rendered_summaries:
            continue
        st.subheader(st.session_state.saved_pdfs.get(pdf_path, Path(pdf_path).name))
        st.markdown(summary)

if not uses_rag:
    st.stop()

st.divider()
st.header('💬 Ask your documents')
st.caption('If you switch from Summarization to RAG or Both, click Process documents to index your uploads for questions.')

for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])
        if message.get('sources') and message['role'] == 'assistant':
            with st.expander('Retrieved sources'):
                for i, src in enumerate(message['sources'], 1):
                    meta = src['metadata']
                    st.markdown(f'**Source {i}: {meta.get("source_file", "Unknown")} — {source_location(meta)}** · similarity {src["similarity_score"]:.3f}')
                    st.write(src['content'])

question = st.chat_input('Ask a question about your uploaded documents...')
if question:
    st.session_state.messages.append({'role': 'user', 'content': question})
    with st.chat_message('user'):
        st.markdown(question)
    with st.chat_message('assistant'):
        try:
            with st.spinner('Preparing your answer...'):
                t0 = time.perf_counter()
                sources = retrieve(question, cached_model(), collection, top_k=top_k, min_score=min_score)
                retrieval_seconds = time.perf_counter() - t0
                t1 = time.perf_counter()
                answer = generate_answer(question, sources, api_key, groq_model, mode='RAG')
                generation_seconds = time.perf_counter() - t1
            st.markdown(answer)
            st.caption(f'Retrieval: {retrieval_seconds:.1f}s · Groq: {generation_seconds:.1f}s')
            if sources:
                with st.expander('Retrieved sources'):
                    for i, src in enumerate(sources, 1):
                        meta = src['metadata']
                        st.markdown(f'**Source {i}: {meta.get("source_file", "Unknown")} — {source_location(meta)}** · similarity {src["similarity_score"]:.3f}')
                        st.write(src['content'])
            st.session_state.messages.append({'role': 'assistant', 'content': answer, 'sources': sources})
        except Exception as exc:
            st.error(f'Unable to answer: {exc}')

