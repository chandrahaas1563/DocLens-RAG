import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pymupdf
from pdf_extraction import load_pdf_documents


def screenshot():
    with pymupdf.open() as source:
        page = source.new_page(width=500, height=180)
        page.insert_text((20, 45), '1. Open Settings', fontsize=22)
        page.insert_text((20, 90), '2. Select Add User', fontsize=22)
        page.insert_text((20, 135), '3. Click Save', fontsize=22)
        return page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes('png')


class OCRTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'sample.pdf'
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((30, 40), 'Account administration guide')
            page.insert_image(pymupdf.Rect(30, 80, 530, 260), stream=screenshot())
            page = pdf.new_page()
            page.insert_image(pymupdf.Rect(30, 80, 530, 260), stream=screenshot())
            pdf.new_page()
            pdf.save(self.path)

    def test_real_ocr_mixed_scanned_and_blank(self):
        docs = load_pdf_documents(self.path)
        self.assertEqual(len(docs), 3)
        self.assertIn('Account administration guide', docs[0].page_content)
        for i in (0, 1):
            for phrase in ('Open Settings', 'Select Add User', 'Click Save'):
                self.assertIn(phrase, docs[i].page_content)
            self.assertEqual(docs[i].metadata['page'], i)
            self.assertTrue(docs[i].metadata['ocr_used'])
        self.assertFalse(docs[2].page_content.strip())
        self.assertFalse(docs[2].metadata['ocr_used'])

    def test_disabled_ocr_excludes_screenshot_text(self):
        docs = load_pdf_documents(self.path, enable_ocr=False)
        self.assertIn('Account administration guide', docs[0].page_content)
        self.assertNotIn('Add User', docs[0].page_content)
        self.assertFalse(docs[1].page_content.strip())

    def test_missing_language_data_is_explicit(self):
        with patch.dict(os.environ, {'TESSDATA_PREFIX': self.temp.name}):
            with self.assertRaisesRegex(ValueError, 'OCR language data missing'):
                load_pdf_documents(self.path)

    def test_native_text_needs_no_ocr_data(self):
        native_path = Path(self.temp.name) / 'native.pdf'
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((30, 40), 'Selectable text only')
            pdf.save(native_path)
        with patch.dict(os.environ, {'TESSDATA_PREFIX': self.temp.name}):
            docs = load_pdf_documents(native_path)
        self.assertIn('Selectable text only', docs[0].page_content)
        self.assertFalse(docs[0].metadata['ocr_used'])

    def test_summary_includes_screenshot_instructions(self):
        import sys
        from types import SimpleNamespace
        from rag_backend import summarize_pdf
        prompts = []

        class LLM:
            def __init__(self, **kwargs):
                pass
            def invoke(self, prompt):
                prompts.append(prompt)
                return SimpleNamespace(content='summary')

        with patch.dict(sys.modules, {'langchain_groq': SimpleNamespace(ChatGroq=LLM)}):
            self.assertEqual(summarize_pdf(self.path, 'test-key'), 'summary')
        self.assertIn('Select Add User', prompts[0])

    def test_indexing_replaces_old_chunks_and_keeps_ocr_citations(self):
        import numpy as np
        from rag_backend import ingest_pdf, retrieve

        class Model:
            def encode(self, texts, **kwargs):
                return np.ones((len(texts), 3))

        class Collection:
            def __init__(self):
                self.rows = {'legacy': ('old text', {'pdf_hash': 'old'})}
            def get(self, **kwargs):
                return {'ids': list(self.rows)}
            def delete(self, ids):
                for key in ids:
                    del self.rows[key]
            def upsert(self, ids, documents, metadatas, **kwargs):
                self.rows.update(zip(ids, zip(documents, metadatas)))
            def count(self):
                return len(self.rows)
            def query(self, **kwargs):
                rows = list(self.rows.values())[:kwargs['n_results']]
                return {'documents': [[r[0] for r in rows]],
                        'metadatas': [[r[1] for r in rows]], 'distances': [[0.1] * len(rows)]}

        collection = Collection()
        result = ingest_pdf(self.path, 'guide.pdf', Model(), collection)
        self.assertEqual(result['ocr_pages'], 2)
        self.assertNotIn('legacy', collection.rows)
        first_ids = set(collection.rows)
        ingest_pdf(self.path, 'guide.pdf', Model(), collection)
        self.assertEqual(first_ids, set(collection.rows))
        matches = retrieve('How do I add a user?', Model(), collection)
        self.assertTrue(any('Select Add User' in m['content'] for m in matches))
        self.assertTrue(all(m['metadata']['source_file'] == 'guide.pdf' for m in matches))
        self.assertTrue(all(m['metadata']['ocr_used'] for m in matches))


if __name__ == '__main__':
    unittest.main()
