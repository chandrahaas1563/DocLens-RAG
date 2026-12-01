import os, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
import pymupdf
from document_extraction import load_documents
from vision_extraction import create_vision_reader

class VisionTests(unittest.TestCase):
    def test_model_configuration_resolved_when_reader_created(self):
        with patch('vision_extraction.Groq') as cls:
            create = cls.return_value.chat.completions.create
            create.return_value = SimpleNamespace(choices=[SimpleNamespace(
                finish_reason='stop', message=SimpleNamespace(content='Description'))])
            # Module is already imported, as it is before app.py loads .env.
            for configured, explicit, expected in [
                ('configured-vision', None, 'configured-vision'),
                ('configured-vision', 'explicit-vision', 'explicit-vision'),
                ('  ', None, 'qwen/qwen3.8-27b'),
            ]:
                with self.subTest(configured=configured, explicit=explicit):
                    with patch.dict(os.environ, {'GROQ_VISION_MODEL': configured}):
                        create_vision_reader('test-key', model=explicit)(b'image')
                        self.assertEqual(create.call_args.kwargs['model'], expected)
    def make_pdf(self,path):
        with pymupdf.open() as pdf:
            p=pdf.new_page();p.insert_text((30,30),'Click Save');p.draw_line((30,60),(150,60));pdf.save(path)
    def test_pdf_vision_and_disabled(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'visual.pdf';self.make_pdf(p)
            reader=MagicMock(return_value='An arrow points toward Save.')
            docs=load_documents(p,vision_reader=reader)
            self.assertTrue(docs[0].metadata['vision_used'])
            self.assertIn('arrow points',docs[0].page_content)
            self.assertIn('Click Save',docs[0].page_content)
            reader.assert_called_once()
            reader.reset_mock();load_documents(p,enable_ocr=False,vision_reader=reader);reader.assert_not_called()
    def test_failure_retains_text(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'visual.pdf';self.make_pdf(p)
            docs=load_documents(p,vision_reader=MagicMock(side_effect=RuntimeError('secret must not appear')))
            self.assertIn('Click Save',docs[0].page_content)
            self.assertIn('Visual analysis unavailable',docs[0].metadata['warning'])
            self.assertNotIn('secret',docs[0].metadata['warning'])
    def test_client_payload_and_cache(self):
        with patch('vision_extraction.Groq') as cls:
            create=cls.return_value.chat.completions.create
            create.return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',message=SimpleNamespace(content='Arrow to Save'))])
            read=create_vision_reader('test-key')
            self.assertEqual(read(b'image'),'Arrow to Save');read(b'image')
            create.assert_called_once()
            self.assertTrue(create.call_args.kwargs['messages'][0]['content'][1]['image_url']['url'].startswith('data:image/jpeg;base64,'))
    def test_csv_never_calls_vision(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'table.csv';p.write_text('Name\nAlice\n')
            reader=MagicMock();load_documents(p,vision_reader=reader);reader.assert_not_called()

if __name__=='__main__': unittest.main()
