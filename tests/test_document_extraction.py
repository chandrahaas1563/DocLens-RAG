import tempfile, unittest
from pathlib import Path
from zipfile import ZipFile
from document_extraction import load_documents, source_location

class ParserTests(unittest.TestCase):
    def test_csv(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'data.csv'; p.write_text('Name,Code,Note\nAlice,001,"line one\nline two"\nBob,002,ok,extra\n',encoding='utf-8-sig')
            docs=load_documents(p)
            self.assertEqual(len(docs),2)
            self.assertIn('001',docs[0].page_content)
            self.assertIn('line one\nline two',docs[0].page_content.replace('\r\n','\n'))
            self.assertEqual(source_location(docs[0].metadata),'Record 2')
            self.assertIn('warning',docs[1].metadata)
            self.assertIn('extra',docs[1].page_content)
    def test_headerless_and_encoding(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'data.csv'; p.write_bytes('café;001\nBob;002'.encode('cp1252'))
            docs=load_documents(p,csv_header=False,csv_encoding='cp1252',csv_delimiter=';')
            self.assertEqual(len(docs),2)
            self.assertIn('café',docs[0].page_content)
    def test_docx(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'guide.docx'
            with ZipFile(p,'w') as z:
                z.writestr('word/document.xml','<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Open Settings</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>Name</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Alice</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>')
            docs=load_documents(p)
            self.assertEqual(len(docs),2)
            self.assertIn('Open Settings',docs[0].page_content)
            self.assertIn('Name | Alice',docs[1].page_content)
            self.assertTrue(source_location(docs[1].metadata).startswith('Table'))

if __name__=='__main__': unittest.main()
