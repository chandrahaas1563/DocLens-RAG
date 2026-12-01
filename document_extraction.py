"""Shared extraction for PDF, DOCX, CSV and TXT, with honest source locations."""
import csv
import io
import posixpath
import tempfile
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import pymupdf
from langchain_core.documents import Document
from pdf_extraction import load_pdf_documents
from vision_extraction import add_visual_description

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'


def source_location(metadata):
    return metadata.get('location') or f'Page {int(metadata.get("page", 0)) + 1}'


def load_documents(path, *, enable_ocr=True, ocr_language='eng', csv_header=True,
                   csv_encoding='auto', csv_delimiter='auto', vision_reader=None):
    path = Path(path)
    kind = path.suffix.lower().lstrip('.')
    if kind == 'pdf':
        docs = load_pdf_documents(path, enable_ocr=enable_ocr, ocr_language=ocr_language, vision_reader=vision_reader)
        for doc in docs:
            doc.metadata['location'] = source_location(doc.metadata)
    elif kind == 'docx':
        docs = load_docx(path, enable_ocr, ocr_language, vision_reader)
    elif kind == 'csv':
        docs = load_csv(path, csv_header, csv_encoding, csv_delimiter)
    elif kind == 'txt':
        docs = load_txt(path)
    else:
        raise ValueError('Supported formats: PDF, DOCX, CSV and TXT. Save legacy .doc files as .docx first.')
    for doc in docs:
        doc.metadata['file_type'] = kind
        if not doc.page_content.strip():
            doc.metadata['warning'] = 'No readable text found in this unit.'
    return docs


def detect_csv_encoding(data):
    # Check UTF-32 before UTF-16 because their little-endian BOMs overlap.
    for marker, name in ((b'\xff\xfe\x00\x00', 'utf-32'), (b'\x00\x00\xfe\xff', 'utf-32'),
                         (b'\xff\xfe', 'utf-16'), (b'\xfe\xff', 'utf-16'),
                         (b'\xef\xbb\xbf', 'utf-8-sig')):
        if data.startswith(marker):
            return name
    sample = data[:4096]
    if len(sample) >= 4:
        if sample[1::2].count(0) > len(sample[1::2]) * .3:
            return 'utf-16-le'
        if sample[::2].count(0) > len(sample[::2]) * .3:
            return 'utf-16-be'
    try:
        data.decode('utf-8')
        return 'utf-8'
    except UnicodeDecodeError:
        # Common legacy Excel CSV encoding. Its identity cannot be proven from bytes.
        return 'cp1252'


def load_txt(path):
    data = path.read_bytes()
    encoding = detect_csv_encoding(data)
    try:
        text = data.decode(encoding)
    except UnicodeError as exc:
        raise ValueError('TXT encoding could not be read. Save the file as UTF-8 and retry.') from exc
    if not text.strip():
        return []
    metadata = {'location': 'Text document', 'ocr_used': False,
                'vision_used': False, 'text_encoding': encoding}
    if encoding == 'cp1252':
        metadata['warning'] = ('Text encoding inferred as Windows-1252. '
                               'If characters look wrong, save as UTF-8 and upload again.')
    return [Document(page_content=text, metadata=metadata)]


def load_csv(path, has_header=True, encoding='auto', delimiter='auto'):
    data = path.read_bytes()
    automatic = encoding == 'auto'
    if automatic:
        encoding = detect_csv_encoding(data)
    try:
        text = data.decode(encoding)
    except UnicodeError as exc:
        raise ValueError('CSV encoding could not be read reliably. Save the file as UTF-8 CSV and retry.') from exc
    if not text.strip():
        return []
    if delimiter == 'auto':
        try:
            delimiter = csv.Sniffer().sniff(text[:65536], delimiters=',;\t|').delimiter
        except csv.Error:
            try:
                # Ragged data can defeat whole-sample sniffing; inspect the header.
                delimiter = csv.Sniffer().sniff(text.splitlines()[0], delimiters=',;\t|').delimiter
            except csv.Error:
                delimiter = ','  # Also permits a single-column CSV.
    reader = csv.reader(io.StringIO(text, newline=''), delimiter=delimiter, strict=True)
    docs, headers = [], None
    try:
        for record, values in enumerate(reader, 1):
            if not values or not any(v.strip() for v in values):
                continue
            if headers is None:
                headers = values if has_header else [f'Column {i + 1}' for i in range(len(values))]
                if has_header:
                    continue
            lines = []
            for i, value in enumerate(values):
                label = headers[i] if i < len(headers) and headers[i] else f'Column {i + 1}'
                lines.append(f'{label} [column {i + 1}]: {value}')
            meta = {'location': f'Record {record}', 'record': record, 'ocr_used': False,
                    'csv_encoding': encoding, 'csv_delimiter': delimiter}
            if len(values) != len(headers):
                meta['warning'] = f'Expected {len(headers)} columns; found {len(values)}. Values preserved.'
            docs.append(Document(page_content='\n'.join(lines), metadata=meta))
    except csv.Error as exc:
        raise ValueError(f'Malformed CSV near physical line {reader.line_num}: {exc}') from exc
    if not docs and headers:
        docs.append(Document(page_content='Columns: ' + ', '.join(headers),
                             metadata={'location': 'Header', 'ocr_used': False, 'warning': 'CSV contains headers but no data records.'}))
    if docs and automatic and encoding == 'cp1252':
        docs[0].metadata['warning'] = (docs[0].metadata.get('warning', '') +
            ' Legacy CSV encoding inferred as Windows-1252. If characters look wrong, save as UTF-8 CSV and upload again.').strip()
    return docs


def load_docx(path, enable_ocr=True, language='eng', vision_reader=None):
    docs = []
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read('word/document.xml'))
        relationships = ET.fromstring(archive.read('word/_rels/document.xml.rels')) if 'word/_rels/document.xml.rels' in archive.namelist() else []
        rels = {r.attrib['Id']: posixpath.normpath(posixpath.join('word', r.attrib['Target']))
                for r in relationships if r.attrib.get('TargetMode') != 'External'}
        body = root.find(W + 'body')
        if body is None:
            raise ValueError('Word document has no document body.')
        for index, block in enumerate(body, 1):
            if block.tag == W + 'sectPr':
                continue
            paragraphs = [''.join(n.text or '' for n in p.iter(W + 't')) for p in block.iter(W + 'p')]
            if block.tag == W + 'tbl':
                paragraphs = [' | '.join(' '.join(n.text or '' for n in cell.iter(W + 't'))
                                         for cell in row.findall(W + 'tc')) for row in block.findall(W + 'tr')]
            text = '\n'.join(paragraphs)
            meta = {'location': f'{"Table" if block.tag == W + "tbl" else "Paragraph"} (body block {index})', 'ocr_used': False}
            images = list(block.iter(A + 'blip'))
            if images and not enable_ocr:
                meta['warning'] = 'Embedded images were not read because OCR is disabled.'
            for image in images if enable_ocr else []:
                target = rels.get(image.get(R + 'embed'))
                if not target:
                    meta['warning'] = 'A linked or unsupported image could not be read.'
                    continue
                try:
                    with pymupdf.open(stream=archive.read(target)) as source:
                        image_pdf = source.convert_to_pdf()
                    with tempfile.TemporaryDirectory() as temp:
                        image_path = Path(temp) / 'image.pdf'
                        image_path.write_bytes(image_pdf)
                        recognized = load_pdf_documents(image_path, ocr_language=language)
                    text += '\n[Embedded image text]\n' + '\n'.join(d.page_content for d in recognized)
                    meta['ocr_used'] = True
                    if vision_reader is not None:
                        with pymupdf.open(stream=image_pdf, filetype='pdf') as rendered:
                            text = add_visual_description(text, meta, rendered[0], vision_reader)
                except Exception as exc:
                    raise ValueError(f'Cannot read image at {meta["location"]}: {exc}') from exc
            if text.strip() or images:
                docs.append(Document(page_content=text, metadata=meta))
    if docs:
        docs[0].metadata['warning'] = (docs[0].metadata.get('warning', '') +
            ' Word extraction covers body paragraphs, tables and embedded raster images. Headers, footers, comments and automatic list numbering are not extracted.').strip()
    return docs
