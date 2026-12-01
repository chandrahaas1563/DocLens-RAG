from pathlib import Path
import os

import pymupdf
from langchain_core.documents import Document
from vision_extraction import add_visual_description


def load_pdf_documents(pdf_path: Path, *, enable_ocr: bool = True,
                       ocr_language: str = 'eng', vision_reader=None) -> list[Document]:

    if enable_ocr and (not ocr_language or any(not part.isalpha() for part in ocr_language.split('+'))):
        raise ValueError('OCR language must be a Tesseract code such as eng or eng+hin.')
    tessdata = os.getenv('TESSDATA_PREFIX') or str(Path(__file__).parent / 'app_data' / 'tessdata')
    documents = []
    with pymupdf.open(pdf_path) as pdf:
        for page in pdf:
            text = page.get_text('text', sort=True)
            needs_ocr = enable_ocr and (bool(page.get_image_info()) or not text.strip())
            ocr_used = False
            if needs_ocr:
                # A genuinely empty page needs no language data or OCR work.
                if not text.strip() and not page.get_image_info() and not page.get_drawings():
                    documents.append(Document(page_content='', metadata={'page': page.number, 'ocr_used': False}))
                    continue
                for language in ocr_language.split('+'):
                    if not (Path(tessdata) / f'{language}.traineddata').is_file():
                        raise ValueError(
                            f'OCR language data missing: {language}.traineddata. '
                            'Run .venv\\Scripts\\python.exe setup_ocr.py, or set '
                            'TESSDATA_PREFIX to your tessdata folder.'
                        )
                try:
                    textpage = page.get_textpage_ocr(
                        language=ocr_language, dpi=300, full=not text.strip(), tessdata=tessdata,
                    )
                    text = page.get_text('text', textpage=textpage, sort=True)
                    ocr_used = True
                except Exception as exc:
                    raise RuntimeError(f'OCR failed on page {page.number + 1}: {exc}') from exc
            metadata = {'page': page.number, 'ocr_used': ocr_used, 'vision_used': False}
            if enable_ocr and (page.get_image_info() or page.get_drawings()):
                text = add_visual_description(text, metadata, page, vision_reader)
            documents.append(Document(page_content=text, metadata=metadata))
    return documents
