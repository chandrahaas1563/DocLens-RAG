"""Download English Tesseract data for PyMuPDF's built-in OCR engine."""
from pathlib import Path
from urllib.request import urlopen


def main():
    target = Path(__file__).parent / 'app_data' / 'tessdata' / 'eng.traineddata'
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        print(f'OCR data already available: {target}')
        return
    url = 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata'
    with urlopen(url, timeout=120) as response:
        data = response.read()
    if len(data) < 1_000_000:
        raise RuntimeError('OCR language download was unexpectedly small; no file was installed.')
    temporary = target.with_suffix('.tmp')
    temporary.write_bytes(data)
    temporary.replace(target)
    print(f'Installed English OCR language data: {target}')


if __name__ == '__main__':
    main()
