# Khmer OCR

A small local web app for recognizing Khmer text from an image of a single line. It uses the included CRNN model and keeps uploaded images in memory rather than saving them.

## Run locally

Open a terminal in this folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000>. The first startup loads `model.pt` into memory. For best results, upload a clear, straight crop containing one line of text.
