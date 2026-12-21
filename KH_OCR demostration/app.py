from pathlib import Path

from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError

from khmer_crnn_infer import Recognizer


MODEL_DIR = Path(__file__).resolve().parent
MAX_IMAGE_PIXELS = 25_000_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

recognizer = Recognizer(MODEL_DIR)


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None

    if request.method == "POST":
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            error = "Choose an image to recognize."
        else:
            try:
                with Image.open(upload.stream) as image:
                    if image.width * image.height > MAX_IMAGE_PIXELS:
                        error = "This image is too large. Choose an image under 25 megapixels."
                    else:
                        image.load()
                        result = recognizer.read(image)
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                error = "That file could not be read as an image. Try a PNG or JPEG."

    return render_template("index.html", result=result, error=error)


@app.errorhandler(413)
def request_too_large(_error):
    return render_template(
        "index.html",
        result=None,
        error="That upload is too large. Choose an image smaller than 10 MB.",
    ), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
