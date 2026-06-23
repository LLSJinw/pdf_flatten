# PDF Flattener Streamlit App

A Streamlit web app that rasterizes each page of an uploaded PDF into a full-page image and outputs an image-only PDF. This removes selectable/extractable text, editable vector objects, links, and form fields by baking the visible page appearance into pixels.

## GitHub / Streamlit Community Cloud structure

Upload these files to the root of your GitHub repository:

```text
app.py
requirements.txt
README.md
```

Use `app.py` as the Streamlit entrypoint file.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. Go to Streamlit Community Cloud and choose **Create app**.
4. Select your repository, branch, and `app.py` as the main file path.
5. In Advanced settings, choose a supported Python version such as Python 3.12.
6. Deploy.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dependencies

- `streamlit`
- `pymupdf`

No `packages.txt` is required for this app because it does not depend on Poppler, ImageMagick, LibreOffice, or other OS-level tools.

## Security note

If deployed on Streamlit Community Cloud, uploaded PDFs are processed on the server running the app. For highly confidential or regulated reports, prefer running locally or deploying inside a controlled/private environment.
