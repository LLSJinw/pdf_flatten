"""
Streamlit PDF Flattener

Rasterizes each page of an uploaded PDF into a full-page image and emits a new
PDF. This removes selectable/extractable text, editable vector objects, links,
forms, and visible overlay objects by baking the rendered page appearance into
pixels.

Run:
    streamlit run streamlit_pdf_flattener.py

Dependencies:
    pip install streamlit pymupdf
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

try:
    import pymupdf
except ImportError:  # PyMuPDF used to commonly be imported as fitz
    try:
        import fitz as pymupdf  # type: ignore[no-redef]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Missing dependency: install with 'pip install pymupdf'") from exc


ProgressCallback = Callable[[int, int, int, int], None]


@dataclass(frozen=True)
class FlattenResult:
    pdf_bytes: bytes
    page_count: int
    output_size_bytes: int
    extracted_text_chars: int | None = None


def _open_pdf_from_bytes(pdf_bytes: bytes, password: str | None = None) -> pymupdf.Document:
    """Open a PDF from uploaded bytes and authenticate when required."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")

    if doc.needs_pass:
        if not password:
            doc.close()
            raise ValueError("This PDF is password-protected. Enter the password in the sidebar.")
        if not doc.authenticate(password):
            doc.close()
            raise ValueError("The PDF password is incorrect.")

    return doc


def count_extractable_text_chars(pdf_bytes: bytes, password: str | None = None) -> int:
    """Return the number of extractable text characters in a PDF."""
    doc = _open_pdf_from_bytes(pdf_bytes, password=password)
    try:
        return sum(len(page.get_text() or "") for page in doc)
    finally:
        doc.close()


def flatten_pdf_bytes(
    pdf_bytes: bytes,
    *,
    dpi: int = 200,
    image_format: str = "png",
    jpeg_quality: int = 85,
    password: str | None = None,
    verify_text_removed: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> FlattenResult:
    """Flatten an uploaded PDF into an image-only PDF and return bytes.

    Args:
        pdf_bytes: Original PDF file bytes.
        dpi: Rasterization resolution. 150 is compact; 200 is balanced;
            300 is print quality.
        image_format: "png" for lossless or "jpeg" for lossy compression.
        jpeg_quality: JPEG quality from 1 to 100, used only for image_format="jpeg".
        password: Optional password for encrypted PDFs.
        verify_text_removed: If True, re-open the output and count extractable text.
        progress_callback: Optional callback with page progress and raster size:
            callback(current_page, total_pages, raster_width_px, raster_height_px).
    """
    if dpi < 72 or dpi > 600:
        raise ValueError("DPI must be between 72 and 600.")
    if image_format not in {"png", "jpeg"}:
        raise ValueError("image_format must be either 'png' or 'jpeg'.")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("JPEG quality must be between 1 and 100.")

    src = _open_pdf_from_bytes(pdf_bytes, password=password)
    dst = pymupdf.open()

    try:
        total_pages = src.page_count
        if total_pages == 0:
            raise ValueError("The uploaded PDF has no pages.")

        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)

        for page_number, page in enumerate(src, start=1):
            pix = page.get_pixmap(matrix=matrix, alpha=False)

            if image_format == "jpeg":
                image_bytes = pix.tobytes("jpeg", jpg_quality=jpeg_quality)
            else:
                image_bytes = pix.tobytes("png")

            new_page = dst.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(new_page.rect, stream=image_bytes)

            if progress_callback is not None:
                progress_callback(page_number, total_pages, pix.width, pix.height)

        output_bytes = dst.tobytes(deflate=True, garbage=4)
    finally:
        dst.close()
        src.close()

    extracted_text_chars = None
    if verify_text_removed:
        extracted_text_chars = count_extractable_text_chars(output_bytes)

    return FlattenResult(
        pdf_bytes=output_bytes,
        page_count=total_pages,
        output_size_bytes=len(output_bytes),
        extracted_text_chars=extracted_text_chars,
    )


def make_output_name(original_name: str) -> str:
    """Return <stem>_FLATTENED.pdf for Streamlit downloads."""
    path = Path(original_name)
    stem = path.stem or "flattened"
    return f"{stem}_FLATTENED.pdf"


def format_size(num_bytes: int) -> str:
    """Human-readable file size."""
    mb = num_bytes / (1024 * 1024)
    if mb >= 1:
        return f"{mb:.2f} MB"
    return f"{num_bytes / 1024:.1f} KB"


def render_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="PDF Flattener", page_icon="📄", layout="centered")

    st.title("PDF Flattener")
    st.caption(
        "Upload a PDF, rasterize every page into pixels, and download an "
        "image-only PDF with no selectable text layer."
    )

    with st.expander("Important notes", expanded=False):
        st.markdown(
            """
            - This is useful for making visible black-box redactions permanent.
            - The output removes text selection, vector shapes, links, and form fields.
            - File size usually increases because every page becomes an image.
            - If you deploy this app, uploaded files are processed on the server running Streamlit.
            """
        )

    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    with st.sidebar:
        st.header("Flattening options")
        dpi = st.slider(
            "DPI",
            min_value=72,
            max_value=400,
            value=200,
            step=10,
            help="150 is compact, 200 is balanced, 300 is print quality.",
        )
        image_format_label = st.radio(
            "Page image format",
            options=["PNG - lossless, best for reports", "JPEG - lossy, best for photos"],
            index=0,
        )
        image_format = "jpeg" if image_format_label.startswith("JPEG") else "png"
        jpeg_quality = 85
        if image_format == "jpeg":
            jpeg_quality = st.slider("JPEG quality", 1, 100, 85, 1)

        verify_text_removed = st.checkbox("Verify output text extraction", value=True)
        password = st.text_input(
            "PDF password, if needed",
            type="password",
            help="Leave blank for normal PDFs.",
        )

    if uploaded_file is None:
        st.info("Upload a PDF to begin.")
        return

    original_bytes = uploaded_file.getvalue()
    output_name = make_output_name(uploaded_file.name)

    st.subheader("Input")
    col1, col2 = st.columns(2)
    col1.metric("Filename", uploaded_file.name)
    col2.metric("Size", format_size(len(original_bytes)))

    if st.button("Flatten PDF", type="primary"):
        progress_bar = st.progress(0, text="Starting...")
        status_box = st.empty()

        def update_progress(page_number: int, total_pages: int, width: int, height: int) -> None:
            progress = page_number / total_pages
            progress_bar.progress(
                progress,
                text=f"Rasterized page {page_number}/{total_pages} at {width}x{height}px",
            )

        try:
            with st.spinner("Flattening PDF..."):
                result = flatten_pdf_bytes(
                    original_bytes,
                    dpi=dpi,
                    image_format=image_format,
                    jpeg_quality=jpeg_quality,
                    password=password or None,
                    verify_text_removed=verify_text_removed,
                    progress_callback=update_progress,
                )

            progress_bar.progress(1.0, text="Done")
            status_box.success("PDF flattened successfully.")

            out_col1, out_col2, out_col3 = st.columns(3)
            out_col1.metric("Pages", result.page_count)
            out_col2.metric("Output size", format_size(result.output_size_bytes))
            if result.extracted_text_chars is None:
                out_col3.metric("Text check", "Skipped")
            else:
                out_col3.metric("Extractable text", f"{result.extracted_text_chars:,} chars")

            if result.extracted_text_chars == 0:
                st.success("Verification passed: no extractable text was found in the output.")
            elif result.extracted_text_chars is not None:
                st.warning(
                    "The output still has extractable text. Review the file before sharing."
                )

            st.download_button(
                label="Download flattened PDF",
                data=result.pdf_bytes,
                file_name=output_name,
                mime="application/pdf",
                type="primary",
            )

        except Exception as exc:  # Streamlit should show a friendly error instead of a stack trace.
            progress_bar.empty()
            status_box.error(str(exc))


if __name__ == "__main__":
    render_app()
