"""
Streamlit PDF Tools: Flatten and Merge

Features:
1. Single PDF Flatten
   Rasterizes each page into a full-page image and emits a new PDF. This removes
   selectable/extractable text, editable vector objects, links, and form fields by
   baking the rendered page appearance into pixels.

2. Merge PDFs Only
   Combines multiple PDFs by copying pages directly into one PDF. This does not
   rasterize pages, so original page quality, page size, and orientation are
   preserved as much as PyMuPDF's PDF copy operation allows.

Run:
    streamlit run app.py

Dependencies:
    pip install streamlit pymupdf
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

try:
    import pymupdf
except ImportError:  # PyMuPDF used to commonly be imported as fitz
    try:
        import fitz as pymupdf  # type: ignore[no-redef]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Missing dependency: install with 'pip install pymupdf'") from exc


ProgressCallback = Callable[[int, int, int, int], None]
MergeProgressCallback = Callable[[str, int, int, int], None]


@dataclass(frozen=True)
class FlattenResult:
    pdf_bytes: bytes
    page_count: int
    output_size_bytes: int
    extracted_text_chars: int | None = None


@dataclass(frozen=True)
class PdfInfo:
    filename: str
    size_bytes: int
    page_count: int
    page_size_summary: str
    orientation_summary: str


@dataclass(frozen=True)
class MergeEntry:
    sequence: int
    filename: str
    original_pages: int
    final_start_page: int
    final_end_page: int
    size_bytes: int
    page_size_summary: str
    orientation_summary: str


@dataclass(frozen=True)
class MergeResult:
    pdf_bytes: bytes
    total_pages: int
    output_size_bytes: int
    entries: list[MergeEntry]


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


def _page_size_label(width_pt: float, height_pt: float) -> str:
    """Return a compact page-size label in PDF points."""
    return f"{width_pt:.0f} x {height_pt:.0f} pt"


def _orientation_label(width_pt: float, height_pt: float) -> str:
    if abs(width_pt - height_pt) < 1:
        return "Square"
    return "Landscape" if width_pt > height_pt else "Portrait"


def inspect_pdf_bytes(
    pdf_bytes: bytes,
    *,
    filename: str = "uploaded.pdf",
    password: str | None = None,
) -> PdfInfo:
    """Read basic page information without changing the PDF."""
    doc = _open_pdf_from_bytes(pdf_bytes, password=password)
    try:
        if doc.page_count == 0:
            raise ValueError(f"{filename} has no pages.")

        sizes: list[str] = []
        orientations: list[str] = []
        for page in doc:
            sizes.append(_page_size_label(page.rect.width, page.rect.height))
            orientations.append(_orientation_label(page.rect.width, page.rect.height))

        unique_sizes = list(dict.fromkeys(sizes))
        unique_orientations = list(dict.fromkeys(orientations))

        if len(unique_sizes) == 1:
            page_size_summary = unique_sizes[0]
        else:
            page_size_summary = f"Mixed ({len(unique_sizes)} sizes)"

        if len(unique_orientations) == 1:
            orientation_summary = unique_orientations[0]
        else:
            orientation_summary = "Mixed"

        return PdfInfo(
            filename=filename,
            size_bytes=len(pdf_bytes),
            page_count=doc.page_count,
            page_size_summary=page_size_summary,
            orientation_summary=orientation_summary,
        )
    finally:
        doc.close()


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
    """Flatten an uploaded PDF into an image-only PDF and return bytes."""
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


def merge_pdf_bytes(
    pdf_files: Iterable[tuple[str, bytes]],
    *,
    password: str | None = None,
    progress_callback: MergeProgressCallback | None = None,
) -> MergeResult:
    """Merge multiple PDFs by copying pages directly, without rasterizing.

    This preserves the original visual quality, page dimensions, and orientation of
    each source page. It is not a security flattening operation: selectable text,
    annotations, links, and other PDF features may remain.
    """
    files = list(pdf_files)
    if not files:
        raise ValueError("Upload at least one PDF to merge.")

    dst = pymupdf.open()
    entries: list[MergeEntry] = []
    running_page = 0

    try:
        for sequence, (filename, pdf_bytes) in enumerate(files, start=1):
            src = _open_pdf_from_bytes(pdf_bytes, password=password)
            try:
                if src.page_count == 0:
                    raise ValueError(f"{filename} has no pages.")

                info = inspect_pdf_bytes(pdf_bytes, filename=filename, password=password)
                start_page = running_page + 1
                end_page = running_page + src.page_count

                # Direct page copy: no rasterization, no DPI, no image recompression.
                dst.insert_pdf(src)

                running_page = end_page
                entries.append(
                    MergeEntry(
                        sequence=sequence,
                        filename=filename,
                        original_pages=src.page_count,
                        final_start_page=start_page,
                        final_end_page=end_page,
                        size_bytes=len(pdf_bytes),
                        page_size_summary=info.page_size_summary,
                        orientation_summary=info.orientation_summary,
                    )
                )

                if progress_callback is not None:
                    progress_callback(filename, sequence, len(files), running_page)
            finally:
                src.close()

        if running_page == 0:
            raise ValueError("The uploaded PDFs have no pages.")

        output_bytes = dst.tobytes(deflate=True, garbage=4)
    finally:
        dst.close()

    return MergeResult(
        pdf_bytes=output_bytes,
        total_pages=running_page,
        output_size_bytes=len(output_bytes),
        entries=entries,
    )


def make_flatten_output_name(original_name: str) -> str:
    """Return <stem>_FLATTENED.pdf for Streamlit downloads."""
    path = Path(original_name)
    stem = path.stem or "flattened"
    return f"{stem}_FLATTENED.pdf"


def make_merge_output_name(uploaded_names: list[str]) -> str:
    """Return a useful merged output filename."""
    if len(uploaded_names) == 1:
        stem = Path(uploaded_names[0]).stem or "merged"
        return f"{stem}_MERGED.pdf"
    first_stem = Path(uploaded_names[0]).stem or "merged"
    return f"{first_stem}_plus_{len(uploaded_names) - 1}_files_MERGED.pdf"


def format_size(num_bytes: int) -> str:
    """Human-readable file size."""
    mb = num_bytes / (1024 * 1024)
    if mb >= 1:
        return f"{mb:.2f} MB"
    return f"{num_bytes / 1024:.1f} KB"


def render_single_flatten_tab() -> None:
    import streamlit as st

    st.subheader("Single PDF Flatten")
    st.caption(
        "Rasterize one PDF into an image-only PDF. Use this when you want to remove selectable text."
    )

    uploaded_file = st.file_uploader("Choose one PDF", type=["pdf"], key="single_flatten_uploader")

    with st.expander("Flattening options", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            dpi = st.slider(
                "DPI",
                min_value=72,
                max_value=400,
                value=200,
                step=10,
                help="150 is compact, 200 is balanced, 300 is print quality.",
                key="single_dpi",
            )
            verify_text_removed = st.checkbox(
                "Verify output text extraction", value=True, key="single_verify"
            )
        with col2:
            image_format_label = st.radio(
                "Page image format",
                options=["PNG - lossless, best for reports", "JPEG - lossy, best for photos"],
                index=0,
                key="single_format",
            )
            image_format = "jpeg" if image_format_label.startswith("JPEG") else "png"
            jpeg_quality = 85
            if image_format == "jpeg":
                jpeg_quality = st.slider("JPEG quality", 1, 100, 85, 1, key="single_jpeg")

        password = st.text_input(
            "PDF password, if needed",
            type="password",
            help="Leave blank for normal PDFs.",
            key="single_password",
        )

    if uploaded_file is None:
        st.info("Upload a PDF to begin.")
        return

    original_bytes = uploaded_file.getvalue()
    output_name = make_flatten_output_name(uploaded_file.name)

    st.markdown("#### Input")
    col1, col2 = st.columns(2)
    col1.metric("Filename", uploaded_file.name)
    col2.metric("Size", format_size(len(original_bytes)))

    try:
        info = inspect_pdf_bytes(original_bytes, filename=uploaded_file.name, password=password or None)
        info_col1, info_col2, info_col3 = st.columns(3)
        info_col1.metric("Pages", info.page_count)
        info_col2.metric("Page size", info.page_size_summary)
        info_col3.metric("Orientation", info.orientation_summary)
    except Exception as exc:
        st.warning(f"Could not inspect PDF: {exc}")

    if st.button("Flatten PDF", type="primary", key="single_flatten_button"):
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
                st.warning("The output still has extractable text. Review the file before sharing.")

            st.download_button(
                label="Download flattened PDF",
                data=result.pdf_bytes,
                file_name=output_name,
                mime="application/pdf",
                type="primary",
                key="single_download",
            )

        except Exception as exc:
            progress_bar.empty()
            status_box.error(str(exc))


def render_merge_only_tab() -> None:
    import streamlit as st

    st.subheader("Merge PDFs Only")
    st.caption(
        "Combine multiple PDFs into one PDF without flattening. This preserves original page quality, size, and orientation."
    )

    with st.expander("What this mode does and does not do", expanded=False):
        st.markdown(
            """
            - Copies pages directly into one output PDF.
            - Does **not** rasterize pages.
            - Does **not** apply DPI or JPEG/PNG compression.
            - Keeps mixed page sizes and orientations, such as A4 portrait plus landscape slides.
            - Does **not** remove selectable text. Use the flatten tab when text removal is required.
            - Some advanced PDF features such as bookmarks, forms, attachments, or document-level metadata may not be preserved perfectly after merging.
            """
        )

    uploaded_files = st.file_uploader(
        "Choose PDFs to merge",
        type=["pdf"],
        accept_multiple_files=True,
        key="merge_uploader",
    )

    password = st.text_input(
        "PDF password, if needed",
        type="password",
        help="Optional. This single password will be tried for encrypted PDFs.",
        key="merge_password",
    )

    if not uploaded_files:
        st.info("Upload two or more PDFs to merge. One PDF also works, but merging is most useful with multiple files.")
        return

    st.markdown("#### Sequence and page count")
    st.caption(
        "Set the sequence number if you need to reorder files. Duplicate sequence numbers are allowed; original upload order breaks ties."
    )

    inspected_items: list[dict[str, object]] = []
    errors: list[str] = []

    for original_index, uploaded_file in enumerate(uploaded_files, start=1):
        file_bytes = uploaded_file.getvalue()
        default_seq = original_index
        seq = st.number_input(
            f"Sequence for {uploaded_file.name}",
            min_value=1,
            max_value=max(len(uploaded_files), 1),
            value=default_seq,
            step=1,
            key=f"merge_seq_{original_index}_{uploaded_file.name}",
        )

        try:
            info = inspect_pdf_bytes(
                file_bytes,
                filename=uploaded_file.name,
                password=password or None,
            )
            inspected_items.append(
                {
                    "sequence": int(seq),
                    "original_index": original_index,
                    "filename": uploaded_file.name,
                    "bytes": file_bytes,
                    "info": info,
                }
            )
        except Exception as exc:
            errors.append(f"{uploaded_file.name}: {exc}")

    if errors:
        st.error("Some PDFs could not be read:\n\n" + "\n".join(f"- {error}" for error in errors))
        return

    ordered_items = sorted(
        inspected_items,
        key=lambda item: (int(item["sequence"]), int(item["original_index"])),
    )

    preview_rows: list[dict[str, object]] = []
    running_page = 0
    for new_sequence, item in enumerate(ordered_items, start=1):
        info = item["info"]
        assert isinstance(info, PdfInfo)
        start_page = running_page + 1
        end_page = running_page + info.page_count
        running_page = end_page
        preview_rows.append(
            {
                "Seq": new_sequence,
                "File": info.filename,
                "Pages in file": info.page_count,
                "Final page range": f"{start_page}-{end_page}",
                "Page size": info.page_size_summary,
                "Orientation": info.orientation_summary,
                "Input size": format_size(info.size_bytes),
            }
        )

    st.dataframe(preview_rows, use_container_width=True, hide_index=True)

    total_input_size = sum(len(item["bytes"]) for item in ordered_items)  # type: ignore[arg-type]
    col1, col2, col3 = st.columns(3)
    col1.metric("Files", len(ordered_items))
    col2.metric("Total pages", running_page)
    col3.metric("Total input size", format_size(total_input_size))

    if st.button("Merge PDFs only", type="primary", key="merge_only_button"):
        progress_bar = st.progress(0, text="Starting merge...")
        status_box = st.empty()

        def update_merge_progress(filename: str, sequence: int, total_files: int, pages_so_far: int) -> None:
            progress = sequence / total_files
            progress_bar.progress(
                progress,
                text=f"Merged {sequence}/{total_files}: {filename} ({pages_so_far} pages so far)",
            )

        try:
            ordered_file_tuples = [
                (str(item["filename"]), item["bytes"]) for item in ordered_items
            ]
            with st.spinner("Merging PDFs..."):
                result = merge_pdf_bytes(
                    ordered_file_tuples,
                    password=password or None,
                    progress_callback=update_merge_progress,
                )

            progress_bar.progress(1.0, text="Done")
            status_box.success("PDFs merged successfully without flattening.")

            out_col1, out_col2 = st.columns(2)
            out_col1.metric("Output pages", result.total_pages)
            out_col2.metric("Output size", format_size(result.output_size_bytes))

            st.warning(
                "Merge-only output may still contain selectable text, links, annotations, or form data from the original PDFs."
            )

            output_name = make_merge_output_name([str(item["filename"]) for item in ordered_items])
            st.download_button(
                label="Download merged PDF",
                data=result.pdf_bytes,
                file_name=output_name,
                mime="application/pdf",
                type="primary",
                key="merge_only_download",
            )

        except Exception as exc:
            progress_bar.empty()
            status_box.error(str(exc))


def render_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="PDF Tools", page_icon="📄", layout="wide")

    st.title("PDF Tools")
    st.caption("Flatten PDFs for secure visual sharing, or merge PDFs without changing page quality.")

    with st.expander("Security and privacy note", expanded=False):
        st.markdown(
            """
            - If you deploy this on Streamlit Community Cloud, uploaded PDFs are processed on the server running the app.
            - For confidential CSOC or customer reports, consider local Streamlit or private/internal hosting.
            - Flattening removes extractable text by rasterizing pages.
            - Merge-only does not remove text or hidden PDF objects; it is for combining files while preserving quality.
            """
        )

    tab1, tab2 = st.tabs(["Single PDF Flatten", "Merge PDFs Only"])
    with tab1:
        render_single_flatten_tab()
    with tab2:
        render_merge_only_tab()


if __name__ == "__main__":
    render_app()
