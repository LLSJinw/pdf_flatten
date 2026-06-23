"""
Streamlit PDF Tools: Flatten, Merge, and Extract

Features:
1. Single PDF Flatten
   Rasterizes each page into a full-page image and emits a new PDF. This removes
   selectable/extractable text, editable vector objects, links, and form fields by
   baking the rendered page appearance into pixels.

2. Merge PDFs Only
   Combines multiple PDFs by copying pages directly into one PDF. This does not
   rasterize pages, so original page quality, page size, and orientation are
   preserved as much as PyMuPDF's PDF copy operation allows.

3. Extract Pages Only
   Copies selected pages from one PDF into a new PDF without rasterization. This
   is useful for extracting a single page or a page range from a large PDF while
   preserving original quality, size, orientation, and selectable text.

Run:
    streamlit run app.py

Dependencies:
    pip install streamlit pymupdf
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
import re

try:
    import pymupdf
except ImportError:  # PyMuPDF used to commonly be imported as fitz
    try:
        import fitz as pymupdf  # type: ignore[no-redef]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Missing dependency: install with 'pip install pymupdf'") from exc


ProgressCallback = Callable[[int, int, int, int], None]
MergeProgressCallback = Callable[[str, int, int, int], None]
ExtractProgressCallback = Callable[[int, int, int], None]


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


@dataclass(frozen=True)
class ExtractResult:
    pdf_bytes: bytes
    source_pages: int
    extracted_pages: int
    selected_pages: list[int]
    output_size_bytes: int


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


def parse_page_ranges(range_text: str, page_count: int) -> list[int]:
    """Parse human-friendly 1-based page ranges into a page-number list.

    Supported examples:
    - "11"
    - "11-15"
    - "P11-P15"
    - "1-3, 8, 10-12"

    The output list preserves the user's order. Duplicate pages are allowed, so
    a range like "2,2,3" will intentionally create a 3-page output.
    """
    cleaned = range_text.strip()
    if not cleaned:
        raise ValueError("Enter at least one page number or page range.")

    selected_pages: list[int] = []
    parts = [part.strip() for part in cleaned.split(",") if part.strip()]

    for part in parts:
        normalized = re.sub(r"(?i)\bpages?\b", "", part)
        normalized = re.sub(r"(?i)\bp\s*", "", normalized)
        normalized = normalized.replace("–", "-").replace("—", "-").strip()
        normalized = re.sub(r"\s+", "", normalized)

        match = re.fullmatch(r"(\d+)(?:-(\d+))?", normalized)
        if not match:
            raise ValueError(
                f"Invalid page range: {part!r}. Use formats like 11, 11-15, or 1-3, 8, 10-12."
            )

        start = int(match.group(1))
        end = int(match.group(2) or start)

        if start < 1 or end < 1:
            raise ValueError("Page numbers start at 1.")
        if start > end:
            raise ValueError(f"Invalid range {part!r}: start page is greater than end page.")
        if end > page_count:
            raise ValueError(
                f"Range {part!r} exceeds the PDF page count ({page_count} pages)."
            )

        selected_pages.extend(range(start, end + 1))

    if not selected_pages:
        raise ValueError("No valid pages were selected.")

    return selected_pages


def compact_page_selection_label(selected_pages: list[int], max_items: int = 20) -> str:
    """Return a compact display label for selected pages."""
    if not selected_pages:
        return "None"
    if len(selected_pages) <= max_items:
        return ", ".join(str(page) for page in selected_pages)
    shown = ", ".join(str(page) for page in selected_pages[:max_items])
    return f"{shown}, ... (+{len(selected_pages) - max_items} more)"


def extract_pdf_pages_bytes(
    pdf_bytes: bytes,
    *,
    selected_pages: list[int],
    password: str | None = None,
    progress_callback: ExtractProgressCallback | None = None,
) -> ExtractResult:
    """Extract selected pages by copying pages directly, without rasterizing.

    This preserves original page quality, page dimensions, orientation, and
    selectable text. It is not a security flattening operation.
    """
    if not selected_pages:
        raise ValueError("Select at least one page to extract.")

    src = _open_pdf_from_bytes(pdf_bytes, password=password)
    dst = pymupdf.open()

    try:
        source_pages = src.page_count
        if source_pages == 0:
            raise ValueError("The uploaded PDF has no pages.")

        for output_index, source_page_number in enumerate(selected_pages, start=1):
            if source_page_number < 1 or source_page_number > source_pages:
                raise ValueError(
                    f"Selected page {source_page_number} is outside the valid range 1-{source_pages}."
                )

            # Direct page copy: no rasterization, no DPI, no image recompression.
            dst.insert_pdf(src, from_page=source_page_number - 1, to_page=source_page_number - 1)

            if progress_callback is not None:
                progress_callback(output_index, len(selected_pages), source_page_number)

        output_bytes = dst.tobytes(deflate=True, garbage=4)
    finally:
        dst.close()
        src.close()

    return ExtractResult(
        pdf_bytes=output_bytes,
        source_pages=source_pages,
        extracted_pages=len(selected_pages),
        selected_pages=selected_pages,
        output_size_bytes=len(output_bytes),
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


def make_extract_output_name(original_name: str, range_text: str) -> str:
    """Return <stem>_P<range>_EXTRACTED.pdf for Streamlit downloads."""
    stem = Path(original_name).stem or "extracted"
    cleaned = range_text.strip() or "pages"
    cleaned = re.sub(r"[^0-9A-Za-z,-]+", "_", cleaned)
    cleaned = cleaned.strip("_")[:60] or "pages"
    if not cleaned.upper().startswith("P"):
        cleaned = "P" + cleaned
    return f"{stem}_{cleaned}_EXTRACTED.pdf"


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


def render_extract_pages_tab() -> None:
    import streamlit as st

    st.subheader("Extract Pages Only")
    st.caption(
        "Extract selected pages from one PDF into a new PDF without flattening. This preserves quality, size, orientation, and selectable text."
    )

    with st.expander("What this mode does and does not do", expanded=False):
        st.markdown(
            """
            - Copies selected pages directly into a new PDF.
            - Does **not** rasterize pages.
            - Does **not** apply DPI or JPEG/PNG compression.
            - Keeps the original page size and orientation of extracted pages.
            - Does **not** remove selectable text. Use the flatten tab after extraction if text removal is required.
            - Useful for large reports where only a single page or a small range is needed.
            """
        )

    uploaded_file = st.file_uploader("Choose one PDF", type=["pdf"], key="extract_uploader")

    password = st.text_input(
        "PDF password, if needed",
        type="password",
        help="Leave blank for normal PDFs.",
        key="extract_password",
    )

    if uploaded_file is None:
        st.info("Upload a PDF to begin.")
        return

    pdf_bytes = uploaded_file.getvalue()

    try:
        info = inspect_pdf_bytes(pdf_bytes, filename=uploaded_file.name, password=password or None)
    except Exception as exc:
        st.error(f"Could not read PDF: {exc}")
        return

    st.markdown("#### Input")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Filename", uploaded_file.name)
    col2.metric("Pages", info.page_count)
    col3.metric("Page size", info.page_size_summary)
    col4.metric("Orientation", info.orientation_summary)
    st.caption(f"Input size: {format_size(len(pdf_bytes))}")

    range_text = st.text_input(
        "Page range to extract",
        placeholder="Example: 11-15 or 11 or 1-3, 8, 10-12",
        help="Use 1-based page numbers. You may write P11-15, 11, or comma-separated ranges.",
        key="extract_range",
    )

    selected_pages: list[int] | None = None
    if range_text.strip():
        try:
            selected_pages = parse_page_ranges(range_text, info.page_count)
            preview = compact_page_selection_label(selected_pages)
            st.success(f"Selected {len(selected_pages)} output page(s): {preview}")

            if len(selected_pages) <= 100:
                preview_rows = [
                    {"Output page": output_page, "Source page": source_page}
                    for output_page, source_page in enumerate(selected_pages, start=1)
                ]
                st.dataframe(preview_rows, use_container_width=True, hide_index=True)
            else:
                st.info("Preview table hidden because more than 100 pages were selected.")
        except Exception as exc:
            st.error(str(exc))
            selected_pages = None
    else:
        st.info("Enter a page or range. Example: 11-15 creates a new 5-page PDF.")

    if st.button(
        "Extract selected pages",
        type="primary",
        key="extract_button",
        disabled=selected_pages is None,
    ):
        if selected_pages is None:
            st.error("Enter a valid page range first.")
            return

        progress_bar = st.progress(0, text="Starting extraction...")
        status_box = st.empty()

        def update_extract_progress(output_page: int, total_pages: int, source_page: int) -> None:
            progress = output_page / total_pages
            progress_bar.progress(
                progress,
                text=f"Copied source page {source_page} as output page {output_page}/{total_pages}",
            )

        try:
            with st.spinner("Extracting pages..."):
                result = extract_pdf_pages_bytes(
                    pdf_bytes,
                    selected_pages=selected_pages,
                    password=password or None,
                    progress_callback=update_extract_progress,
                )

            progress_bar.progress(1.0, text="Done")
            status_box.success("Pages extracted successfully without flattening.")

            out_col1, out_col2, out_col3 = st.columns(3)
            out_col1.metric("Source pages", result.source_pages)
            out_col2.metric("Extracted pages", result.extracted_pages)
            out_col3.metric("Output size", format_size(result.output_size_bytes))

            st.warning(
                "Extract-only output may still contain selectable text, links, annotations, or form data from the original PDF pages."
            )

            output_name = make_extract_output_name(uploaded_file.name, range_text)
            st.download_button(
                label="Download extracted PDF",
                data=result.pdf_bytes,
                file_name=output_name,
                mime="application/pdf",
                type="primary",
                key="extract_download",
            )

        except Exception as exc:
            progress_bar.empty()
            status_box.error(str(exc))


def render_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="PDF Tools", page_icon="📄", layout="wide")

    st.title("PDF Tools")
    st.caption("Flatten PDFs for secure visual sharing, merge PDFs, or extract selected pages without changing page quality.")

    with st.expander("Security and privacy note", expanded=False):
        st.markdown(
            """
            - If you deploy this on Streamlit Community Cloud, uploaded PDFs are processed on the server running the app.
            - For confidential CSOC or customer reports, consider local Streamlit or private/internal hosting.
            - Flattening removes extractable text by rasterizing pages.
            - Merge-only and extract-only do not remove text or hidden PDF objects; they preserve quality while copying pages.
            """
        )

    tab1, tab2, tab3 = st.tabs(["Single PDF Flatten", "Merge PDFs Only", "Extract Pages Only"])
    with tab1:
        render_single_flatten_tab()
    with tab2:
        render_merge_only_tab()
    with tab3:
        render_extract_pages_tab()


if __name__ == "__main__":
    render_app()
