
import re

from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Extracting text from each PDF page
def extract_pdf_pages(pdf_path: str) -> list[Document]:
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The supplied file is not a PDF.")

    print(f"\nProcessing PDF: {pdf_path.name}")

    reader = PdfReader(str(pdf_path))
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        print(f"Extracting page: {page_number}")

        text = page.extract_text(
            extraction_mode="layout"
        ) or ""

        if not text.strip():
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": pdf_path.name,
                    "file_path": str(pdf_path),
                    "page": page_number,
                    "category": pdf_path.parent.name,
                },
            )
        )

    return documents


# Normalizing extracted page text
def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    lines = [
        " ".join(line.split())
        for line in text.splitlines()
        if line.strip()
    ]

    return "\n".join(lines)


# Identifying title and contents pages
def is_title_page(text: str) -> bool:
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    normalized_text = text.lower()
    words = re.findall(r"\b[a-z]+\b", normalized_text)

    if len(words) < 20:
        return True

    title_indicators = [
        "joint statement by",
        "national diabetes education program",
        "world health organization",
        "food and agriculture organization",
    ]

    indicator_count = sum(
        1
        for indicator in title_indicators
        if indicator in normalized_text
    )

    if indicator_count >= 2 and len(words) < 100:
        return True

    metadata_terms = [
        "isbn",
        "copyright",
        "published by",
        "all rights reserved",
    ]

    metadata_count = sum(
        normalized_text.count(term)
        for term in metadata_terms
    )

    if metadata_count >= 3 and len(words) < 100:
        return True

    has_contents_heading = any(
        re.search(
            r"\b(contents|table of contents)\b",
            line,
            re.I,
        )
        for line in lines
    )

    if has_contents_heading and len(words) < 60:
        return True

    return False


# Removing common page headers, footers, and page numbers
def clean_page_headers_footers(text: str) -> str:
    cleaned_lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        if re.fullmatch(r"\d{1,3}", line):
            continue

        if re.search(
            r"all rights reserved|©\s*\d{4}",
            line,
            re.I,
        ):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# Cleaning pages and splitting them into overlapping chunks
def split_documents(
    documents: list[Document],
) -> list[Document]:

    cleaned_documents = []

    skipped_pages = 0
    title_pages_skipped = 0

    for document in documents:
        cleaned_text = clean_text(document.page_content)

        if len(cleaned_text) < 100:
            skipped_pages += 1
            continue

        if is_title_page(cleaned_text):
            skipped_pages += 1
            title_pages_skipped += 1
            continue

        cleaned_text = clean_page_headers_footers(
            cleaned_text
        )

        if len(cleaned_text) < 100:
            skipped_pages += 1
            continue

        cleaned_documents.append(
            Document(
                page_content=cleaned_text,
                metadata=document.metadata.copy(),
            )
        )

    print(f"\nPages skipped: {skipped_pages}")
    print(f"Title / contents pages skipped: {title_pages_skipped}")
    print(f"Pages retained: {len(cleaned_documents)}")

    # Preserving context between consecutive chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
        keep_separator=True,
    )

    chunks = text_splitter.split_documents(
        cleaned_documents
    )

    chunks = [
        chunk
        for chunk in chunks
        if chunk.page_content.strip()
    ]

    print(f"Total chunks created: {len(chunks)}")

    return chunks