from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSpliter
def extract_pdf_pages(pdf_path:str)-> list[Document]:
    """
    Extracts text from a PDF, page by page.
    preserves source filename, page number and topic.
    """
    pdf_path = Path(pdf_path)
    reader = PdfReader(pdf_path)
    documents = []

    for page_number, page in enumerate(reader.pages, start = 1):
        text = page.extract_text() or ""

        if not text.strip():
            continue

        document = Document(
            page_content = text,
            metadata={
                "source" : pdf_path.name,
                "file_path": str(pdf_path),
                "page": page_number,
                "category": pdf_path.parent.name
            }
        )
        documents.append(document)
    return documents