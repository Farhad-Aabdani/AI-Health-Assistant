from pathlib import Path
from src.document_processor import extract_pdf_pages

pdf_files = list(Path("data/built_in").rglob("*.pdf"))

if not pdf_files:
    print("No PDF file exists farhad")
else:
    pdf_path = pdf_files[0]

    documents = extract_pdf_pages(str(pdf_path))
    print("PDF: ",pdf_path.name)
    print("Pages extracted: ",len(documents))

    if documents:
        print("\nMetadata:")
        print(documents[0].metadata)

        print("\nFirst page text:")
        print(documents[0].page_content[:5000])