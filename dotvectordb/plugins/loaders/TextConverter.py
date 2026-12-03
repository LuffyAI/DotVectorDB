from pathlib import Path
from typing import Dict, List
import pdfplumber
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation
import json


class DocumentTextExtractor:
    """
    Extracts raw text from TXT, PDF, DOCX, Excel, and PowerPoint files.
    """

    SUPPORTED_EXTENSIONS = {
        ".txt",
        ".pdf",
        ".docx",
        ".xlsx",
        ".xlsm",
        ".pptx",
        ".json",  
    }

    def __init__(self, directories: List[str]):
        self.directories = [Path(directory) for directory in directories]

    ############################################################
    #   Extract TXT Text and Boundaries                         #
    ############################################################
    def extract_txt(self, file_path: Path) -> tuple[str, dict[int, tuple[int, int]]]:
        """Return text as one logical section; TXT has no rendered pages."""
        text = file_path.read_text(encoding="utf-8")
        return text, {1: (0, len(text))}

    ############################################################
    #   Extract PDF Text and Page Boundaries                    #
    ############################################################
    def extract_pdf(self, file_path: Path) -> tuple[str, dict[int, tuple[int, int]]]:
        """Return combined text and each page's character range."""
        text = []
        page_boundaries = {}
        position = 0

        with pdfplumber.open(file_path) as pdf:
            # Keep original PDF page numbers, including gaps for blank pages.
            for page_number, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text()
                if not page_text:
                    continue

                # Include the page separator in the combined character count.
                if text:
                    text.append("\n")
                    position += 1

                start = position
                text.append(page_text)
                position += len(page_text)

                # End is exclusive: combined_text[start:position].
                page_boundaries[page_number] = (start, position)

        return "".join(text), page_boundaries

    ############################################################
    #   Extract DOCX Text and Boundaries                        #
    ############################################################
    def extract_docx(self, file_path: Path) -> tuple[str, dict[int, tuple[int, int]]]:
        """Return one logical section; python-docx does not render page layout."""
        document = Document(file_path)
        text = []

        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                text.append(paragraph.text)

        for table in document.tables:
            for row in table.rows:
                row_text = [
                    cell.text.strip()
                    for cell in row.cells
                    if cell.text.strip()
                ]
                if row_text:
                    text.append(" | ".join(row_text))

        combined_text = "\n".join(text)
        return combined_text, {1: (0, len(combined_text))}

    ############################################################
    #   Extract Excel Text and Sheet Boundaries                 #
    ############################################################
    def extract_excel(self, file_path: Path) -> tuple[str, dict[int, tuple[int, int]]]:
        """Return combined text and character ranges keyed by sheet number."""
        workbook = load_workbook(file_path, data_only=True)
        text = []
        page_boundaries = {}
        position = 0

        try:
            for sheet_number, sheet in enumerate(workbook.worksheets, start=1):
                sheet_lines = [f"Sheet: {sheet.title}"]
                for row in sheet.iter_rows(values_only=True):
                    row_values = [str(cell) for cell in row if cell is not None]
                    if row_values:
                        sheet_lines.append(" | ".join(row_values))
                sheet_text = "\n".join(sheet_lines)
                if text:
                    position += 1  # Account for the existing newline between sheets.
                start = position
                text.append(sheet_text)
                position += len(sheet_text)
                page_boundaries[sheet_number] = (start, position)
        finally:
            workbook.close()
        return "\n".join(text), page_boundaries

    ############################################################
    #   Extract PowerPoint Text and Slide Boundaries            #
    ############################################################
    def extract_slide(self, file_path: Path) -> tuple[str, dict[int, tuple[int, int]]]:
        """Return combined text and character ranges keyed by slide number."""
        presentation = Presentation(file_path)
        text = []
        page_boundaries = {}
        position = 0

        for slide_number, slide in enumerate(presentation.slides, start=1):
            slide_lines = [f"Slide {slide_number}:"]

            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_lines.append(shape.text.strip())
            slide_text = "\n".join(slide_lines)
            if text:
                position += 1  # Account for the existing newline between slides.
            start = position
            text.append(slide_text)
            position += len(slide_text)
            page_boundaries[slide_number] = (start, position)

        return "\n".join(text), page_boundaries

    def extract_file(self, file_path: Path) -> tuple[object, dict[int, tuple[int, int]]]:
        extension = file_path.suffix.lower()

        if extension == ".txt":
            return self.extract_txt(file_path)

        if extension == ".pdf":
            return self.extract_pdf(file_path)

        if extension == ".docx":
            return self.extract_docx(file_path)

        if extension in {".xlsx", ".xlsm"}:
            return self.extract_excel(file_path)

        if extension == ".pptx":
            return self.extract_slide(file_path)

        if extension == ".json":
            print(f"JSON file detected: {file_path}. Skipping extraction. Ensure you have a custom ChunkingFunc implementation.")
            with file_path.open("r", encoding="utf-8") as file:
                return json.load(file), {}  # Custom JSON data has no page layout.

        raise ValueError(f"Unsupported file type: {extension}")

    def controller(self, recursive: bool = True) -> Dict[str, tuple[object, dict[int, tuple[int, int]]]]:
        extracted_text = {}

        for directory in self.directories:
            if not directory.exists():
                continue

            # If the provided path is an individual file, process that file directly.
            if directory.is_file():
                files = [directory]
            else:
                files = directory.rglob("*") if recursive else directory.glob("*")

            for file_path in files:
                if not file_path.is_file():
                    continue

                if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                    continue

                try:
                    extracted_text[str(file_path)] = self.extract_file(file_path)
                except Exception as error:
                    extracted_text[str(file_path)] = (f"ERROR: {error}", {})

        return extracted_text
