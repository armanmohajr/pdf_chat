from PyPDF2 import PdfReader


def load_pdf(file):
    """
    Reads uploaded PDF file and extracts text.
    """
    pdf = PdfReader(file)
    text = ""

    for page in pdf.pages:
        text += page.extract_text()

    return text
