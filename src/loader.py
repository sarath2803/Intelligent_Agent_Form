def load_document(file_path):
    """
    Load a document from a file path and return its text content.
    Supports .txt files; extend for other formats (e.g., PDF) if needed.
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except Exception as e:
        raise Exception(f"Error loading document: {e}")
