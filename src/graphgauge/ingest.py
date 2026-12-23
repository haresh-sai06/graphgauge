from html.parser import HTMLParser
from pathlib import Path

from pydantic import BaseModel

SUFFIXES = {".md", ".txt", ".html", ".htm", ".pdf"}
BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "table"}


class Chunk(BaseModel):
    id: str
    doc: str
    text: str


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in (".html", ".htm"):
        parser = _HTMLText()
        parser.feed(text)
        return "".join(parser.parts)
    return text


def chunk_text(text: str, max_words: int) -> list[str]:
    """Pack whole paragraphs into chunks; split only a paragraph that is too long on its own."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in text.replace("\r\n", "\n").split("\n\n"):
        words = paragraph.split()
        for start in range(0, len(words), max_words):
            piece = words[start : start + max_words]
            if current and size + len(piece) > max_words:
                chunks.append("\n".join(current))
                current, size = [], 0
            current.append(" ".join(piece))
            size += len(piece)
    if current:
        chunks.append("\n".join(current))
    return chunks


def load_folder(folder: str | Path, max_words: int) -> list[Chunk]:
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"not a folder: {root}")
    chunks = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUFFIXES:
            doc = path.relative_to(root).as_posix()
            for i, text in enumerate(chunk_text(read_text(path), max_words)):
                chunks.append(Chunk(id=f"{doc}#{i}", doc=doc, text=text))
    if not chunks:
        raise ValueError(f"no readable {sorted(SUFFIXES)} files with text in {root}")
    return chunks
