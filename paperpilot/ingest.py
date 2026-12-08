"""Text extraction and page-safe section-aware chunking."""
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
import pymupdf as fitz
from .config import settings

HEADING = re.compile(r'^\s*(?:\d+(?:\.\d+)*\.?\s+)?(abstract|introduction|related work|background|methods?|methodology|approach|model architecture|pre-training bert|fine-tuning bert|training data and batching|training|machine translation|experiments?|results|discussion|limitations|conclusions?|references|bibliography|literature cited)\s*$', re.I)

@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    paper_id: str
    title: str
    section: str
    page: int
    text: str

def file_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:24]

def clean(text: str) -> str:
    return re.sub(r'\s+', ' ', re.sub(r'(?<=\w)-\s*\n\s*(?=\w)', '', text)).strip()

def parse_pdf(data: bytes, name: str):
    if not data or len(data) > settings.max_bytes:
        raise ValueError('PDF must be nonempty and no larger than 25 MB.')
    try:
        doc = fitz.open(stream=data, filetype='pdf')
    except Exception as e:
        raise ValueError('Invalid or unreadable PDF.') from e
    with doc:
        if not doc.is_pdf or doc.needs_pass or not 0 < len(doc) <= settings.max_pages:
            raise ValueError('Use an unlocked PDF of at most 200 pages.')
        title = clean((doc.metadata or {}).get('title') or '')
        if not title:
            # Prefer a prominent first-page text block over an arXiv filename.
            candidates = []
            for block in doc[0].get_text('dict').get('blocks',[]):
                spans = [s for line in block.get('lines',[]) for s in line.get('spans',[])]
                if not spans:
                    continue
                size = max(s['size'] for s in spans)
                text = clean(' '.join(s['text'] for s in spans if s['size']>=size*0.9))
                if 3<=len(text.split())<=35 and len(text)>=15 and not re.search(r'@|arxiv:|copyright|permission|^abstract\b',text,re.I):
                    candidates.append((size,text))
            title = max(candidates,key=lambda x:x[0])[1] if candidates else Path(name).stem
        section = 'Front matter'
        paragraphs = []
        for pno, page in enumerate(doc, 1):
            for block in page.get_text('blocks', sort=True):
                if block[6] != 0:
                    continue
                # Preserve heading lines even when a heading shares a PDF block with text.
                pending = []
                for line in block[4].splitlines():
                    match = HEADING.fullmatch(line)
                    if match:
                        if pending:
                            paragraphs.append((clean('\n'.join(pending)), section, pno))
                        pending = []
                        section = match.group(1).title()
                        if section.lower() in {'references','bibliography','literature cited'}:
                            return file_id(data), title, paragraphs
                    else:
                        pending.append(line)
                if pending:
                    text = clean('\n'.join(pending))
                    if len(text) >= 15:
                        paragraphs.append((text, section, pno))
        return file_id(data), title, paragraphs

def chunk(paragraphs, pid, title, target=None, overlap=None):
    target = settings.chunk_words if target is None else target
    overlap = settings.overlap if overlap is None else overlap
    if not 0 <= overlap < target or target < 20:
        raise ValueError('Require 0 <= overlap < chunk size, and size >= 20.')
    groups = []
    for text, section, page in paragraphs:
        if not groups or groups[-1][:2] != (section, page):
            groups.append((section, page, []))
        groups[-1][2].extend(text.split())
    out = []
    for section, page, words in groups:
        start = 0
        while start < len(words):
            end = min(start + target, len(words))
            if end - start >= 8:
                out.append(Chunk(f'{pid}-{len(out)}', pid, title, section, page, ' '.join(words[start:end])))
            if end == len(words):
                break
            start = end - overlap
    return out

def ingest_pdf(data: bytes, name: str):
    pid, title, paragraphs = parse_pdf(data, name)
    chunks = chunk(paragraphs, pid, title)
    if not chunks:
        raise ValueError('No usable text found. Scanned PDFs need OCR, which is not included.')
    return chunks
