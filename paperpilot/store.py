"""Persistent vector index. Models are loaded only when used."""
from functools import lru_cache
import hashlib
import re
from .config import settings

@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embed_model, device='cpu')

def tokens(s):
    return re.findall(r'[\w]+(?:[-.][\w]+)*', s.lower())

def rrf(rankings, constant=60):
    scores = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0) + 1/(constant+rank)
    return sorted(scores, key=scores.get, reverse=True)

class PaperStore:
    def __init__(self, namespace=None):
        import chromadb
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(settings.data_dir/'chroma'))
        signature = hashlib.sha256(f'{settings.embed_model}:{settings.chunk_words}:{settings.overlap}:v1'.encode()).hexdigest()[:12]
        suffix = '_'+namespace if namespace else ''
        self.col = self.client.get_or_create_collection('papers_'+signature+suffix, configuration={'hnsw': {'space':'cosine'}}, embedding_function=None)

    @staticmethod
    def scope(paper_ids):
        return {'paper_id': {'$in': list(paper_ids)}} if paper_ids else None

    def has_paper(self, pid):
        return bool(self.col.get(where={'paper_id':pid}, limit=1, include=[])['ids'])

    def add_chunks(self, chunks):
        for i in range(0, len(chunks), 64):
            batch = chunks[i:i+64]
            texts = [c.text for c in batch]
            self.col.upsert(ids=[c.chunk_id for c in batch], documents=texts,
                embeddings=embedder().encode(texts, normalize_embeddings=True, batch_size=32).tolist(),
                metadatas=[{'paper_id':c.paper_id,'title':c.title,'section':c.section,'page':c.page} for c in batch])

    def list_papers(self):
        seen = {}
        for m in self.col.get(include=['metadatas'])['metadatas']:
            p = seen.setdefault(m['paper_id'], {'paper_id':m['paper_id'],'title':m['title'],'chunks':0})
            p['chunks'] += 1
        return list(seen.values())

    def get_chunks(self, paper_ids=None):
        if paper_ids == []:
            return []
        result = self.col.get(where=self.scope(paper_ids), include=['documents','metadatas'])
        return [{'id':i,'text':t,'meta':m,'score':None} for i,t,m in zip(result['ids'],result['documents'],result['metadatas'])]

    def search(self, query, k=6, paper_ids=None, mode='vector'):
        if paper_ids == [] or self.col.count() == 0:
            return []
        q = ('Represent this sentence for searching relevant passages: ' if 'bge-' in settings.embed_model.lower() else '') + query
        n = min(self.col.count(), max(k,20) if mode=='hybrid' else max(k*2,k))
        res = self.col.query(query_embeddings=[embedder().encode(q, normalize_embeddings=True).tolist()], n_results=n,
            where=self.scope(paper_ids), include=['documents','metadatas','distances'])
        hits = [{'id':i,'text':t,'meta':m,'score':1-float(d)} for i,t,m,d in zip(res['ids'][0],res['documents'][0],res['metadatas'][0],res['distances'][0])]
        # Mild penalty for front matter, except questions about authors or titles.
        if not re.search(r'\b(author|authors|affiliation|title|institution|abstract)\b',query,re.I):
            hits.sort(key=lambda h: h['score'] - (0.06 if h['meta']['section']=='Front matter' else 0), reverse=True)
        if mode != 'hybrid':
            return hits[:k]
        from rank_bm25 import BM25Okapi
        docs = self.get_chunks(paper_ids)
        if not docs:
            return []
        scores = BM25Okapi([tokens(d['text']) for d in docs]).get_scores(tokens(query))
        lexical = [docs[i]['id'] for i in sorted(range(len(docs)),key=lambda i: -scores[i]) if scores[i]>0][:20]
        hits = [h for h in hits if h['score']>=settings.min_score]
        merged = {d['id']:d for d in docs}
        merged.update({h['id']:h for h in hits})
        return [merged[i] for i in rrf([[h['id'] for h in hits],lexical])[:k]]

    def delete_paper(self,pid):
        self.col.delete(where={'paper_id':pid})
