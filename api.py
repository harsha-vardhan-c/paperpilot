from functools import lru_cache
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from paperpilot.service import PaperPilot
from paperpilot.config import settings
app=FastAPI(title='PaperPilot API',version='1.0')
@lru_cache(maxsize=1)
def pp(): return PaperPilot()
class Ask(BaseModel):
    question:str=Field(min_length=3,max_length=2000)
    paper_ids:list[str]|None=None
    history:list[tuple[str,str]]=Field(default_factory=list,max_length=8)
class Compare(BaseModel):
    paper_ids:list[str]=Field(min_length=2,max_length=5)
    aspects:list[str]=Field(default_factory=lambda:['method','datasets','results','limitations'],min_length=1,max_length=5)
def safe(fn,*args):
    try: return fn(*args)
    except ValueError as e: raise HTTPException(422,str(e)) from None
    except RuntimeError as e: raise HTTPException(503,str(e)) from None
@app.get('/health')
def health(): return {'status':'ok'}
@app.post('/papers')
def upload(file:UploadFile=File(...)):
    if not (file.filename or '').lower().endswith('.pdf'): raise HTTPException(400,'PDF files only.')
    data=file.file.read(settings.max_bytes+1)
    if len(data)>settings.max_bytes: raise HTTPException(413,'File too large.')
    return safe(pp().add_pdf,data,file.filename)
@app.get('/papers')
def list_papers(): return pp().store.list_papers()
@app.delete('/papers/{pid}')
def delete(pid:str): safe(pp().delete_paper,pid); return {'deleted':pid}
@app.post('/ask')
def ask(body:Ask): return safe(pp().ask,body.question,body.paper_ids,body.history)
@app.get('/papers/{pid}/summary')
def summary(pid:str): return safe(pp().summarize,pid)
@app.post('/compare')
def compare(body:Compare): return safe(pp().compare,body.paper_ids,body.aspects)
