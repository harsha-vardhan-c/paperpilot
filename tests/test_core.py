import pymupdf as fitz
from paperpilot.ingest import chunk,clean,ingest_pdf
from paperpilot.prompts import parse_citations,NOT_FOUND
from paperpilot.store import rrf
from paperpilot.service import PaperPilot
from eval.run_eval import metrics

def test_clean(): assert clean('learn-\ning\n well')=='learning well'
def test_chunk_budget_and_page():
    c=chunk([('a '*300,'Method',1),('b '*100,'Method',2),('c '*60,'Results',2)],'id','title',target=100,overlap=20)
    assert all(len(x.text.split())<=100 for x in c)
    assert all(len(set(x.text.split()))==1 for x in c)
    assert {x.page for x in c}=={1,2}
def test_zero_overlap():
    c=chunk([(' '.join(str(i) for i in range(100)),'Method',1)],'id','title',target=50,overlap=0)
    assert len(c)==2 and c[1].text.startswith('50 ')
def test_real_pdf_ingestion():
    with fitz.open() as d:
        p=d.new_page(); p.insert_text((40,40),'Methods\nThe experiment uses a small controlled dataset and a simple model.'); data=d.tobytes()
    c=ingest_pdf(data,'sample.pdf'); assert c[0].page==1 and 'dataset' in c[0].text
def test_citations(): assert parse_citations('A [S1] B [S2][S9]',[{},{}])==([1,2],[9])
def test_rrf(): assert rrf([['a','b'],['b','c']])[0]=='b'
def test_metrics(): assert metrics([1,2,None])=={'hit_rate':2/3,'mrr':.5}
class FakeStore:
    def search(self,*args,**kw):
        if kw.get('paper_ids')==[]: return []
        return [{'id':'x','text':'The optimizer was Adam.','meta':{'title':'T','section':'Method','page':2,'paper_id':'id'},'score':.8}]
def test_cited_answer():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:'Adam [S1]'); assert pp.ask('Which optimizer?')['status']=='cited'
def test_no_evidence():
    pp=PaperPilot(FakeStore(),lambda *a,**kw: (_ for _ in ()).throw(AssertionError('No LLM call expected'))); assert pp.ask('Question',[])['answer']==NOT_FOUND
def test_invalid_reference():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:'Adam [S9]'); assert pp.ask('Which optimizer?')['status']=='citation_error'

def test_brief_one_generation_call():
    calls=[]
    def llm(*a,**kw): calls.append(a); return 'Method [S1]'
    out=PaperPilot(FakeStore(),llm).summarize('id')
    assert len(calls)==1 and out['status']=='cited'

def test_compare_scopes_each_paper():
    class Store(FakeStore):
        def __init__(self): self.scopes=[]
        def list_papers(self): return [{'paper_id':'a','title':'A'},{'paper_id':'b','title':'B'}]
        def search(self,*a,**kw): self.scopes.append(kw['paper_ids']); return super().search(*a,**kw)
    store=Store(); pp=PaperPilot(store,lambda *a,**kw:'Methods [1]')
    pp.compare(['a','b'],['method','results'])
    assert store.scopes==[['a'],['b'],['a'],['b']]


def test_uncited_statement_rejected():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:'Adam [S1]\nUncited factual statement.')
    assert pp.ask('Question')['status']=='citation_error'

def test_paper_reference_not_confused_with_evidence_id():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:'Adam [1]')
    assert pp.ask('Question')['status']=='citation_error'

def test_abstention_with_irrelevant_hits():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:NOT_FOUND)
    assert pp.ask('Population?')['status']=='not_found'

def test_display_citation_format():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:'Adam [S1]')
    assert pp.ask('Optimizer?')['answer']=='Adam [1]'

def test_comparison_citations_belong_to_paper():
    import json
    class Store(FakeStore):
        def list_papers(self):
            return [{'paper_id':'a','title':'A'},{'paper_id':'b','title':'B'}]
        def search(self,*args,**kw):
            pid=kw['paper_ids'][0]
            h=super().search(*args,**kw)[0]
            return [{**h,'id':pid,'meta':{**h['meta'],'paper_id':pid}}]
    def response(refs):
        return json.dumps({'rows':[{'cells':[{'text':'Adam','sources':[refs[0]]},{'text':'Adam','sources':[refs[1]]}]}]})
    pp=PaperPilot(Store(),lambda *a,**kw:response([1,2]))
    out=pp.compare(['a','b'],['method'])
    assert out['status']=='cited' and out['valid_citations']==[1,2] and '| method | Adam [1] | Adam [2] |' in out['answer']
    pp.llm=lambda *a,**kw:response([2,1])
    assert pp.compare(['a','b'],['method'])['status']=='citation_error'
    pp.llm=lambda *a,**kw:'not valid JSON'
    assert pp.compare(['a','b'],['method'])['status']=='citation_error'

def test_context_budget():
    from paperpilot.prompts import bounded_hits
    hits=[{'text':'word '*1000} for _ in range(4)]
    result=bounded_hits(hits,budget=400)
    assert len(result)==4 and sum(len(h['text']) for h in result)<=408
    assert len(hits[0]['text'])==5000

def test_session_pdf_paths(tmp_path):
    p1=PaperPilot(FakeStore(),data_dir=tmp_path/'one')
    p2=PaperPilot(FakeStore(),data_dir=tmp_path/'two')
    assert p1.data_dir!=p2.data_dir
