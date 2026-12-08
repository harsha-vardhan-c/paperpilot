import pymupdf as fitz
import json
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
def response(text='Adam',refs=None):
    return json.dumps({'sections':[{'heading':'','claims':[{'text':text,'sources':[1] if refs is None else refs}]}]})

class FakeStore:
    def search(self,*args,**kw):
        if kw.get('paper_ids')==[]: return []
        return [{'id':'x','text':'The optimizer was Adam.','meta':{'title':'T','section':'Method','page':2,'paper_id':'id'},'score':.8}]
def test_cited_answer():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:response()); assert pp.ask('Which optimizer?')['status']=='cited'
def test_no_evidence():
    pp=PaperPilot(FakeStore(),lambda *a,**kw: (_ for _ in ()).throw(AssertionError('No LLM call expected'))); assert pp.ask('Question',[])['answer']==NOT_FOUND
def test_invalid_reference():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:response(refs=[9])); assert pp.ask('Which optimizer?')['status']=='citation_error'

def test_brief_one_generation_call():
    calls=[]
    def llm(*a,**kw): calls.append(a); return response('Method')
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
    raw=json.dumps({'sections':[{'heading':'Method','claims':[{'text':'Adam','sources':[1]},{'text':'Uncited factual statement.','sources':[]}]}]})
    pp=PaperPilot(FakeStore(),lambda *a,**kw:raw)
    out=pp.ask('Question')
    assert out['status']=='partial' and 'Adam [1]' in out['answer'] and 'Uncited factual statement' not in out['answer']
    assert out['raw_response']==raw

def test_paper_reference_not_confused_with_evidence_id():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:'Adam [1]')
    assert pp.ask('Question')['status']=='citation_error'

def test_abstention_with_irrelevant_hits():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:'{"sections":[]}')
    assert pp.ask('Population?')['status']=='not_found'

def test_display_citation_format():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:response())
    assert pp.ask('Optimizer?')['answer']=='- Adam [1]'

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
        return json.dumps({'cells':{'r1c1':{'text':'Adam','sources':[refs[0]]},'r1c2':{'text':'Adam','sources':[refs[1]]}}})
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


def test_structured_answer_rejects_wrong_source():
    pp=PaperPilot(FakeStore(),lambda *a,**kw:response(refs=[99]))
    out=pp.ask('Question')
    assert out['status']=='citation_error' and out['diagnostic']

def test_structured_missing():
    from paperpilot.prompts import MISSING
    pp=PaperPilot(FakeStore(),lambda *a,**kw:response(MISSING,[]))
    assert pp.ask('Question')['status']=='not_found'

def test_comparison_partial_only_keeps_valid_cell():
    from paperpilot.prompts import comparison_table
    hits=[{'meta':{'paper_id':'a'}},{'meta':{'paper_id':'b'}}]
    raw=json.dumps({'cells':{'r1c1':{'text':'Good','sources':[1]},'r1c2':{'text':'Wrong paper','sources':[1]}}})
    table,used,omitted=comparison_table(raw,hits,['a','b'],{'a':'A','b':'B'},['method'],allow_partial=True)
    assert used==[1] and omitted==1 and 'Wrong paper' not in table

def test_provider_requests_json(monkeypatch):
    from paperpilot import llm
    from paperpilot.prompts import SYSTEM,COMPARE_SYSTEM
    calls=[]
    class Reply:
        def raise_for_status(self): pass
        def json(self): return {'choices':[{'message':{'content':'{}'}}]}
    class Client:
        def post(self,*args,**kwargs):
            calls.append(kwargs['json'])
            return Reply()
    monkeypatch.setenv('GROQ_API_KEY','fake-test-key')
    monkeypatch.setattr(llm,'client',lambda:Client())
    for system in (SYSTEM,COMPARE_SYSTEM,'rewrite query'):
        llm.complete(system,'question')
    assert all(c['response_format']=={'type':'json_object'} for c in calls[:2])
    assert 'response_format' not in calls[2]


def test_comparison_copied_example_rejected():
    from paperpilot.prompts import comparison_table
    import pytest
    raw='{"rows":[{"cells":[{"text":"supported finding","sources":[1,2]},{"text":"Not stated in retrieved evidence.","sources":[]}]}]}'
    with pytest.raises((ValueError,KeyError)):
        comparison_table(raw,[{'meta':{'paper_id':'a'}},{'meta':{'paper_id':'b'}}],['a','b'],{'a':'A','b':'B'},['method','datasets','results','limitations'],allow_partial=True)

def test_comparison_multiple_aspects_and_missing_cell():
    from paperpilot.prompts import comparison_table
    hits=[{'meta':{'paper_id':'a'}},{'meta':{'paper_id':'b'}}]
    cells={f'r{r}c{c}':{'text':f'Finding {r} for paper {c}','sources':[c]} for r in range(1,5) for c in (1,2)}
    cells.pop('r4c2')
    table,used,omitted=comparison_table(json.dumps({'cells':cells}),hits,['a','b'],{'a':'A','b':'B'},['method','datasets','results','limitations'],allow_partial=True)
    assert len(table.splitlines())==6 and used==[1,2] and omitted==1

def test_numeric_results_guard():
    from paperpilot.prompts import safe_numeric_result
    prose='The large model achieves a BLEU score of 28.4 on translation.'
    hits=[{'text':prose+' MNLI QNLI SST-2 84.6 83.4 90.5 93.5'}]
    assert safe_numeric_result(prose,[1],hits)
    assert not safe_numeric_result('BERTBASE achieves 90.5/93.5 on SST-2.',[1],hits)
    assert not safe_numeric_result('The large model achieves a BLEU score of 41.0 on translation.',[1],hits)
