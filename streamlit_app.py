import streamlit as st
import json
from uuid import uuid4
from paperpilot.store import PaperStore
from pathlib import Path
from paperpilot.service import PaperPilot
from paperpilot.config import settings

st.set_page_config(page_title='PaperPilot | Research intelligence',layout='wide')
st.markdown('''<style>.block-container{max-width:1250px;padding-top:2rem} [data-testid="stMetric"]{border:1px solid #cbd5e133;padding:14px;border-radius:10px} h1{letter-spacing:-.035em}</style>''',unsafe_allow_html=True)
if 'paperpilot_engine' not in st.session_state:
    namespace=uuid4().hex
    st.session_state.paperpilot_engine=PaperPilot(store=PaperStore(namespace=namespace),data_dir=settings.data_dir/'sessions'/namespace)
pp=st.session_state.paperpilot_engine
for key,default in [('history',[]),('answer',None),('brief',None),('comparison',None)]:
    st.session_state.setdefault(key,default)

with st.sidebar:
    st.title('PaperPilot')
    st.caption('RESEARCH INTELLIGENCE')
    page=st.radio('Workspace',['Library','Paper brief','Evidence explorer','Compare papers','Evaluation'],label_visibility='collapsed')
    st.divider()
    mode=st.selectbox('Retrieval strategy',['vector','hybrid'],index=1 if settings.retrieval_mode=='hybrid' else 0)
    st.caption('Embeddings run on the app server. Retrieved passages are sent to Groq. Your library is isolated to this browser session; reconnecting may require uploading again. Use public papers only.')

papers=pp.store.list_papers()
labels={p['paper_id']:p['title'] for p in papers}
ids=list(labels)

def scope_label(pid):
    return f'{labels[pid]} · {pid[:6]}'

def sources(out):
    st.markdown(out['answer'])
    if out['status']=='citation_error':
        st.warning('Citation validation failed. Evidence is shown for manual inspection.')
    elif out['status']=='partial':
        st.warning('Partial answer: some claims or cells were omitted because references could not be validated.')
    elif out['status']=='cited':
        st.caption('Source references checked; factual support still requires verification.')
    if out.get('diagnostic'):
        st.caption(out['diagnostic'])
    if out.get('raw_response'):
        with st.expander('Validation details — unverified model response'):
            st.caption('Debug output only. Do not use this as a verified answer.')
            st.text(out['raw_response'])
    a,b,c=st.columns(3)
    a.metric('Evidence passages',len(out['sources']))
    b.metric('Retrieval / preparation',f"{out['retrieval_ms']/1000:.2f}s")
    c.metric('Total response',f"{out['latency_ms']/1000:.2f}s")
    for i,h in enumerate(out['sources'],1):
        m=h['meta']; cited=i in out['valid_citations']
        with st.expander(f"[{i}] {m['title']} · PDF p.{m['page']} · {m['section']}"+(' · Cited' if cited else '')):
            st.text(h['text'])
            if h.get('score') is not None:
                st.caption(f"Cosine similarity: {h['score']:.3f}")
            f=pp.data_dir/'papers'/f"{m['paper_id']}.pdf"
            if f.exists():
                st.download_button('Open source PDF (download)',f.read_bytes(),file_name=f"{m['paper_id']}.pdf",mime='application/pdf',key=f'{page}-{i}-{m["paper_id"]}')
    st.download_button('Export result',out['answer']+'\n\nSources:\n'+'\n'.join(f"[{i}] {h['meta']['title']} — PDF page {h['meta']['page']} — {h['text']}" for i,h in enumerate(out['sources'],1)),file_name='paperpilot-result.md')

def fail(e):
    st.error(str(e) if isinstance(e,(ValueError,RuntimeError)) else 'Operation failed. Check the terminal for configuration or dependency issues.')

if page=='Library':
    st.title('Your research library')
    st.write('Build a collection of research papers, then investigate the evidence.')
    a,b,c=st.columns(3); a.metric('Indexed papers',len(papers)); b.metric('Searchable passages',sum(p['chunks'] for p in papers)); c.metric('Workspace','Session')
    uploads=st.file_uploader('Add research papers',type=['pdf'],accept_multiple_files=True,help='Text-based PDFs, up to 25 MB and 200 pages each.')
    if st.button('Index selected PDFs',type='primary',disabled=not uploads):
        for f in uploads:
            try:
                with st.spinner(f'Indexing {f.name}…'):
                    pp.add_pdf(f.getvalue(),f.name)
            except Exception as e:
                fail(e); st.stop()
        st.rerun()
    st.subheader('Collection')
    if not papers: st.info('Upload at least one research paper to get started.')
    for p in papers:
        with st.container(border=True):
            a,b=st.columns([4,1]); a.subheader(p['title']); a.caption(f"{p['chunks']} passages · {p['paper_id'][:8]}")
            f=pp.data_dir/'papers'/f"{p['paper_id']}.pdf"
            if f.exists(): a.download_button('View PDF file',f.read_bytes(),file_name=f"{p['paper_id']}.pdf",key='pdf'+p['paper_id'])
            if b.button('Remove',key='delete'+p['paper_id']):
                pp.delete_paper(p['paper_id'])
                for k in ['answer','brief','comparison']: st.session_state[k]=None
                st.session_state.history=[]; st.rerun()

elif page=='Evaluation':
    st.title('Retrieval evaluation')
    st.write('Inspect evidence independently of the LLM. Run the benchmark from the terminal to measure hit@k, MRR, answer correctness and refusal behavior.')
    st.code('python -m eval.run_eval --golden eval/golden.jsonl --mode vector\npython -m eval.run_eval --golden eval/golden.jsonl --mode hybrid',language='bash')
    st.caption('Terminal benchmark uses its own local library. This session offers retrieval-only inspection. No fabricated benchmark results.')
    reports=[]
    for f in sorted(Path('reports').glob('*.json')):
        try: reports.append(json.loads(f.read_text()))
        except (ValueError,OSError): pass
    if reports: st.dataframe(reports,use_container_width=True)
    else: st.info('No benchmark reports yet.')
    if ids:
        selected=st.multiselect('Papers',ids,default=ids,format_func=scope_label)
        q=st.text_input('Retrieval-only question')
        if st.button('Inspect passages',disabled=not selected or not q.strip()):
            for h in pp.store.search(q,k=settings.top_k,paper_ids=selected,mode=mode):
                with st.container(border=True):
                    st.caption(f"{h['meta']['title']} · page {h['meta']['page']} · cosine {h['score'] if h['score'] is not None else 'not available'}")
                    st.text(h['text'])
else:
    if not papers:
        st.info('Add a paper in Library first.'); st.stop()
    if page=='Paper brief':
        st.title('Structured paper brief'); st.write('Extract the problem, method, data, results and limitations, with source references.')
        pid=st.selectbox('Research paper',ids,format_func=scope_label)
        if st.session_state.get('brief_scope')!=(pid,mode):
            st.session_state.brief=None; st.session_state.brief_scope=(pid,mode)
        if st.button('Generate brief',type='primary'):
            try:
                with st.spinner('Gathering evidence and generating the brief…'): st.session_state.brief=pp.summarize(pid,mode)
            except Exception as e: fail(e)
        if st.session_state.brief: sources(st.session_state.brief)
    elif page=='Evidence explorer':
        st.title('Evidence explorer'); st.write('Ask a focused research question and inspect the passages behind the answer.')
        selected=st.multiselect('Search scope',ids,default=ids,format_func=scope_label)
        scope=(tuple(selected),mode)
        if st.session_state.get('history_scope')!=scope:
            st.session_state.history=[]; st.session_state.answer=None; st.session_state.history_scope=scope
        q=st.text_area('Research question',placeholder='Which datasets and baselines did the authors use?')
        a,b=st.columns([1,1])
        if a.button('Find evidence and answer',type='primary',disabled=not selected or not q.strip()):
            try:
                with st.spinner('Retrieving relevant passages…'):
                    out=pp.ask(q,selected,st.session_state.history,mode)
                st.session_state.answer=out
                if out['status'] in ('cited','partial','not_found'):
                    st.session_state.history.extend([('user',q),('assistant',out['answer'])])
            except Exception as e: fail(e)
        if b.button('Clear previous context'): st.session_state.history=[]; st.session_state.answer=None
        if st.session_state.answer:
            st.caption('Search query: '+st.session_state.answer['query']); sources(st.session_state.answer)
    else:
        st.title('Cross-paper comparison'); st.write('Compare selected papers side by side. Missing evidence is reported explicitly.')
        selected=st.multiselect('Select 2–5 papers',ids,default=ids[:2],format_func=scope_label,max_selections=5)
        aspects=st.multiselect('Compare by',['problem and motivation','method','datasets','results','limitations'],default=['method','datasets','results','limitations'])
        if st.session_state.get('compare_scope')!=(tuple(selected),tuple(aspects),mode):
            st.session_state.comparison=None; st.session_state.compare_scope=(tuple(selected),tuple(aspects),mode)
        if st.button('Build comparison',type='primary',disabled=len(selected)<2 or not aspects):
            try:
                with st.spinner('Retrieving evidence separately from each paper…'): st.session_state.comparison=pp.compare(selected,aspects,mode)
            except Exception as e: fail(e)
        if st.session_state.comparison: sources(st.session_state.comparison)
