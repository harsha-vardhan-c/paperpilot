"""Generate clearly synthetic papers and six smoke questions. Not a real research benchmark."""
import json
from pathlib import Path
import fitz
from paperpilot.ingest import file_id

def main():
    folder=Path('data/synthetic'); folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,method,dataset,result in [('Synthetic Study A','linear regression','Orchid-100','mean absolute error of 4.2'),('Synthetic Study B','random forest','Maple-200','mean absolute error of 3.1'),('Synthetic Study C','gradient boosting','Cedar-300','mean absolute error of 2.8')]:
        text=f'{name}\n\nAbstract\nThis fictional study illustrates a supervised learning workflow on a fabricated dataset.\n\nMethods\nThe study used {method} as its main prediction method.\nThe evaluation dataset was named {dataset} for this fictional experiment.\n\nResults\nThe reported result was a {result} on the test set.\n\nLimitations\nThe results are synthetic and should never be treated as scientific evidence.'
        with fitz.open() as doc:
            doc.set_metadata({'title':name}); page=doc.new_page(); page.insert_textbox(fitz.Rect(45,45,550,780),text,fontsize=11); data=doc.tobytes()
        (folder/(name+'.pdf')).write_bytes(data); pid=file_id(data)
        for q,e in [('Which prediction method was used?',method),('Which dataset was used?',dataset)]: rows.append({'paper_id':pid,'question':q,'evidence':[e],'expected_answer':e,'answerable':True})
        rows.append({'paper_id':pid,'question':'Which GPU model was used?','evidence':[],'expected_answer':'','answerable':False})
    Path('eval/smoke.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    print('Generated three synthetic PDFs. Upload the files from data/synthetic, then run python -m eval.run_eval --golden eval/smoke.jsonl')
if __name__=='__main__': main()
