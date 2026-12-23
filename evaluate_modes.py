"""Run the fixed sample evaluation. Uses Pinecone and OpenRouter."""
import csv, hashlib, json, os, time
import argparse
from pathlib import Path
from statistics import median, mean
import rag

OUT = rag.ROOT/'examples'/'benchmark'
QA = OUT.parent/'qa'
MODES = ['dense','sparse','hybrid']


def fixtures():
    library = rag.library()
    docs = {}
    for name,digest in json.loads((QA/'samples.json').read_text()).items():
        if name not in library:
            raise SystemExit(f"Missing benchmark file: {name}. See README.md for the ten-file setup or use the saved results in examples/.")
        data = library[name].read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError(f'Unexpected file: {name}')
        docs[name] = rag.extract(name,data)
    with (QA/'questions.csv').open() as f:
        cases = list(csv.DictReader(f))
    for c in cases:
        c['gold'] = {'P1':'3','P2':'1|1','P3':'1','P4':'1','P5':'2'}.get(c['id'],'')
    for i,names,q,expected,gold in [
        ('R1','grocery-list.pdf','What would I pay for the two-kilogram bag of long grain rice?','$6.99','3'),
        ('R2','Film Transcript - Radio Orchard.txt','When did Eden’s grandmother make the tape labeled Pear trees, side B?','1978','2'),
        ('C1','Bank Statement - May.pdf|Electricity Bill - April.pdf','Was the Fernwick Electric bill paid before its due date? Give both dates and cite both files.','Yes, paid May 12 before May 15, 2026','1|1'),
        ('C2','Camera Receipt.pdf|Camera Warranty.md','What was the total paid for the camera and when does the removable battery warranty expire? Cite both documents.','$149 and November 7, 2026','1|1'),
        ('S1','workshop.md','Summarize the Lantern workshop in one sentence covering time, room, what to bring and what the organizer supplies.','Friday 10 am, Room 318, sketchbook and pencil, remaining materials supplied','1')]:
        cases.append(dict(id=i,files=names,question=q,expected=expected,gold=gold))
    return docs,cases


def run(output):
    rag.load_dotenv(rag.ROOT/'.env')
    docs,cases=fixtures()
    output.mkdir(exist_ok=True, parents=True)
    path=output/'runs.jsonl'
    done=set()
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line)
            done.add((r['id'],r['mode']))
    with rag.Pinecone() as pc, path.open('a') as f:
        connections={n:rag.prepare(pc,records) for n,records in docs.items()}
        for j,c in enumerate(cases):
            names=c['files'].split('|')
            selected={n:docs[n] for n in names}
            for mode in MODES[j%3:]+MODES[:j%3]:
                if (c['id'],mode) in done:
                    continue
                start=time.perf_counter()
                hits=rag.retrieve_selected(pc,selected,c['question'],mode,connections)
                retrieved=time.perf_counter()
                answer=rag.answer(c['question'],hits)
                end=time.perf_counter()
                ranks=[]
                for k,name in enumerate(names,1):
                    prefix=f'Doc {k} · ' if len(names)>1 else ''
                    ids={(prefix+t['source'],t['text']):t['_id'] for t in docs[name]}
                    ranks.append([ids[h['source'],h['text']] for h in hits if h['source'].startswith(prefix)])
                row=dict(c,mode=mode,ranked_ids=ranks,answer=answer,model=os.getenv('OPENROUTER_MODEL') or rag.MODEL,
                         retrieval_ms=round(1000*(retrieved-start)),total_ms=round(1000*(end-start)))
                if c['gold']:
                    gold=c['gold'].split('|')
                    found=[int(target in rank[:3]) for rank,target in zip(ranks,gold)]
                    row.update(precision3=sum(found)/(3*len(gold)),recall3=sum(found)/len(gold),
                               any_hit=int(any(found)),complete=int(all(found)),
                               returned_precision=sum(found)/max(1,sum(map(len,ranks))))
                print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
                print(c['id'],mode,flush=True)


def summarize(out):
    runs=[json.loads(s) for s in (out/'runs.jsonl').read_text().splitlines()]
    assert len(runs)==len(set((r['id'],r['mode']) for r in runs))==45
    def write(name,rows):
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader();w.writerows(rows)
    summary=[]
    for mode in ('dense','sparse','hybrid'):
        rows=[r for r in runs if r['mode']==mode]
        pos=[r for r in rows if r['gold']]
        summary.append(dict(mode=mode,full_evidence=sum(r['complete'] for r in pos),
            any_evidence=sum(r['any_hit'] for r in pos),
            median_retrieval_ms=median(r['retrieval_ms'] for r in rows),
            median_total_ms=median(r['total_ms'] for r in rows),
            within_15s=sum(r['total_ms']<=15000 for r in rows),
            precision_at_3=round(mean(r['precision3'] for r in pos),4),
            recall_at_3=round(mean(r['recall3'] for r in pos),4),
            returned_precision=round(mean(r['returned_precision'] for r in pos),4)))
    write('metrics.csv',summary)
    # Keep the raw response in runs.jsonl and avoid trailing spaces in the CSV.
    columns = ('id', 'mode', 'files', 'question', 'expected', 'gold', 'ranked_ids',
               'complete', 'retrieval_ms', 'total_ms', 'answer')
    answers = []
    for run_record in runs:
        row = {key: run_record.get(key, '') for key in columns}
        row['answer'] = '\n'.join(line.rstrip() for line in row['answer'].split('\n'))
        answers.append(row)
    write('answers.csv', answers)
    print(summary)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT/'latest')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if not args.summarize_only:
        run(args.output)
    summarize(args.output)
