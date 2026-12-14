"""Execute archived answers against synthetic SQLite fixtures. Never runs a model."""
import json
import sqlite3
import sys
from pathlib import Path
domain=Path(__file__).resolve().parents[1]/"domain"
sys.path.insert(0,str(domain))
from sql_cases import fixture, execute, statement

def compile_examples():
    dbs={d['id']:d for d in json.loads((domain/'confirm-db.json').read_text(encoding='utf-8-sig'))}
    rows=(domain/'results/confirm-b-answers.jsonl').read_text(encoding='utf8').splitlines()
    saved={r['id']:(i,r) for i,r in enumerate(map(json.loads,rows),1)}
    bundle=[]
    for ident,title in [('db-architecture-5','Count mills by year'),('db-aircraft-4','Match pilots to locations'),
                        ('db-behavior_monitoring-3','Group student records'),('db-csu_1-4','Find the missing field')]:
        number,row=saved[ident]
        key,index=ident.rsplit('-',1)
        db=dbs[key]
        question=db['cases'][int(index)-1]
        sql=statement(row['lora_answer'])
        fixtures=[]
        for extra in [{},*db['extra']]:
            conn=fixture(db,extra)
            try:
                expected=execute(conn,question['sql'])
                try:
                    actual=execute(conn,sql)
                    item=dict(rows=list(actual.elements()),correct=actual==expected)
                except (sqlite3.Error,ValueError) as exc:
                    item=dict(error=str(exc),correct=False)
                fixtures.append(dict(**item,reference=list(expected.elements())))
            finally:conn.close()
        assert len(fixtures)==3 and all(f["correct"] for f in fixtures)==bool(row["lora_pass"])
        bundle.append(dict(id=ident,title=title,question=question['question'],schema=db['ddl'],
                           sql=sql,line=number,fixtures=fixtures))
    return bundle
if __name__=='__main__':
    print(json.dumps(compile_examples(),indent=2))
