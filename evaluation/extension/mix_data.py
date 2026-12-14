"""New database and language splits for a token-matched continuation experiment."""
import sqlite3
from collections import Counter
from join_data import TRAIN, DEV, TEST, cases, schema, fixtures
from sql_cases import execute, statement

D = """harbor:berth acrobat:routine mason:job lodge:guest botanist:plant
 baker:loaf canvas:stain referee:game dentist_office:checkup forge:tool
 composer:piece miller:grain""".split()
T = """beekeeper:hive weaver:rug potter:bowl caravan:wagon printshop:poster
 florist:bouquet sailor_team:regatta keeper:animal copper:coin architect:plan
 theatre:play farmer_market:stall vessel:cruise mountain:cabin bus:ticket
 doctor:remedy watchmaker:watch rider:mount geologist:mineral tailor:coat
 laboratory:specimen dairy:cheese ranch:calf shop:sale""".split()
SEEDS=(35,137,811)
ARMS=('p0','p25','p50','p75','p100','ramp')
def dataset(pairs):
    result=[]
    for i,pair in enumerate(pairs):
        p,c,pk,fk,n,v=schema(pair,i)
        ref={r["kind"]:r for r in cases(pair,i)}
        prefix=ref["match"]["prompt"].split(". Give")[0]+". "
        suffix=f" The declared relationship is {c}.{fk} to {p}.{pk}."
        join=f"{p} p JOIN {c} c ON p.{pk} = c.{fk}"
        for task in ('match','anti','filter','count'):
            result.append(dict(ref[task],level='schema',multi=task in ('match','anti')))
        # Paraphrases retain the reference SQL semantics, including multiplicity.
        for task,question in [
          ('zero',f"Show each {p} key together with its total number of linked {c} records, even if there are none."),
          ('nonnull',f"Return pairs of {p} {n} and {c} {v} for linked records. Omit missing {v} values only."),
          ('group',f"What is the mean {v} for each {fk} in {c}? Output the key and mean, including the NULL group."),
          ('distinct',f"Which different non-null values occur in the {fk} column of {c}?")]:
            result.append(dict(ref[task],level='rewrite',multi=task in ('zero','nonnull'),
                               prompt=prefix+question+suffix))
        for j,(kind,q,sql) in enumerate([
          ('high',f"List the {p} {n} and {c} entry_id for linked rows with {v} of 5 or higher.",
           f"SELECT p.{n}, c.entry_id FROM {join} WHERE c.{v} >= 5;"),
          ('many',f"Which {p} keys have two or more associated {c} rows?",
           f"SELECT p.{pk} FROM {join} GROUP BY p.{pk} HAVING COUNT(*) >= 2;"),
          ('different',f"How many distinct non-null {fk} values occur in {c}?",
           f"SELECT COUNT(DISTINCT {fk}) FROM {c};"),
          ('sumhigh',f"Return the sum of {v} values at least 5 in {c}. Return NULL if none qualify.",
           f"SELECT SUM({v}) FROM {c} WHERE {v} >= 5;")]):
            result.append(dict(id=p+'-'+kind,kind=kind,pair=pair,i=i,level='compose',
                               multi=j<2,prompt=prefix+q+suffix,sql=sql))
    return result

def build():
    names=[t for s in TRAIN+DEV+TEST+D+T for t in s.split(':')]
    assert len(names)==len(set(names)) and (len(D),len(T))==(12,24)
    pack=dict(dev=dataset(D),test=dataset(T))
    for rows in pack.values():
        assert len({r['id'] for r in rows})==len(rows)
        assert set(Counter((r['pair'],r['multi'],r['level']) for r in rows).values())=={2}
    return pack

def grade(row,answer):
    ok=valid=True
    for db,expected in fixtures(row):
        try:
            ok &= execute(db,statement(answer))==expected
        except (sqlite3.Error,ValueError):
            ok=valid=False
    return int(ok),int(valid)

def select(scores):
    # Numbers are pooled counts (one baseline run, three repeats per continuation).
    eligible=[a for a in ARMS if scores[a][0]/216>=scores['final'][0]/72-.05]
    return max(eligible,key=lambda a:(scores[a][1],scores[a][0])) if eligible else 'final'

if __name__=='__main__':
    for key,rows in build().items():
        for row in rows:
            assert grade(row,row["sql"])==(1,1),row["id"]
        print(key,len(rows),'gold queries verified on 3 fixtures')

