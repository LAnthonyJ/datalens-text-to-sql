"""Synthetic, schema-disjoint SQL curricula with independent expected results."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"domain"))
from sql_cases import fixture, execute
from collections import Counter

TRAIN="""artist:painting band:concert dentist:visit supplier:delivery tutor:lesson clinic:referral
dock:shipment pilot:flight cafe:orderline vet:exam vineyard:vintage citizen:permit
team:matchday writer:chapter planet:probe region:survey athlete:medal painter:exhibit
hospital:procedure_record violinist:performance author:book garage:repair
chef:recipe buyer:invoice coach:practice runner:race editor:issue warehouse:parcel
branch:deposit worker:shift courier:pickup hotel:booking driver:trip member:payment
designer:sketch grower:harvest cafe_owner:purchase factory:lot actor:appearance school:course""".split()
DEV="island:ferry camper:hike breeder:showing pianist:recital lab:assay tenant:lease maker:prototype trainer:session".split()
TEST="""bakery:batch farmer:crop library:loan reporter:article orchard:inspection
studio:recording museum:tour sailor:voyage college:seminar host:episode
pharmacy:prescription station:arrival orchestra:rehearsal miner:sample
mechanic:service park:event""".split()


def schema(pair, i):
    p,c=pair.split(":")
    pk=["id",p+"_id",p+"_no","code"][i%4]
    fk=[p+"_ref","owner_id","parent_code",p+"_key"][i%4]
    name=["name","title","label"][i%3]
    val=["cost","units","amount","rating","fee"][i%5]
    return p,c,pk,fk,name,val


def cases(pair,i):
    p,c,pk,fk,name,val=schema(pair,i)
    head=(f"Write a single SQLite SELECT query. Schema: {p}({pk} INTEGER PRIMARY KEY, {name} TEXT); "
          f"{c}(entry_id INTEGER, {fk} INTEGER, {val} INTEGER). ")
    link=f" The declared relationship is {c}.{fk} to {p}.{pk}."
    rel=f"{p} p JOIN {c} c ON p.{pk} = c.{fk}"
    queries=[
      ("match",f"Give the {p} {name} and {c} {val} for every matching {c} row, retaining repeated rows.",
       f"SELECT p.{name}, c.{val} FROM {rel}"),
      ("anti",f"List {p}.{pk} values without any matching {c}. Ignore unassigned rows.",
       f"SELECT p.{pk} FROM {p} p WHERE NOT EXISTS (SELECT 1 FROM {c} c WHERE c.{fk}=p.{pk})"),
      ("zero",f"For each {p} return its {pk} and the number of matching {c} rows. Keep zero counts.",
       f"SELECT p.{pk}, COUNT(c.{fk}) FROM {p} p LEFT JOIN {c} c ON p.{pk}=c.{fk} GROUP BY p.{pk}"),
      ("nonnull",f"For matched rows list {p}.{name} and {c}.{val} where {c}.{val} is known.",
       f"SELECT p.{name}, c.{val} FROM {rel} WHERE c.{val} IS NOT NULL"),
      ("filter",f"List {c} entry_id values where {val} is at least 5.",
       f"SELECT entry_id FROM {c} WHERE {val} >= 5"),
      ("count",f"How many {c} rows have a known {val}?",f"SELECT COUNT({val}) FROM {c}"),
      ("group",f"Return {fk} and average {val} by {fk} in {c}.",f"SELECT {fk}, AVG({val}) FROM {c} GROUP BY {fk}"),
      ("distinct",f"List unique known values of {fk} in {c}.",f"SELECT DISTINCT {fk} FROM {c} WHERE {fk} IS NOT NULL")]
    for kind,q,sql in queries:
        yield dict(id=p+"-"+kind,pair=pair,i=i,kind=kind,prompt=head+q+link,sql=sql+";")


def fixtures(row):
    p,c,pk,fk,name,val=schema(row["pair"],row["i"])
    for k in range(3):
        parents=[(1,"Elm"),(2,"Oak"),(3,"Elm"),(4,"Yew")]
        children=[(1,1,7),(2,1,7),(3,2,None),(4,None,3),(5,99,9)]
        if k>0: children.extend([(6,3,5),(7,2,2)])
        if k>1: children=[(1,None,None),(2,4,None),(3,4,6)]
        db=fixture(dict(ddl=[f"{p}({pk} INTEGER PRIMARY KEY,{name} TEXT)",
                              f"{c}(entry_id INTEGER,{fk} INTEGER,{val} INTEGER)"],
                        base={p:parents,c:children}),{})
        try:
            matches=[(n,v) for a,n in parents for _,b,v in children if a==b]
            expected={"match":matches,"nonnull":[(n,v) for n,v in matches if v is not None],
                "anti":[(a,) for a,_ in parents if not any(a==b for _,b,_ in children)],
                "zero":[(a,sum(a==b for _,b,_ in children)) for a,_ in parents],
                "filter":[(e,) for e,_,v in children if v is not None and v>=5],
                "count":[(sum(v is not None for _,_,v in children),)]}
            answer=execute(db,row["sql"])
            if row["kind"] in expected:
                assert answer==Counter(expected[row["kind"]]),row["id"]
            yield db,answer
        finally:
            db.close()


def build():
    assert len(set(TRAIN+DEV+TEST))==64
    assert len({t for pair in TRAIN+DEV+TEST for t in pair.split(":")})==128
    def pack(pairs,start,end):
        return [row for i,pair in enumerate(pairs) for row in list(cases(pair,i))[start:end]]
    return {"join":pack(TRAIN,0,4),"ordinary":pack(TRAIN,4,8),
            "dev":pack(DEV,0,6),"test":pack(TEST,0,6)}


def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()


if __name__=="__main__":
    for key,rows in build().items():
        for row in rows:
            for _ in fixtures(row):
                pass
        print(key,len(rows),digest(rows))
