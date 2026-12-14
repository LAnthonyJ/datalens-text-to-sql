"""Replay one archived answer on all three synthetic database fixtures."""
from pathlib import Path
import json
import sys

domain=Path(__file__).resolve().parents[1]/"domain"
sys.path.insert(0,str(domain))
from sql_cases import fixture, statement, execute


def main():
    schemas=json.loads((domain/"confirm-db.json").read_text(encoding="utf-8-sig"))
    schema=next(s for s in schemas if s["id"]=="db-architecture")
    case=schema["cases"][4]
    with (domain/"results/confirm-b-answers.jsonl").open(encoding="utf8") as file:
        archived=next(v for v in map(json.loads,file) if v["id"]=="db-architecture-5")
    sql=statement(archived["lora_answer"])
    print(case["question"])
    print(sql)
    for i,extra in enumerate([{},*schema["extra"]]):
        db=fixture(schema,extra)
        try:
            result=execute(db,sql)
            assert result==execute(db,case["sql"])
            assert list(result.elements())==[(i+2,)]
            print(f"Fixture {i+1}: {i+2} mills")
        finally:
            db.close()


if __name__=="__main__":
    main()
