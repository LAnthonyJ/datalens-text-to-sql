"""Run the pinned evaluator with a single reusable event loop for Windows."""
from pathlib import Path
import asyncio
import sys
import types

from budgets import DOMAIN

sys.path.insert(0,str(DOMAIN))
import spider_score


def main():
    location = Path(sys.argv[sys.argv.index("--evaluator")+1]).resolve()
    # Verify the checkout before importing its code, as in the original runner.
    revision = spider_score.subprocess.check_output(
        ["git","-C",str(location),"rev-parse","HEAD"],text=True).strip()
    if revision != spider_score.REVISION:
        raise ValueError("Unexpected test-suite-sql-eval revision")
    sys.path.insert(0,str(location))
    import exec_eval
    original = exec_eval.asyncio
    with asyncio.Runner() as runner:
        # Preserve upstream wait_for and exception handling. Only loop lifetime changes.
        proxy = types.SimpleNamespace(**vars(original))
        proxy.run = runner.run
        exec_eval.asyncio = proxy
        try:
            spider_score.main()
        finally:
            exec_eval.asyncio = original


if __name__=="__main__":
    main()
