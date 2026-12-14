"""Check tracked paths and local documentation without sending files anywhere."""
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote,urlsplit
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parents[1]
files=subprocess.check_output(['git','ls-files','-z'],cwd=root).decode().strip('\0').split('\0')
issues=[]
checked=0
credentials=re.compile(rb'-{5}BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{32,}|github_pat_[A-Za-z0-9_]{60,}|sk-[A-Za-z0-9_-]{32,}')
def headings(path):
    return {re.sub(r'[^\w -]','',x.lstrip('# ').strip().lower()).replace(' ','-')
            for x in path.read_text(encoding='utf-8-sig').splitlines() if x.startswith('#')}
for name in files:
    p=root/name
    if not p.is_file():
        issues.append((name,"missing file"));continue
    if p.name in {'.env','id_rsa','id_ed25519','credentials.json','model.pt'} or p.suffix in {'.pem','.pfx','.key'}:
        issues.append((name,"private file type"))
    if p.stat().st_size<8_000_000 and p.suffix not in {'.png','.pdf','.zip','.jpg','.mp4','.npz','.pth'}:
        if credentials.search(p.read_bytes()):issues.append((name,"possible credential"))
    if p.suffix=='.svg':
        svg=ET.parse(p).getroot()
        if any(x.tag.endswith('script') for x in svg.iter()):issues.append((name,"active content"))
    if p.suffix.lower()!='.md':continue
    doc=re.sub(r'^\x60\x60\x60.*?^\x60\x60\x60[^\n]*','',p.read_text(encoding='utf-8-sig'),flags=re.M|re.S)
    for link in re.findall(r'\]\(([^)\n]+)\)|(?:srcset|src|href)="([^"]+)"',doc):
        url=urlsplit((link[0] or link[1]).strip('<>'))
        if url.scheme or url.netloc:continue
        target=(p.parent/unquote(url.path)).resolve() if url.path else p
        checked+=1
        if not target.is_relative_to(root) or not target.exists():
            issues.append((name,link));continue
        if url.fragment and target.suffix=='.md' and unquote(url.fragment) not in headings(target):
            issues.append((name,"unknown anchor "+url.fragment))
print(f'Checked {len(files)} tracked paths and {checked} local links.')
if issues:raise SystemExit(str(issues))
