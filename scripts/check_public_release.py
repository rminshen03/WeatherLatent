"""Check release files, without embedding confidential identities in the checker."""
import json
import os
from pathlib import Path
import re
import subprocess


def main():
    root=Path.cwd()
    tracked=subprocess.run(['git','ls-files','-z'],capture_output=True,text=True)
    if tracked.returncode==0 and tracked.stdout:
        files=[root/n for n in tracked.stdout.split('\0') if n]
    else:files=[p for p in root.rglob('*') if p.is_file() and not any(x in p.parts for x in ['.git','.local','__pycache__'])]
    deny_path=os.environ.get('WEATHERLATENT_RELEASE_DENYLIST')
    deny=json.loads(Path(deny_path).read_text()) if deny_path else []
    failures=[]
    secret=[r'gh[pousr]_[A-Za-z0-9_]{20,}',r'github_pat_[A-Za-z0-9_]{20,}',r'-----BEGIN [A-Z ]*PRIVATE KEY-----']
    for p in files:
        name=str(p.relative_to(root))
        if any(v in p.parts for v in ['.local','__pycache__']):failures.append((name,'private artifact tracked'));continue
        if p.suffix.lower() in ['.npz','.npy','.pt','.pth','.ckpt','.zip','.gz','.log']:failures.append((name,'nonpublic artifact tracked'));continue
        value=p.read_text(errors='replace')
        if any(re.search(pattern,value) for pattern in secret):failures.append((name,'credential candidate'))
        if any(term.casefold() in (name+'\n'+value).casefold() for term in deny):failures.append((name,'restricted local denylist match'))
    for p in files:
        name=str(p.relative_to(root))
        if name.startswith('reports/') or p.name.startswith('RESULTS'):
            failures.append((name,'result artifacts are excluded from the code-only release'))
    if failures:raise SystemExit('Release check failed: '+repr(failures))
    print('Public release checks passed. A private denylist may be supplied via WEATHERLATENT_RELEASE_DENYLIST.')


if __name__=='__main__':main()
