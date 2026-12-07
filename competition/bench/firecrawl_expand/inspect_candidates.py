#!/usr/bin/env python3
from __future__ import annotations
import json, re
from pathlib import Path
import os as _os
ROOT = Path(_os.environ.get("FIRECRAWL_EXPAND_ROOT", "/tmp/firecrawl-expand"))
RAW = ROOT/'raw'

def clean(t):
    t = re.sub(r'!\[[^\]]*\]\([^)]*\)',' ',t)
    t = re.sub(r'\[([^\]]+)\]\([^)]*\)',r'\1',t)
    t = t.replace('`','').replace('**','')
    t = re.sub(r'<[^>]+>',' ',t)
    t = re.sub(r'^\s{0,3}#{1,6}\s*','',t,flags=re.M)
    return re.sub(r'\s+',' ',t).strip()

def sents(md):
    out=[]; heading=''
    for line in md.splitlines():
        s=line.strip()
        if not s: continue
        if s.startswith('#'):
            heading=clean(s.lstrip('#').strip()); continue
        if s.startswith('|') or len(s)<20: continue
        txt=clean(s)
        for part in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9`])',txt):
            part=part.strip()
            if 20<=len(part)<=700: out.append((heading,part))
    return out

for p in sorted(RAW.glob('*.json')):
    d=json.load(open(p))
    print('\n'+'='*100)
    print(d['slug'],'|',d['kind'],'|',d['title'],'|',d['final_url'])
    cands=sents(d.get('markdown',''))
    keep=[]
    for h,s in cands:
        low=s.lower()
        if any(k in low for k in ('rotat','revok','deactivat','delete','delet','replace','regenerat','change','compromis','expire','password','alter user','alter role','key revocation','krl')):
            keep.append((h,s))
    seen=set(); n=0
    for h,s in keep:
        key=s[:120]
        if key in seen: continue
        seen.add(key)
        print(f'  [{h[:55]}] {s[:300]}')
        n+=1
        if n>=14: break
