#!/usr/bin/env python3
from __future__ import annotations
import json, re, sys
from pathlib import Path
import os as _os
RAW = Path(_os.environ.get("FIRECRAWL_EXPAND_ROOT", "/tmp/firecrawl-expand")) / "raw"

def clean(t):
    t = re.sub(r'!\[[^\]]*\]\([^)]*\)',' ',t)
    t = re.sub(r'\[([^\]]+)\]\([^)]*\)',r'\1',t)
    t = t.replace('`','').replace('**','')
    t = re.sub(r'<[^>]+>',' ',t)
    t = re.sub(r'^\s{0,3}#{1,6}\s*','',t,flags=re.M)
    return re.sub(r'\s+',' ',t).strip()

terms = {
 'aws-update': ['While the first access key', 'deactivate and then replace'],
 'aws-manage': ['Regularly review, update, and delete', 'must delete the access key and create a new one'],
 'aws-admin-managed': ['After an access key has been deactivated', 'IAM administrators can create, activate, deactivate'],
 'gh-pat-manage': ['You should delete a personal access token', 'Click Generate new token', 'revocation request'],
 'gh-pat-expiry': ['You can also revoke all your credentials', 'You can revoke your authorization', 'automatically revoked'],
 'gh-pat-org-revoke': ['To revoke access by the token', 'Click Revoke'],
 'stripe-keys': ['Rotating an API key', 'schedule an API key to rotate'],
 'stripe-best-practices': ['Rotate secret API keys periodically', 'rotating your Stripe API keys'],
 'slack-rotation': ['immediately revoke an access token', 'auth.revoke', 'expires every 12 hours'],
 'slack-auth-revoke': ['This method revokes an access token', 'Revokes a token'],
 'postgres-alterrole': ["Change a role's password", 'PASSWORD NULL'],
 'mysql-alter-user': ['IDENTIFIED BY', 'change the password', 'ALTER USER'],
 'mysql-password-management': ['Password expiration', 'PASSWORD EXPIRE', 'Dual passwords', 'expired'],
 'pk-github-review': ['delete unauthorized', 'delete it immediately'],
 'pk-openssh-man': ['Key Revocation Lists', 'Generate a KRL file', 'revokes every key'],
 'pk-aws-transfer': ['recommend the best practice of rotating', 'There are two methods', 'DeleteSshPublicKey'],
 'pk-google-iam': ['Key rotation is the process', 'To rotate service account keys', 'rotate it immediately'],
}
for slug, needles in terms.items():
    d=json.load(open(RAW/f'{slug}.json'))
    flat=clean(d.get('markdown',''))
    print('\n'+'='*110)
    print(slug, '|', d['title'])
    for needle in needles:
        idx=flat.lower().find(needle.lower())
        if idx<0:
            print(f'  MISSING: {needle}')
            continue
        print(f'  >> {needle}')
        print('     ...'+flat[max(0,idx-300):idx+500]+'...')
