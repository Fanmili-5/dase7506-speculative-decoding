"""Fetch the two pinned public test splits and verify their bytes."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request
from extension import SOURCES


FILES = {
    "humanevalfix": ("bigcode-project/octopack", "e17a8f6470264286bc6a52eb8263582083bf3bf6",
                     "evaluation/create/humaneval-x/data/python/data/humanevalpack.jsonl",
                     "1fabd2633a633804864444ed1b3193755f49f9f4"),
    "gsm8k": ("openai/grade-school-math", "3101c7d5072418e28b9008a6636bde82a006892c",
              "grade_school_math/data/test.jsonl", "e4c2ff4942b9a78bd74f04141224c11e28d12dc9"),
}


def get(url):
    req=urllib.request.Request(url,headers={"User-Agent":"DASE7506-reproduction"})
    with urllib.request.urlopen(req,timeout=60) as response:
        return response.read()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    args=p.parse_args()
    args.directory.mkdir(parents=True,exist_ok=True)
    for name,(repo,commit,path,blob) in FILES.items():
        dest=args.directory/(name+".jsonl")
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==SOURCES[name]:
            continue
        try:
            data=get(f"https://raw.githubusercontent.com/{repo}/{commit}/{path}")
        except (OSError,urllib.error.URLError):
            data=base64.b64decode(json.loads(get(f"https://api.github.com/repos/{repo}/git/blobs/{blob}"))["content"])
        if hashlib.sha256(data).hexdigest()!=SOURCES[name]:
            raise ValueError(f"Checksum mismatch for {name}")
        dest.write_bytes(data)
        print(name,len(data),"bytes verified")
