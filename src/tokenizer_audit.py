"""Compare serialized tokenizer fields of two GGUFs with the pinned engine's gguf-py."""
import hashlib
import json
import sys
from pathlib import Path

from gguf import GGUFReader


def inspect(path):
    reader=GGUFReader(path)
    fields={}
    for key,f in reader.fields.items():
        if not key.startswith("tokenizer.ggml."):
            continue
        h=hashlib.sha256()
        # GGUF field parts include all data, types and boundaries in serialization order.
        for part in f.parts:
            h.update(memoryview(part))
        fields[key]=h.hexdigest()
    return fields


if __name__=="__main__":
    a,b=(inspect(path) for path in sys.argv[1:3])
    fields={k:{"target":a.get(k),"draft":b.get(k)} for k in sorted(set(a)|set(b))}
    Path(sys.argv[3]).write_text(json.dumps({"all_equal":a==b, "fields":fields},indent=2)+"\n")
