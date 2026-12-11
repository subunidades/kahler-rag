"""Build docs/, my_eval.jsonl and my_pairs.jsonl from the Allen Mouse Brain ontology.
Run inside the Codespace (needs internet):  python make_atlas_docs.py
"""
import json, os, random, urllib.request
from collections import defaultdict
from pathlib import Path

URL = ("https://api.brain-map.org/api/v2/data/Structure/query.json"
       "?criteria=[graph_id$eq1]&num_rows=all")
N_EVAL, N_TRAIN = 300, 800
SEED = int(os.environ.get("SEED", "0"))

rows = json.load(urllib.request.urlopen(URL, timeout=60))["msg"]
by_id = {r["id"]: r for r in rows}
kids = defaultdict(list)
for r in rows:
    if r.get("parent_structure_id") in by_id:
        kids[r["parent_structure_id"]].append(r)

def fname(r):
    return f"structure_{r['id']}_{''.join(c if c.isalnum() else '-' for c in r['acronym'])}.txt"

def describe(r):
    path = [by_id[int(i)]["name"] for i in r["structure_id_path"].strip("/").split("/")
            if int(i) in by_id and int(i) != r["id"]]
    s = (f"{r['name']} ({r['acronym']}) is a structure in the Allen Mouse Brain Atlas "
         f"ontology, with structure ID {r['id']}, at depth {r['depth']} of the hierarchy.")
    parent = by_id.get(r.get("parent_structure_id"))
    if parent:
        s += f" Its parent structure is {parent['name']} ({parent['acronym']})."
        s += " Its ancestors, from the root down, are: " + "; ".join(path) + "."
    sub = kids.get(r["id"], [])
    if sub:
        s += " Its subdivisions are: " + "; ".join(f"{k['name']} ({k['acronym']})" for k in sub) + "."
    else:
        s += " It has no subdivisions."
    return s

docs = Path("docs")
docs.mkdir(exist_ok=True)
text = {}
for r in rows:
    text[r["id"]] = describe(r)
    (docs / fname(r)).write_text(text[r["id"]], encoding="utf-8")

pool = [r for r in rows if r.get("parent_structure_id") in by_id]
random.Random(SEED).shuffle(pool)
ev, tr = pool[:N_EVAL], pool[N_EVAL:N_EVAL + N_TRAIN]   # disjoint structures

eval_q = [lambda r: f"What is the parent structure of {r['name']}?",
          lambda r: f"Which brain region has the acronym {r['acronym']}?",
          lambda r: f"List the subdivisions of the {r['name']}."]
train_q = [lambda r: f"Tell me about {r['name']}.",
           lambda r: f"Where does {r['acronym']} sit in the brain hierarchy?",
           lambda r: f"What is the structure ID of {r['name']}?"]

with open("my_eval.jsonl", "w") as f:
    for i, r in enumerate(ev):
        f.write(json.dumps({"question": eval_q[i % 3](r), "source": fname(r)}) + "\n")
with open("my_pairs.jsonl", "w") as f:
    for i, r in enumerate(tr):
        f.write(json.dumps({"question": train_q[i % 3](r), "passage": text[r["id"]]}) + "\n")

print(f"{len(rows)} structure files in docs/, {len(ev)} eval questions, {len(tr)} training pairs")
