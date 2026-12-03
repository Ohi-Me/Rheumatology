"""Inspect W600/H1200 metadata and the two W600 BE label versions, to find any within-dataset re-reading."""
import json, collections, zipfile, re, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)


def xlsx_rows(f, nmax=10):
    """Minimal xlsx reader (no openpyxl in the shared env): shared strings + first sheet rows."""
    z = zipfile.ZipFile(f); ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        ss = [re.sub("<[^>]+>", "", s) for s in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode("utf-8"), re.S)]
    for sh in sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet")):
        rows = re.findall(r"<row[^>]*>(.*?)</row>", z.read(sh).decode("utf-8"), re.S)
        print("\n==", f, sh, "rows", len(rows))
        for r in rows[:nmax]:
            out = []
            for t, v in re.findall(r'<c[^>]*?(?:t="(\w+)")?[^>]*>(?:<f>.*?</f>)?<v>(.*?)</v>', r):
                out.append(ss[int(v)] if t == "s" else v)
            print(" | ".join(out))


for f in ("data/W600/Metadata.xlsx", "data/H1200/Metadata.xlsx"):
    try: xlsx_rows(f)
    except Exception as e: print("metadata unreadable", f, e)


def leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items(): yield from leaves(v, f"{p}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from leaves(v, f"{p}[{i}]")
    else: yield p, x


g = json.load(open("data/W600/SvdHBEScoreClassification/JointBE_SvdH_GT.json"))
o = json.load(open("data/W600/SvdHBEScoreClassification/JointBE_SvdH_GT_Ori.json"))
for nm, d in (("GT", g), ("Ori", o)):
    print(f"\n{nm} type {type(d).__name__} len {len(d)}", "keys" if isinstance(d, dict) else "", list(d)[:5] if isinstance(d, dict) else "")
    print(nm, "sample", json.dumps(d[list(d)[0]] if isinstance(d, dict) else d[:2])[:900])
G, O = dict(leaves(g)), dict(leaves(o))
common = set(G) & set(O); num = [k for k in common if isinstance(G[k], (int, float)) and isinstance(O[k], (int, float)) and not isinstance(G[k], bool)]
chg = [k for k in num if G[k] != O[k]]
print(f"\nleaf paths GT {len(G)} Ori {len(O)} common {len(common)} numeric {len(num)} differing {len(chg)}")
pat = collections.Counter(re.sub(r"\[\d+\]", "[]", re.sub(r"/[^/\[]*\d[^/\[]*", "/<id>", k)) for k in chg)
print("differing path patterns", pat.most_common(10))
print("Ori->GT value transitions", collections.Counter((O[k], G[k]) for k in chg).most_common(30))
print("examples", [(k, O[k], G[k]) for k in chg[:8]])
print("INSPECT_OK")
# ---- aligned by identifier (list index can shift when one entry is missing)
gi = {r["identifier"]: r for r in g}; oi = {r["identifier"]: r for r in o}
print("\nonly in GT", sorted(set(gi) - set(oi))[:10], "only in Ori", sorted(set(oi) - set(gi))[:10])
n = 0; tr = collections.Counter()
for k in set(gi) & set(oi):
    for j, v in gi[k]["joints"].items():
        w = oi[k]["joints"].get(j)
        if isinstance(v, (int, float)) and isinstance(w, (int, float)): n += 1; tr[(w, v)] += 1 if w != v else 0
print("ALIGNED joints compared", n, "differing", sum(tr.values()), dict(+tr))
st = collections.Counter(r["patient_id"] for r in g); print("W600 hands per patient", collections.Counter(st.values()))
print("W600 studies per patient", collections.Counter(collections.Counter(p for p, s in {(r["patient_id"], r["study_id"]) for r in g}).values()))
print("ALIGNED_OK")
