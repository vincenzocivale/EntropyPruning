"""Verify CAMELYON16/17 annotations + labels (stdlib only). Usage: python3 -I verify_labels.py <c16_raw> <c17_raw>"""
import csv, collections, glob, os, re, sys
import xml.etree.ElementTree as ET

c16, c17 = sys.argv[1], sys.argv[2]

def xml_summary(d, tag):
    files = sorted(glob.glob(os.path.join(d, "annotations", "*.xml")))
    groups, bad, nann, npts = collections.Counter(), [], 0, 0
    per_prefix = collections.Counter()
    for f in files:
        per_prefix[re.sub(r"_\d+.*", "", os.path.basename(f))] += 1
        try:
            root = ET.parse(f).getroot()
        except ET.ParseError as e:
            bad.append((f, str(e))); continue
        for a in root.iter("Annotation"):
            nann += 1
            groups[a.get("PartOfGroup")] += 1
            npts += sum(1 for _ in a.iter("Coordinate"))
    print(f"[{tag}] XML files: {len(files)} by prefix {dict(per_prefix)}; parse errors: {len(bad)}")
    print(f"[{tag}] polygons: {nann}, vertices: {npts}, PartOfGroup counts: {dict(groups)}")
    for b in bad[:5]: print("   PARSE ERROR", b)
    return {os.path.splitext(os.path.basename(f))[0] for f in files}

def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as fh:
        sample = fh.read(4096); fh.seek(0)
        has_header = csv.Sniffer().has_header(sample)
        rows = list(csv.reader(fh))
    return rows, has_header

print("=== CAMELYON16")
ann16 = xml_summary(c16, "C16")
imgs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(c16, "images", "*.tif")))
ref, hh = read_csv(os.path.join(c16, "evaluation", "reference.csv"))
print(f"[C16] reference.csv header={ref[0]}")
hdr = ref[0]; body = ref[1:]
idx = {h: i for i, h in enumerate(hdr)}
def split_of(n): return re.sub(r"_\d+.*", "", n)
print(f"[C16] reference rows={len(body)} unique images={len({r[0] for r in body})}; images on disk={len(imgs)}")
ct = collections.Counter((split_of(r[0]), r[idx['type']], r[idx['class']]) for r in body)
for k in sorted(ct): print(f"[C16]   split={k[0]:7s} type={k[1]:7s} class={k[2]:9s} n={ct[k]}")
print(f"[C16] type x center: {dict(sorted(collections.Counter((r[idx['type']], r[idx['center']]) for r in body).items()))}")
tum = {r[0][:-4] for r in body if r[idx['type']].lower() == 'tumor'}
print(f"[C16] totals: tumor={len(tum)} normal={len(body)-len(tum)}")
print(f"[C16] tumour slides with XML: {len(tum & ann16)}/{len(tum)}; XML without tumour label: {sorted(ann16 - tum)}; tumour w/o XML: {sorted(tum - ann16)}")
print("=== CAMELYON17")
ann17 = xml_summary(c17, "C17")
st, hh = read_csv(os.path.join(c17, "stages.csv"))
print(f"[C17] stages.csv rows={len(st)} header={st[0]}")
body = st[1:] if hh else st
pats = [r for r in body if r[0].endswith(".zip")]
slides = [r for r in body if r[0].endswith(".tif")]
def pid(name): return int(re.search(r"patient_(\d+)", name).group(1))
for name, rows in (("patients", pats), ("slides", slides)):
    tr = [r for r in rows if pid(r[0]) < 100]; te = [r for r in rows if pid(r[0]) >= 100]
    print(f"[C17] {name}: total={len(rows)} train(patient<100)={len(tr)} test={len(te)}")
    for split, rr in (("train", tr), ("test", te)):
        print(f"[C17]   {split} label counts: {dict(sorted(collections.Counter(r[1] for r in rr).items()))}")
cols = st[0]
if len(cols) > 2: print(f"[C17] extra columns: {cols[2:]} e.g. {body[:2]}")
ann_lab = collections.Counter(dict((r[0][:-4], r[1]) for r in slides).get(a, "?") for a in ann17)
print(f"[C17] annotated slides' labels: {dict(ann_lab)}; centers: {dict(collections.Counter((pid(a)%100)//20 for a in ann17))}")
