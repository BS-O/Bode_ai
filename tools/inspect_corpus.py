import os, sys, hashlib, glob, collections
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

root = r"C:\Users\38495\Desktop\语料"
files = sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True))
files = [f for f in files if os.path.isfile(f)]
print(f"files: {len(files)}")

def read_any(p):
    raw = open(p, "rb").read()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8(replace)"

total_chars = 0
total_bytes = 0
hashes = collections.Counter()
encs = collections.Counter()
all_text = []
for p in files:
    raw = open(p, "rb").read()
    total_bytes += len(raw)
    text, enc = read_any(p)
    encs[enc] += 1
    total_chars += len(text)
    hashes[hashlib.md5(text.encode("utf-8")).hexdigest()] += 1
    all_text.append((p, text))
    print(f"{os.path.basename(p):10s} {len(raw)/1024:8.1f} KB  {len(text):8d} chars  enc={enc}  "
          f"lines={text.count(chr(10)):5d}  md5dup={hashes[hashlib.md5(text.encode('utf-8')).hexdigest()]}")
    print("   head:", text[:80].replace("\n", "\\n"))

print()
print(f"total bytes {total_bytes/1024:.1f} KB | total chars {total_chars} | unique docs {len(hashes)}")
print("encodings:", dict(encs))

# character class stats
joined = "\n".join(t for _, t in all_text)
cjk = sum(1 for c in joined if '\u4e00' <= c <= '\u9fff')
ascii_ = sum(1 for c in joined if ord(c) < 128)
other = len(joined) - cjk - ascii_
print(f"cjk {cjk} ({cjk/len(joined):.1%}) | ascii {ascii_} ({ascii_/len(joined):.1%}) | other {other}")

# line-level duplicates
lines = [l.strip() for l in joined.splitlines() if l.strip()]
lc = collections.Counter(lines)
dup_lines = sum(v - 1 for v in lc.values() if v > 1)
print(f"lines {len(lines)} | unique {len(lc)} | duplicate lines {dup_lines} ({dup_lines/max(1,len(lines)):.1%})")
print("top repeated lines:")
for l, c in lc.most_common(5):
    print(f"  {c:4d}x  {l[:60]}")
