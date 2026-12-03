"""Static checks for paper/main.tex, paper/sections/*.tex and paper/references.bib (no LaTeX engine)."""
import re
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
tex_files = [root / "main.tex", root / "sections" / "findings_vs_literature.tex",
             root / "sections" / "appendix_figures.tex"]
bib_path = root / "references.bib"
problems = []


def strip_comments(s):
    # drop % comments (not \%)
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in s.splitlines())


# ---------- bib ----------
bib = bib_path.read_text()
entries = []  # (type, key, body, preceding_comment_line)
lines = bib.splitlines()
i = 0
pos_entries = [m for m in re.finditer(r"^@(\w+)\s*\{\s*([^,\s]+)\s*,", bib, re.M)]
for m in pos_entries:
    typ, key = m.group(1).lower(), m.group(2)
    # find matching brace
    start = bib.index("{", m.start())
    depth = 0
    for j in range(start, len(bib)):
        c = bib[j]
        if c == "{" and bib[j - 1] != "\\":
            depth += 1
        elif c == "}" and bib[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                break
    else:
        problems.append(f"bib: unbalanced braces in entry {key}")
        continue
    body = bib[start + 1 : j]
    # inner balance
    d = 0
    for c_i, c in enumerate(body):
        if c == "{" and (c_i == 0 or body[c_i - 1] != "\\"):
            d += 1
        elif c == "}" and (c_i == 0 or body[c_i - 1] != "\\"):
            d -= 1
        if d < 0:
            problems.append(f"bib: brace underflow in {key}")
            break
    if d != 0:
        problems.append(f"bib: inner braces unbalanced in {key}")
    prev = bib[: m.start()].rstrip("\n").splitlines()
    prev_line = prev[-1] if prev else ""
    entries.append((typ, key, body, prev_line))

keys = [e[1] for e in entries]
dups = [k for k, c in Counter(keys).items() if c > 1]
if dups:
    problems.append(f"bib: duplicate keys {dups}")

required = {
    "inproceedings": [["author"], ["title"], ["year"], ["booktitle"]],
    "article": [["author"], ["title"], ["year"], ["journal"]],
    "misc": [["author"], ["title"], ["year"], ["eprint", "howpublished", "url", "note"]],
}
for typ, key, body, prev in entries:
    fields = {f.lower() for f in re.findall(r"^\s*(\w+)\s*=", body, re.M)}
    if typ not in required:
        problems.append(f"bib: unexpected type @{typ} for {key}")
        continue
    for alts in required[typ]:
        if not any(a in fields for a in alts):
            problems.append(f"bib: {key} (@{typ}) missing {'/'.join(alts)}")
    if typ == "misc" and "eprint" in fields and "archiveprefix" not in fields:
        problems.append(f"bib: {key} has eprint without archivePrefix")
    if typ == "article" and not ({"volume", "pages"} <= fields) and "eprint" not in fields:
        print(f"note: article {key} lacks volume/pages (allowed if unknown)")
    # unescaped & or % inside field values
    for fm in re.finditer(r"=\s*\{(.*)\}\s*,?\s*$", body, re.M):
        v = fm.group(1)
        if re.search(r"(?<!\\)[&%#]", v) and "url" not in v:
            problems.append(f"bib: unescaped special char in {key}: {v[:60]}")
    if re.search(r"[^\x00-\x7f]", body):
        problems.append(f"bib: non-ASCII in {key}")
unverified = [k for t, k, b, p in entries if p.strip().startswith("% UNVERIFIED:")]
stray_unv = len(re.findall(r"^% UNVERIFIED:", bib, re.M)) - len(unverified)
if stray_unv:
    problems.append(f"bib: {stray_unv} UNVERIFIED lines not directly above an entry")

# ---------- tex ----------
all_cites = []
for p in tex_files:
    raw = p.read_text()
    s = strip_comments(raw)
    if re.search(r"[^\x00-\x7f]", raw):
        for n, line in enumerate(raw.splitlines(), 1):
            if re.search(r"[^\x00-\x7f]", line):
                problems.append(f"{p.name}:{n}: non-ASCII character")
    # braces
    d = 0
    for n, line in enumerate(s.splitlines(), 1):
        for c_i, c in enumerate(line):
            if c in "{}" and c_i > 0 and line[c_i - 1] == "\\":
                continue
            d += {"{": 1, "}": -1}.get(c, 0)
            if d < 0:
                problems.append(f"{p.name}:{n}: brace underflow")
                d = 0
    if d:
        problems.append(f"{p.name}: {d} unclosed braces")
    # environments
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", s):
        if m.group(1) == "begin":
            stack.append(m.group(2))
        else:
            if not stack or stack[-1] != m.group(2):
                problems.append(f"{p.name}: \\end{{{m.group(2)}}} mismatched (stack {stack})")
            else:
                stack.pop()
    if stack:
        problems.append(f"{p.name}: unclosed environments {stack}")
    # math balance: count unescaped $ per paragraph
    for k, para in enumerate(re.split(r"\n\s*\n", s)):
        n_d = len(re.findall(r"(?<!\\)\$", para))
        if n_d % 2:
            problems.append(f"{p.name}: odd number of $ in paragraph {k}: {para[:80]!r}")
    # unescaped specials in text (outside math and outside tabular for &)
    text_only = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", "", s, flags=re.S)
    in_tab = False
    for n, line in enumerate(text_only.splitlines(), 1):
        if re.search(r"\\begin\{tabular", line):
            in_tab = True
        if re.search(r"(?<!\\)#", line):
            problems.append(f"{p.name}:{n}: unescaped #")
        if re.search(r"(?<![\\])_", line) and not re.search(r"\\(label|ref|cite\w*|input|bibliography|usepackage|includegraphics(\[[^\]]*\])?|graphicspath)\{[^}]*_", line):
            problems.append(f"{p.name}:{n}: unescaped _ : {line.strip()[:80]}")
        if not in_tab and re.search(r"(?<!\\)&", line):
            problems.append(f"{p.name}:{n}: unescaped & outside tabular")
        if re.search(r"\\end\{tabular", line):
            in_tab = False
    # raw % in text was stripped as comment; detect "number%" patterns that likely meant percent
    for n, line in enumerate(raw.splitlines(), 1):
        if re.search(r"\d(?<!\\)%", line) and not line.lstrip().startswith("%"):
            problems.append(f"{p.name}:{n}: digit followed by unescaped % (likely meant \\%)")
    # labels/refs
    # labels are resolved across every checked file (the paper is split over several \input files)
    labels = {l for t in tex_files for l in re.findall(r"\\label\{([^}]+)\}", strip_comments(t.read_text()))}
    for r in re.findall(r"\\ref\{([^}]+)\}", s):
        if r not in labels:
            problems.append(f"{p.name}: \\ref{{{r}}} has no matching \\label")
    for m in re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", s):
        all_cites += [k.strip() for k in m.split(",") if k.strip()]

fig_dir = root.resolve().parent / "results/distractor_load_v1/analysis/figures"
for t in tex_files:
    for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", strip_comments(t.read_text())):
        if not (fig_dir / f).is_file():
            problems.append(f"{t.name}: figure file not found: {f}")

cited = set(all_cites)
missing = sorted(cited - set(keys))
uncited = sorted(set(keys) - cited)
if missing:
    problems.append(f"cited but not in bib: {missing}")
if uncited:
    problems.append(f"in bib but never cited: {uncited}")

# word count estimate of section text
sec = strip_comments((root / "sections" / "findings_vs_literature.tex").read_text())
words = len(re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[a-zA-Z]+", "", sec)))

print(f"citation commands' keys (with repeats): {len(all_cites)}; unique cited keys: {len(cited)}")
print(f"bib entries: {len(keys)}; UNVERIFIED-flagged: {len(unverified)} -> {unverified}")
print(f"approx. words in section (incl. tables): {words}")
print("PROBLEMS:" if problems else "No problems found.")
for pr in problems:
    print("  -", pr)
sys.exit(1 if problems else 0)
