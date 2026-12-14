"""Verify pilot documentation changes by reconstructing both byte streams in memory.

Run python -B pilot/verify_provenance.py from either tree. Neither script is
executed, and the numerical response archive and historical hashes are read-only.
"""
import sys
import ast
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import tokenize
HERE = Path(__file__).resolve().parent
REPORT = HERE / "pilot_reconciliation_report.json"
PILOTS = ("pilot/mt2d_pair.py", "pilot/tm_fv.py")
SUMMARY = "data/tipper_summary.json"
RESPONSES = "data/tipper_responses.npz"
PATCH = "pilot_comments_diff.patch"
HUNK = re.compile(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@\n")
DOC_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def analyse(data):
    # Keep every executable string (including non-leading string expressions).
    source = data.decode("utf-8").replace("\r\n", "\n")
    tree = ast.parse(source)
    raw = ast.dump(tree, include_attributes=False)
    docs = {}
    for node in ast.walk(tree):
        if isinstance(node, DOC_OWNERS) and ast.get_docstring(node, clean=False) is not None:
            item = node.body.pop(0)
            docs[(item.lineno, item.col_offset)] = item.value.value
    executable = ast.dump(tree, include_attributes=False)
    comments, tokens = {}, []
    for tok in tokenize.generate_tokens(StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            comments[tok.start] = tok.string
        elif tok.type == tokenize.STRING and tok.start in docs:
            tokens.append((tok.type, "<docstring>"))
        else:
            tokens.append((tok.type, tok.string))
    return raw, executable, docs, comments, tokens


def compare(name, original, public):
    raw_a, exe_a, docs_a, com_a, tok_a = analyse(original)
    raw_b, exe_b, docs_b, com_b, tok_b = analyse(public)
    require(exe_a == exe_b, f"{name}: executable AST changed")
    require(tok_a == tok_b, f"{name}: non-documentation token changed")
    require(docs_a.keys() == docs_b.keys(), f"{name}: docstring sites changed")
    require(com_a.keys() == com_b.keys(), f"{name}: comment sites changed")
    return {
        "generating_sha256": digest(original), "distributed_sha256": digest(public),
        "generating_bytes": len(original), "distributed_bytes": len(public),
        "generating_crlf_lines": original.count(b"\r\n"),
        "distributed_crlf_lines": public.count(b"\r\n"),
        "raw_ast_equal": raw_a == raw_b,
        "generating_raw_ast_sha256": digest(raw_a.encode()),
        "distributed_raw_ast_sha256": digest(raw_b.encode()),
        "executable_ast_equal": True, "executable_ast_sha256": digest(exe_a.encode()),
        "executable_tokens_equal": True,
        "changed_docstrings": sum(docs_a[p] != docs_b[p] for p in docs_a),
        "changed_comments": sum(com_a[p] != com_b[p] for p in com_a),
    }



def replay(name, data, patch, reverse=False):
    """Strict, no-fuzz replay of this bundle's unified hunks; never write a path."""
    header = f"--- a/{name}\n+++ b/{name}\n"
    require(patch.count(header) == 1, f"{name}: missing or duplicate patch section")
    part = patch.split(header, 1)[1].split("--- a/pilot/", 1)[0]
    lines = data.decode("utf-8").splitlines(True)
    out, pos = [], 0
    chunks = HUNK.split(part)
    require(chunks[0] == "" and len(chunks) > 1, f"{name}: invalid diff")
    for i in range(1, len(chunks), 5):
        a, n, b, m = map(int, chunks[i:i + 4])
        if reverse:
            a, n, b, m = b, m, a, n
        hunk = chunks[i + 4].splitlines(True)
        require(all(line[:1] in (" ", "+", "-") for line in hunk), "invalid hunk")
        old = [line[1:] for line in hunk if line[0] != ("-" if reverse else "+")]
        new = [line[1:] for line in hunk if line[0] != ("+" if reverse else "-")]
        start = a - 1
        require(len(old) == n and len(new) == m and start >= pos and
                lines[start:start + n] == old, f"{name}: hunk mismatch at {a}")
        out.extend(lines[pos:start])
        require(len(out) == b - 1, f"{name}: incorrect destination offset")
        out.extend(new)
        pos = start + n
    return "".join(out + lines[pos:]).encode("utf-8")


def embedded_manifest(blob):
    import numpy as np
    with np.load(BytesIO(blob), allow_pickle=False) as z:
        return json.loads(z["input_sha256"].item())


def checked_patch(report):
    patch = report["patch"]
    data = patch["unified_diff"].encode("utf-8")
    require(len(data) == patch["bytes"] and digest(data) == patch["sha256"],
            "patch checksum failed")
    return data


def verify():
    root = HERE.parent
    report = json.loads(REPORT.read_bytes())
    payload = checked_patch(report)
    require((HERE / PATCH).read_bytes() == payload, "standalone patch differs")
    patch = payload.decode("utf-8")
    prov = json.loads((root / SUMMARY).read_bytes())["provenance"]
    original = prov["input_sha256"]
    public = report["stage_b"]["provenance_additions"]["distributed_input_sha256"]
    require(original == report["generating_input_sha256"], "historical input hashes changed")
    require(original.keys() == public.keys() and
            {k for k in original if public[k] != original[k]} == set(PILOTS),
            "unexpected translation set")
    current = {k: digest((root / k).read_bytes()) for k in original}
    require(current == original or current == public, "unrecognised or mixed input files")
    distributed = current == public
    if distributed:
        require(prov["distributed_input_sha256"] == public, "public manifest mismatch")
        links = prov["pilot_reconciliation"]
        require((root / links["patch"]).read_bytes() == payload and
                links["patch_sha256"] == digest(payload) and
                (root / links["report"]).read_bytes() == REPORT.read_bytes(),
                "provenance links differ")
    blob = (root / RESPONSES).read_bytes()
    require(digest(blob) == report["responses_sha256"] == prov["sha256"][Path(RESPONSES).name],
            "numerical archive changed")
    manifest = embedded_manifest(blob)
    require(manifest.items() <= original.items(), "NPZ generating hashes changed")
    for name in PILOTS:
        data = (root / name).read_bytes()
        before = replay(name, data, patch, reverse=True) if distributed else data
        after = replay(name, before, patch)
        require(digest(before) == original[name] == manifest[name] and
                digest(after) == public[name], f"{name}: reconstruction failed")
        require(replay(name, after, patch, reverse=True) == before, "reverse replay failed")
        result = compare(name, before, after)
        record = report["pilots"][name]
        for key in ("generating_sha256", "distributed_sha256", "executable_ast_equal",
                    "executable_tokens_equal", "raw_ast_equal", "changed_docstrings",
                    "changed_comments"):
            require(result[key] == record[key], f"{name}: inconsistent {key}")
        # ast.dump includes version-dependent fields; equality above is local.
        if report["python"] == sys.version.split()[0]:
            require(result == record, f"{name}: AST fingerprint mismatch")

    print("PASS: 17 input hashes, NPZ manifest, reversible pilot bytes, executable ASTs and tokens")


if __name__ == "__main__":
    verify()
