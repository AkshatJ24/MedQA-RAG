"""
Prepend the Hugging Face Space front-matter to README.md.

Run by .github/workflows/sync-to-hf.yml just before pushing to the Space, so
that GitHub's README.md stays free of the YAML block (which GitHub renders as
a table) while the Space still gets the configuration it requires.

Idempotent: running it twice does not stack two headers. Run it with --check
to verify the result without writing anything.

    python .hf/apply_header.py           # rewrite README.md in place
    python .hf/apply_header.py --check   # verify only, exit 1 on a problem
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
HEADER_FILE = ROOT / ".hf" / "space-header.yml"
README = ROOT / "README.md"
MARKER = "--- BEGIN FRONT MATTER ---"
FENCE = "---"

# Keys the Space will not boot without.
REQUIRED = ("title", "sdk")


def read_front_matter() -> str:
    """The literal YAML to place between the --- fences."""
    text = HEADER_FILE.read_text(encoding="utf-8")
    if MARKER not in text:
        sys.exit(f"{HEADER_FILE.name}: missing the {MARKER!r} line.")
    body = text.split(MARKER, 1)[1].strip("\n")
    if not body.strip():
        sys.exit(f"{HEADER_FILE.name}: no front matter after the marker.")
    missing = [k for k in REQUIRED if not any(
        line.startswith(f"{k}:") for line in body.splitlines())]
    if missing:
        sys.exit(f"{HEADER_FILE.name}: front matter is missing {missing}.")
    return body


def strip_front_matter(readme: str) -> str:
    """Remove a leading --- ... --- block, so this can run more than once."""
    if not readme.startswith(FENCE):
        return readme
    lines = readme.split("\n")
    for i in range(1, len(lines)):
        if lines[i].strip() == FENCE:
            return "\n".join(lines[i + 1:]).lstrip("\n")
    # An opening fence with no closing one: leave the file alone rather than
    # silently eating it.
    sys.exit("README.md opens with '---' but never closes it — refusing to guess.")


def build() -> str:
    body = strip_front_matter(README.read_text(encoding="utf-8"))
    return f"{FENCE}\n{read_front_matter()}\n{FENCE}\n\n{body}"


def split_leading_block(text: str) -> tuple[list[str], str]:
    """
    Return (front-matter lines, body) for a document that opens with a fence.

    Line-based on purpose. The README body contains '---' horizontal rules, so
    anything that searches for the next '\\n---\\n' in the whole string finds a
    rule rather than the closing fence.
    """
    lines = text.split("\n")
    if not lines or lines[0].strip() != FENCE:
        sys.exit("FAIL: result does not open with a front-matter fence.")
    for i in range(1, len(lines)):
        if lines[i].strip() == FENCE:
            return lines[1:i], "\n".join(lines[i + 1:])
    sys.exit("FAIL: front matter is never closed.")


def main() -> None:
    check = "--check" in sys.argv
    result = build()

    if check:
        front, body = split_leading_block(result)
        keys = [ln.split(":", 1)[0].strip() for ln in front if ":" in ln]

        for required in REQUIRED:
            if required not in keys:
                sys.exit(f"FAIL: front matter has no '{required}' key — got {keys}.")
        if body.lstrip().startswith(FENCE):
            sys.exit("FAIL: a second front-matter block follows the first.")
        if not body.strip():
            sys.exit("FAIL: nothing left after the front matter.")

        print(f"OK: one front-matter block, {len(front)} lines")
        print(f"    keys: {', '.join(keys)}")
        print(f"    body starts: {body.lstrip().splitlines()[0][:60]!r}")
        return

    README.write_text(result, encoding="utf-8")
    print(f"Injected Space front matter into {README.name}.")


if __name__ == "__main__":
    main()
