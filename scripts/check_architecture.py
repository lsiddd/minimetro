#!/usr/bin/env python3
"""Check Rust module boundaries without compiling or requiring third-party packages."""
from pathlib import Path
import re
import sys


def split_members(tree):
    depth = 0
    start = 0
    for index, char in enumerate(tree):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif char == "," and depth == 0:
            yield tree[start:index].strip()
            start = index + 1
    yield tree[start:].strip()


def expand_import(tree, prefix=""):
    if "{" not in tree:
        yield prefix + tree
        return
    start = tree.index("{")
    head = prefix + tree[:start]
    for member in split_members(tree[start + 1:tree.rindex("}")]):
        if member:
            yield from expand_import(member, head)


def violations(root):
    rules = {
        "game": {"application", "presentation", "platform"},
        "application": {"presentation", "platform"},
        "platform": {"presentation"},
    }
    for layer, forbidden in rules.items():
        for path in sorted((root / "src" / layer).rglob("*.rs")):
            if path.stem.endswith("tests") or path.name == "composition.rs":
                continue
            # Test fixtures may intentionally assemble more than one layer.
            source = path.read_text().split("#[cfg(test)]", 1)[0]
            source = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
            references = re.findall(r"\bcrate\s*::\s*(\w+)", source)
            for tree in re.findall(r"\buse\s+(crate\s*::[^;]+);", source):
                for reference in expand_import(tree):
                    parts = re.split(r"\s*::\s*", reference)
                    if len(parts) > 1:
                        references.append(parts[1])
            for dependency in sorted(set(references) & forbidden):
                yield f"{path.relative_to(root)}: {layer} must not depend on {dependency}"


def main():
    root = Path(__file__).resolve().parents[1]
    errors = list(violations(root))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("Architecture boundaries OK: game, application, presentation and platform")
    return 0


if __name__ == "__main__":
    sys.exit(main())
