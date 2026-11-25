#!/usr/bin/env python3
"""Check Rust module boundaries without compiling or requiring third-party packages."""
from pathlib import Path
import re
import sys


def code_tokens(source):
    """Lex only the Rust tokens needed here, ignoring comments and literals."""
    literal = re.compile(r'''
        (?:b|c)?"(?:\\[\s\S]|[^"\\])*"
        | b?'(?:\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\r\n])'
    ''', re.X)
    raw = re.compile(r'(?:br|cr|r)(\#*)"')
    token = re.compile(r'r\#[A-Za-z_]\w*|[A-Za-z_]\w*|::|\S')
    position = 0
    while position < len(source):
        if source[position].isspace():
            position += 1
        elif source.startswith("//", position):
            end = source.find("\n", position)
            position = len(source) if end == -1 else end + 1
        elif source.startswith("/*", position):
            depth = 1
            position += 2
            while depth:
                boundary = re.search(r"/\*|\*/", source[position:])
                if boundary is None:
                    raise ValueError("unterminated block comment")
                depth += 1 if boundary[0] == "/*" else -1
                position += boundary.end()
        elif match := raw.match(source, position):
            closing = '"' + match[1]
            end = source.find(closing, match.end())
            if end == -1:
                raise ValueError("unterminated raw string")
            position = end + len(closing)
            # A placeholder keeps a literal from joining two unrelated tokens.
            yield "LITERAL"
        elif match := literal.match(source, position):
            position = match.end()
            yield "LITERAL"
        else:
            match = token.match(source, position)
            yield match[0]
            position = match.end()


def skip_group(tokens, start):
    """Skip a balanced delimiter group; literals/comments have already been removed."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = [pairs[tokens[start]]]
    index = start + 1
    while index < len(tokens):
        token = tokens[index]
        if token in pairs:
            stack.append(pairs[token])
        elif token in pairs.values():
            if token != stack.pop():
                raise ValueError("unbalanced Rust delimiters")
            if not stack:
                return index + 1
        index += 1
    raise ValueError("unterminated Rust delimiter group")


def production_source(source):
    """Remove only items explicitly guarded by #[cfg(test)], keeping later code."""
    tokens = list(code_tokens(source))
    attribute = ["#", "[", "cfg", "(", "test", ")", "]"]
    production = []
    index = 0
    while index < len(tokens):
        if tokens[index:index + len(attribute)] != attribute:
            production.append(tokens[index])
            index += 1
            continue
        index += len(attribute)
        while index < len(tokens):
            token = tokens[index]
            if token == ";":
                index += 1
                break
            if token in {"(", "[", "{"}:
                index = skip_group(tokens, index)
                if token == "{":
                    break
            else:
                index += 1
    return " ".join(production)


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


def rust_references(source, module):
    """Resolve rooted paths and imported module aliases in the production tokens."""
    aliases = {}

    def resolve(path):
        parts = re.split(r"\s*::\s*", path.strip())
        first, rest = parts[0], parts[1:]
        if first == "crate":
            return tuple(rest)
        if first in ("self", "super"):
            base = module if first == "self" else module[:-1]
            while rest and rest[0] == "super":
                base, rest = base[:-1], rest[1:]
            return (*base, *rest)
        if first in aliases:
            return (*aliases[first], *rest)
        return ()

    for tree in re.findall(r"\buse\s+([^;]+);", source):
        for reference in expand_import(tree):
            path, _, alias = reference.strip().partition(" as ")
            target = resolve(path)
            if target[-1:] == ("self",):
                target = target[:-1]
            if target and target[-1] != "*":
                aliases[alias or target[-1]] = target
            if target:
                yield target
    for path in re.findall(r"\b\w+(?:\s*::\s*\w+)+", source):
        if target := resolve(path):
            yield target


# These modules own file operations and route rules used by their callers.
FORBIDDEN_SIBLINGS = {
    ("platform", "persistence"): {"preferences"},
    ("platform", "preferences"): {"persistence"},
    ("platform", "local_files"): {"persistence", "preferences"},
    ("game", "network"): {"commands"},
    ("game", "terrain"): {"commands"},
}


def violations(root):
    rules = {
        "game": {"application", "presentation", "platform"},
        "application": {"presentation", "platform"},
        "platform": {"presentation"},
    }
    for layer, forbidden in rules.items():
        directories = [root / "src" / layer]
        if layer == "game":
            directories.append(root / "crates/metro-core/src/game")
        elif layer == "application":
            directories.append(root / "crates/metro-sim/src/application")
        for directory in directories:
            for path in sorted(directory.rglob("*.rs")):
                if path.stem.endswith("tests") or path == root / "src/application/composition.rs":
                    continue
                module = path.relative_to(directory.parent).with_suffix("").parts
                if module[-1] == "mod":
                    module = module[:-1]
                references = set(rust_references(production_source(path.read_text()), module))
                for dependency in sorted({ref[0] for ref in references} & forbidden):
                    yield f"{path.relative_to(root)}: {layer} must not depend on {dependency}"
                siblings = {ref[1] for ref in references if len(ref) >= 2 and ref[0] == layer}
                for dependency in sorted(siblings & FORBIDDEN_SIBLINGS.get(module[:2], set())):
                    yield f"{path.relative_to(root)}: {module[1]} must not depend on {dependency}"


def python_violations(root):
    import ast
    package = root / "python/minimetro_agent"
    allowed = {
        "contracts": set(), "engine": {"contracts"},
        "features": {"contracts", "engine"},
        "artifacts": {"contracts", "engine"},
        "policy": {"contracts", "features", "engine", "artifacts"},
        "learning": {"contracts", "features", "engine", "policy"},
    }
    for path in package.rglob("*.py"):
        area = path.relative_to(package).parts[0].removesuffix(".py")
        if area not in allowed:
            continue
        package_parts = ["minimetro_agent", *path.relative_to(package).parts[:-1]]
        for node in ast.walk(ast.parse(path.read_text())):
            targets = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = package_parts[:len(package_parts) - node.level + 1] if node.level else []
                if node.module:
                    base += node.module.split(".")
                targets = [".".join([*base, alias.name]) for alias in node.names]
            for target in targets:
                if not target.startswith("minimetro_agent."):
                    continue
                parts = target.split(".")
                dependency = parts[1]
                if area == dependency == "artifacts" and len(parts) >= 3:
                    forbidden = {"checkpoints": {"store"}, "atomic": {"store", "checkpoints"}}
                    if parts[2] in forbidden.get(path.stem, set()):
                        yield f"{path.relative_to(root)}:{node.lineno}: {path.stem} must not depend on {parts[2]}"
                if dependency != area and dependency not in allowed[area]:
                    yield f"{path.relative_to(root)}:{node.lineno}: {area} must not depend on {dependency}"


def main():
    root = Path(__file__).resolve().parents[1]
    errors = [*violations(root), *python_violations(root)]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("Architecture boundaries OK: Rust layers and Python dependency DAG")
    return 0


if __name__ == "__main__":
    sys.exit(main())
