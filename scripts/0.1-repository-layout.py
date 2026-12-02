"""Write a compact index of the repository's research stages and artifacts."""
import argparse
from pathlib import Path

# Automatically resolve project root assuming script is in <root>/scripts/
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = ROOT / "LAYOUT.md"

# 1. Completely skip noise directories/files
IGNORE_NAMES = {
    ".git",
    "__pycache__",
    ".cache",
    ".ipynb_checkpoints",
    ".DS_Store",
    ".agents",
    ".aws",
    ".codex",
    ".chunk-cache",
    ".consolidation",
    ".encoder-gpu-locks",
    ".publication-work",
    ".smoke.lock",
    ".work",
    "migration",
}

# 2. Custom depth overrides (relative path -> max remaining levels to expand)
# 0 = show folder name only (do not list its contents)
# 1 = list immediate children, do not expand sub-folders
# N = expand N levels deep below this directory
CUSTOM_DEPTHS = {
    "models": 1,
    "data/sensDoc/raw/train": 0,
    "data/sensDoc/raw/test": 0,
    "data/sensDoc/original": 2,
    "data/sensDoc/clean": 2,
    "scratchpad": 3,
    "scripts": 1,
    "scripts/sensdoc": 1,
    "outputs": 3,              # Expands outputs -> baseline -> model -> run/checkpoint folder
    "outputs/baseline-smoke": 1,
    "outputs/baseline/manifest-history": 0,
}

# 3. Fallback: auto-collapse any other directory with more than N items
MAX_ITEMS_AUTO = 15


def build_tree(current_path: Path, prefix: str = "", depth_override: int | None = None) -> list[str]:
    lines = []
    rel_path = current_path.relative_to(ROOT).as_posix()

    # Check if this exact path has a custom depth rule
    if rel_path in CUSTOM_DEPTHS:
        depth_override = CUSTOM_DEPTHS[rel_path]

    # Stop expanding if depth limit reached
    if depth_override == 0:
        return lines

    # Gather and sort entries (directories first, then alphabetical)
    try:
        entries = [
            e for e in current_path.iterdir()
            if e.name not in IGNORE_NAMES and not e.name.endswith(".metadata")
        ]
    except PermissionError:
        return [f"{prefix}└── [Permission Denied]"]

    entries.sort(key=lambda e: (not e.is_dir(), e.name.lower()))

    # Auto-collapse huge directories if no explicit depth rule is active
    if depth_override is None and len(entries) > MAX_ITEMS_AUTO:
        return [f"{prefix}└── ... ({len(entries)} items)"]

    next_depth = depth_override - 1 if depth_override is not None else None

    for i, entry in enumerate(entries):
        is_last = i == len(entries) - 1
        connector = "└── " if is_last else "├── "

        if entry.is_dir():
            # Check if directory is completely empty (ignoring ignored files)
            visible_children = [
                c for c in entry.iterdir()
                if c.name not in IGNORE_NAMES and not c.name.endswith(".metadata")
            ]
            suffix = " (empty)" if not visible_children else ""
            display_name = f"{entry.name}/{suffix}"
        else:
            display_name = entry.name

        lines.append(f"{prefix}{connector}{display_name}")

        if entry.is_dir():
            extension = "    " if is_last else "│   "
            lines.extend(build_tree(entry, prefix + extension, next_depth))

    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()
    tree_lines = [f"{ROOT.name}/"] + build_tree(ROOT)
    tree_str = "\n".join(tree_lines)

    md_content = (
        "# Repository Layout\n\n"
        "```text\n"
        f"{tree_str}\n"
        "```\n"
    )

    args.output.write_text(md_content, encoding="utf-8")
    print(f"Saved repository layout to {args.output}")


if __name__ == "__main__":
    main()
