from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from deep_translator import GoogleTranslator


@dataclass(slots=True)
class TranslateStats:
    files_total: int = 0
    files_changed: int = 0
    lines_translated: int = 0
    cache_hits: int = 0


@dataclass(slots=True)
class TranslateContext:
    root: Path
    translator: GoogleTranslator
    cache: dict[str, str] = field(default_factory=dict)
    stats: TranslateStats = field(default_factory=TranslateStats)


def _split_zh_section(content: str) -> tuple[str, str, str] | None:
    start = "## 中文翻译"
    end = "## English Source"
    if start not in content or end not in content:
        return None

    head, rest = content.split(start, 1)
    zh_body, tail = rest.split(end, 1)
    return head + start, zh_body, end + tail


def _protect_fragments(text: str) -> tuple[str, dict[str, str]]:
    placeholders: dict[str, str] = {}
    token_id = 0

    patterns = [
        r"`[^`]*`",  # inline code
        r"!?\[[^\]]*\]\([^\)]*\)",  # markdown links/images
        r"https?://\S+",  # plain urls
    ]

    protected = text
    for pattern in patterns:
        for match in re.finditer(pattern, protected):
            original = match.group(0)
            key = f"__TOK_{token_id}__"
            token_id += 1
            placeholders[key] = original
            protected = protected.replace(original, key, 1)

    return protected, placeholders


def _restore_fragments(text: str, placeholders: dict[str, str]) -> str:
    restored = text
    for key, value in placeholders.items():
        restored = restored.replace(key, value)
    return restored


def _translate_text(ctx: TranslateContext, text: str) -> str:
    src = text.strip()
    if not src:
        return text

    if src in ctx.cache:
        ctx.stats.cache_hits += 1
        return text.replace(src, ctx.cache[src], 1)

    protected, placeholders = _protect_fragments(src)

    translated = src
    for _ in range(3):
        try:
            candidate = ctx.translator.translate(protected)
            if isinstance(candidate, str) and candidate.strip():
                translated = _restore_fragments(candidate.strip(), placeholders)
                break
        except Exception:
            time.sleep(0.4)

    ctx.cache[src] = translated
    return text.replace(src, translated, 1)


def _translate_markdown_line(ctx: TranslateContext, line: str) -> str:
    stripped = line.strip()
    if not stripped:
        return line

    if stripped.startswith("```"):
        return line

    # 仅翻译正文，保留 markdown 前缀结构
    match = re.match(r"^(\s*(?:#{1,6}\s+|>\s+|-\s+|\d+\.\s+)?)\s*(.*)$", line)
    if not match:
        return line

    prefix = match.group(1)
    body = match.group(2)
    if not body.strip():
        return line

    translated_body = _translate_text(ctx, body)
    if translated_body != body:
        ctx.stats.lines_translated += 1
    return f"{prefix}{translated_body}".rstrip()


def translate_one_file(ctx: TranslateContext, file_path: Path) -> None:
    raw = file_path.read_text(encoding="utf-8")
    parts = _split_zh_section(raw)
    if parts is None:
        return

    head, zh_body, tail = parts
    lines = zh_body.splitlines()
    new_lines: list[str] = []
    in_fence = False

    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
            new_lines.append(line)
            continue
        if in_fence:
            new_lines.append(line)
            continue
        new_lines.append(_translate_markdown_line(ctx, line))

    new_zh_body = "\n".join(new_lines)
    new_raw = f"{head}{new_zh_body}{tail}"
    if new_raw != raw:
        file_path.write_text(new_raw, encoding="utf-8")
        ctx.stats.files_changed += 1


def main() -> None:
    root = Path("docs/untools_zh/pages")
    translator = GoogleTranslator(source="en", target="zh-CN")
    ctx = TranslateContext(root=root, translator=translator)

    files = sorted(root.rglob("index.md"))
    ctx.stats.files_total = len(files)

    for file_path in files:
        translate_one_file(ctx, file_path)

    print(
        f"files_total={ctx.stats.files_total} "
        f"files_changed={ctx.stats.files_changed} "
        f"lines_translated={ctx.stats.lines_translated} "
        f"cache_hits={ctx.stats.cache_hits}"
    )


if __name__ == "__main__":
    main()
