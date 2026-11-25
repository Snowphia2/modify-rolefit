from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PageNode:
    id_text: str
    title: str


@dataclass(frozen=True)
class SectionNode:
    id_text: str
    title: str
    pages: tuple[PageNode, ...]


@dataclass(frozen=True)
class ExportPlan:
    sections: tuple[SectionNode, ...]


_SECTION_RE = re.compile(r"^-\s+(\d+)\s+(.+)$")
_PAGE_RE = re.compile(r"^\s{2}-\s+(\d+\.\d+)\s+(.+)$")
_PAGE_SPLIT_RE = re.compile(r"(?m)^# Page: (.+)$")

_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]*)\)")
_URL_RE = re.compile(r"^https?://\S+$")
_PATH_LINE_RE = re.compile(r"^([A-Za-z0-9._/\-]+):(\d+)(?:-\d+)?$")
_PATH_RE = re.compile(r"^[A-Za-z0-9._/\-]+/?$")


def _slug(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s or "page"


def parse_structure(text: str) -> ExportPlan:
    sections: list[SectionNode] = []
    current_id = ""
    current_title = ""
    current_pages: list[PageNode] = []

    for line in text.splitlines():
        sec_m = _SECTION_RE.match(line)
        if sec_m:
            if current_id:
                sections.append(
                    SectionNode(
                        id_text=current_id,
                        title=current_title,
                        pages=tuple(current_pages),
                    )
                )
            current_id = sec_m.group(1)
            current_title = sec_m.group(2).strip()
            current_pages = []
            continue

        page_m = _PAGE_RE.match(line)
        if page_m and current_id:
            current_pages.append(
                PageNode(id_text=page_m.group(1), title=page_m.group(2).strip())
            )

    if current_id:
        sections.append(
            SectionNode(
                id_text=current_id,
                title=current_title,
                pages=tuple(current_pages),
            )
        )

    if not sections:
        raise ValueError("structure 解析失败：未找到任何章节")

    return ExportPlan(sections=tuple(sections))


def parse_dump_pages(text: str) -> dict[str, str]:
    parts = _PAGE_SPLIT_RE.split(text)
    if len(parts) < 3:
        raise ValueError("dump 解析失败：未找到 '# Page: <title>' 分隔")

    pages: dict[str, str] = {}
    # parts: [prefix, title1, body1, title2, body2, ...]
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = parts[i + 1].lstrip("\n")
        pages[title] = body
    return pages


def _normalize_title(title: str) -> str:
    t = title.lower()
    t = t.replace(" and ", " ")
    t = t.replace(" & ", " ")
    t = re.sub(r"[^a-z0-9]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # 轻量统一单复数，降低标题细微差异导致的匹配失败。
    t = t.replace(" extensions", " extension")
    t = t.replace(" rewards", " reward")
    t = t.replace(" grids", " grid")
    return t


def _build_page_lookup(
    raw_pages: dict[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    by_exact = dict(raw_pages)
    by_norm: dict[str, str] = {}
    for title in raw_pages:
        by_norm[_normalize_title(title)] = title
    return by_exact, by_norm


def _resolve_page_title(
    wanted_title: str,
    by_exact: dict[str, str],
    by_norm: dict[str, str],
) -> str | None:
    if wanted_title in by_exact:
        return wanted_title
    return by_norm.get(_normalize_title(wanted_title))


def _fix_link_target(label: str, target: str) -> tuple[str, str] | None:
    label_s = label.strip()
    target_s = target.strip()

    if target_s:
        if target_s.startswith(("http://", "https://", "#", "/")):
            return label, target_s
        if target_s.startswith("mailto:"):
            return label, target_s
        # 仓库内相对路径改为 repo-root 语义，保证 GitHub 可点击。
        return label, f"/{target_s.lstrip('/')}"

    # 下面处理空链接：[...]()
    if _URL_RE.match(label_s):
        return label_s, label_s

    line_m = _PATH_LINE_RE.match(label_s)
    if line_m:
        path = line_m.group(1)
        line = line_m.group(2)
        url = f"/{path.lstrip('/')}#L{line}"
        return url, url

    if _PATH_RE.match(label_s):
        url = f"/{label_s.lstrip('/')}"
        return url, url

    return None


def fix_links(markdown: str) -> tuple[str, int, int]:
    fixed = 0
    dropped = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal fixed, dropped
        label = match.group(1)
        target = match.group(2)
        resolved = _fix_link_target(label, target)
        if resolved is None:
            dropped += 1
            return label
        new_label, new_target = resolved
        if new_label != label or new_target != target:
            fixed += 1
        return f"[{new_label}]({new_target})"

    out = _LINK_RE.sub(_repl, markdown)
    return out, fixed, dropped


def export_deepwiki(
    plan: ExportPlan, dump_pages: dict[str, str], out_dir: Path
) -> tuple[int, int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_exact, by_norm = _build_page_lookup(dump_pages)

    readme_lines = ["# DeepWiki 镜像", "", "来源仓库：`iTechs-MARL/2512-mmarl`", ""]
    page_count = 0
    fixed_count = 0
    dropped_count = 0
    missing: list[str] = []

    for section in plan.sections:
        sec_slug = _slug(section.title)
        sec_dir = out_dir / f"{int(section.id_text):02d}-{sec_slug}"
        sec_dir.mkdir(parents=True, exist_ok=True)
        readme_lines.append(f"- {section.id_text} {section.title}")

        # 章节本身通常也是一个独立页面（例如 "Overview"）。
        sec_resolved = _resolve_page_title(section.title, by_exact, by_norm)
        if sec_resolved is None:
            missing.append(f"{section.id_text} {section.title}")
        else:
            sec_raw = dump_pages[sec_resolved]
            sec_md, sec_f_cnt, sec_d_cnt = fix_links(sec_raw)
            fixed_count += sec_f_cnt
            dropped_count += sec_d_cnt

            sec_path = sec_dir / f"{int(section.id_text):02d}-{sec_slug}.md"
            sec_path.write_text(sec_md, encoding="utf-8")
            page_count += 1

            sec_rel = sec_path.relative_to(out_dir)
            readme_lines.append(
                f"  - [{section.id_text} {section.title}]({sec_rel.as_posix()})"
            )

        for page in section.pages:
            resolved = _resolve_page_title(page.title, by_exact, by_norm)
            if resolved is None:
                missing.append(f"{page.id_text} {page.title}")
                continue

            raw = dump_pages[resolved]
            fixed_md, f_cnt, d_cnt = fix_links(raw)
            fixed_count += f_cnt
            dropped_count += d_cnt

            page_slug = _slug(page.title)
            page_path = sec_dir / f"{page.id_text}-{page_slug}.md"
            page_path.write_text(fixed_md, encoding="utf-8")
            page_count += 1

            rel = page_path.relative_to(out_dir)
            readme_lines.append(f"  - [{page.id_text} {page.title}]({rel.as_posix()})")

    if missing:
        missing_text = "\n".join(f"- {m}" for m in missing)
        raise ValueError(f"以下页面在 dump 中未找到：\n{missing_text}")

    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    return page_count, fixed_count, dropped_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export deepwiki dump to local markdown tree"
    )
    parser.add_argument("--structure", required=True, help="path to structure.txt")
    parser.add_argument("--dump", required=True, help="path to wiki_dump.md")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args()

    structure_path = Path(args.structure)
    dump_path = Path(args.dump)
    out_dir = Path(args.out)

    plan = parse_structure(structure_path.read_text(encoding="utf-8"))
    dump_text = dump_path.read_text(encoding="utf-8")
    if dump_text.startswith("SOURCE_FILE:"):
        source_path = Path(dump_text.split(":", 1)[1].strip())
        dump_text = source_path.read_text(encoding="utf-8")

    dump_pages = parse_dump_pages(dump_text)
    page_count, fixed_count, dropped_count = export_deepwiki(plan, dump_pages, out_dir)

    print(f"exported_pages={page_count}")
    print(f"fixed_links={fixed_count}")
    print(f"dropped_unresolved_links={dropped_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
