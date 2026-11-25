from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import time
from pathlib import Path

from openai import OpenAI


@dataclasses.dataclass(frozen=True)
class GlossaryEntry:
    source_term: str
    target_term: str
    policy: str


@dataclasses.dataclass(frozen=True)
class RuntimeConfig:
    source_root: Path
    target_root: Path
    glossary_path: Path
    evidence_dir: Path
    model: str
    base_url: str
    api_key: str | None
    max_chars_per_chunk: int
    timeout_seconds: float
    max_retries: int
    dry_run: bool
    verify_only: bool
    generate_glossary: bool


@dataclasses.dataclass(frozen=True)
class FilePair:
    source: Path
    target: Path


@dataclasses.dataclass
class TranslationSummary:
    total: int = 0
    success_count: int = 0
    failure_count: int = 0
    skipped_count: int = 0
    failures: list[dict[str, str]] = dataclasses.field(default_factory=list)


class PlaceholderPool:
    def __init__(self) -> None:
        self._items: dict[str, str] = {}
        self._index = 0

    def add(self, payload: str, prefix: str) -> str:
        token = f"@@{prefix}_{self._index:06d}@@"
        self._index += 1
        self._items[token] = payload
        return token

    def restore(self, text: str) -> str:
        restored = text
        missing_links: list[str] = []
        for token, payload in self._items.items():
            if token in restored:
                restored = restored.replace(token, payload)
                continue
            if token.startswith("@@LINK_"):
                missing_links.append(payload)

        if missing_links:
            restored = restored.rstrip() + "\n\n" + "\n".join(missing_links) + "\n"
        return restored


FENCE_RE = re.compile(r"(^```[^\n]*\n[\s\S]*?\n```[ \t]*$)", re.MULTILINE)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
FRONT_MATTER_RE = re.compile(r"\A---\n[\s\S]*?\n---\n", re.MULTILINE)
LINK_TARGET_RE = re.compile(r"(\!?\[[^\]]*\]\()([^\)]+)(\))")
FULL_LINK_RE = re.compile(r"\!?\[[^\]]*\]\([^\)]+\)")
MD_FILE_RE = re.compile(r"\.md$", re.IGNORECASE)


def parse_args() -> RuntimeConfig:
    parser = argparse.ArgumentParser(description="DeepWiki Markdown 全量翻译脚本")
    parser.add_argument("--source", default="deepwiki", help="英文 Wiki 根目录")
    parser.add_argument("--target", default="deepwiki/zh-CN", help="中文输出目录")
    parser.add_argument(
        "--glossary", default="", help="术语表路径，默认 target/glossary.md"
    )
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI 兼容 API base_url",
    )
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--max-chars-per-chunk", type=int, default=6000)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--dry-run", action="store_true", help="只输出映射和计划，不调用模型"
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="仅做源/目标一致性校验"
    )
    parser.add_argument(
        "--generate-glossary",
        action="store_true",
        help="根据预设词条生成术语表（覆盖写入）",
    )
    args = parser.parse_args()

    source_root = Path(args.source).resolve()
    target_root = Path(args.target).resolve()
    glossary_path = (
        Path(args.glossary).resolve() if args.glossary else target_root / "glossary.md"
    )
    evidence_dir = (Path.cwd() / ".sisyphus" / "evidence").resolve()

    return RuntimeConfig(
        source_root=source_root,
        target_root=target_root,
        glossary_path=glossary_path,
        evidence_dir=evidence_dir,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        max_chars_per_chunk=args.max_chars_per_chunk,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        dry_run=args.dry_run,
        verify_only=args.verify_only,
        generate_glossary=args.generate_glossary,
    )


def discover_files(source_root: Path, target_root: Path) -> list[FilePair]:
    files: list[FilePair] = []
    target_root_resolved = target_root.resolve()
    for path in sorted(source_root.rglob("*.md")):
        resolved = path.resolve()
        if resolved.is_relative_to(target_root_resolved):
            continue
        rel = resolved.relative_to(source_root.resolve())
        mapped = target_root_resolved / rel
        files.append(FilePair(source=resolved, target=mapped))
    return files


def protect_segments(text: str) -> tuple[str, PlaceholderPool]:
    pool = PlaceholderPool()
    protected = text

    def repl_front(match: re.Match[str]) -> str:
        return pool.add(match.group(0), "FM")

    def repl_fence(match: re.Match[str]) -> str:
        return pool.add(match.group(0), "FENCE")

    def repl_inline(match: re.Match[str]) -> str:
        return pool.add(match.group(0), "INLINE")

    def repl_full_link(match: re.Match[str]) -> str:
        return pool.add(match.group(0), "LINK")

    protected = FRONT_MATTER_RE.sub(repl_front, protected)
    protected = FENCE_RE.sub(repl_fence, protected)
    protected = INLINE_CODE_RE.sub(repl_inline, protected)
    protected = FULL_LINK_RE.sub(repl_full_link, protected)
    return protected, pool


def split_chunks(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    lines = text.splitlines(keepends=True)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in lines:
        line_len = len(line)
        if current and current_len + line_len > max_chars:
            chunks.append("".join(current))
            current = [line]
            current_len = line_len
            continue
        current.append(line)
        current_len += line_len
    if current:
        chunks.append("".join(current))
    return chunks


def parse_glossary(glossary_path: Path) -> list[GlossaryEntry]:
    if not glossary_path.exists():
        return []
    entries: list[GlossaryEntry] = []
    for line in glossary_path.read_text(encoding="utf-8").splitlines():
        if not line.strip().startswith("|"):
            continue
        cols = [col.strip() for col in line.split("|")[1:-1]]
        if len(cols) < 3:
            continue
        if cols[0] in {"source_term", "---", ""}:
            continue
        entries.append(
            GlossaryEntry(source_term=cols[0], target_term=cols[1], policy=cols[2])
        )
    return entries


def build_system_prompt(glossary: list[GlossaryEntry]) -> str:
    force_map = [g for g in glossary if g.policy == "force" and g.target_term]
    keep_en = [g.source_term for g in glossary if g.policy == "keep-en"]
    force_rules = "\n".join(
        [f"- {item.source_term} => {item.target_term}" for item in force_map]
    )
    keep_rules = "\n".join([f"- {item}" for item in keep_en])
    return (
        "你是技术文档翻译器。将英文 Markdown 翻译为简体中文，严格遵守：\n"
        "1) 只翻译自然语言，不改动占位符（@@...@@）。\n"
        "2) 保持 Markdown 结构与层级。\n"
        "3) 不添加或删除信息。\n"
        "4) 文件名、类名、API 名可保留英文。\n"
        "5) 输出仅返回翻译后的正文，不要加解释。\n\n"
        "术语强制映射（出现时优先使用）：\n"
        f"{force_rules if force_rules else '- (none)'}\n\n"
        "以下术语必须保留英文：\n"
        f"{keep_rules if keep_rules else '- (none)'}"
    )


def call_llm(
    client: OpenAI,
    cfg: RuntimeConfig,
    system_prompt: str,
    content: str,
) -> str:
    last_error: Exception | None = None
    for attempt in range(1, cfg.max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=cfg.model,
                temperature=0,
                timeout=cfg.timeout_seconds,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
            )
            text = response.choices[0].message.content
            if text is None:
                raise RuntimeError("empty response content")
            return text
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == cfg.max_retries:
                break
            sleep_s = min(2**attempt, 8)
            time.sleep(sleep_s)
    assert last_error is not None
    raise RuntimeError(
        f"LLM request failed after retries: {last_error}"
    ) from last_error


def enforce_glossary(text: str, glossary: list[GlossaryEntry]) -> str:
    normalized = text
    for entry in glossary:
        if entry.policy != "force" or not entry.target_term:
            continue
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(entry.source_term)}(?![A-Za-z0-9_])"
        )
        normalized = pattern.sub(entry.target_term, normalized)
    return normalized


def translate_text(
    client: OpenAI, cfg: RuntimeConfig, glossary: list[GlossaryEntry], text: str
) -> str:
    protected, pool = protect_segments(text)
    chunks = split_chunks(protected, cfg.max_chars_per_chunk)
    system_prompt = build_system_prompt(glossary)
    translated_parts: list[str] = []
    for chunk in chunks:
        translated_parts.append(call_llm(client, cfg, system_prompt, chunk))
    merged = "".join(translated_parts)
    merged = enforce_glossary(merged, glossary)
    return pool.restore(merged)


def count_fenced_blocks(text: str) -> int:
    return len(FENCE_RE.findall(text))


def extract_link_targets(text: str) -> list[str]:
    return [match.group(2) for match in LINK_TARGET_RE.finditer(text)]


def align_link_targets(source_text: str, translated_text: str) -> str:
    source_targets = extract_link_targets(source_text)
    if not source_targets:
        return translated_text

    cursor = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal cursor
        if cursor >= len(source_targets):
            return match.group(0)
        target = source_targets[cursor]
        cursor += 1
        return f"{match.group(1)}{target}{match.group(3)}"

    return LINK_TARGET_RE.sub(repl, translated_text)


def verify_pairs(pairs: list[FilePair]) -> dict[str, object]:
    missing_targets: list[str] = []
    code_block_mismatch: list[str] = []
    link_target_mismatch: list[str] = []
    for pair in pairs:
        if not pair.target.exists():
            missing_targets.append(str(pair.target))
            continue
        source_text = pair.source.read_text(encoding="utf-8")
        target_text = pair.target.read_text(encoding="utf-8")
        if count_fenced_blocks(source_text) != count_fenced_blocks(target_text):
            code_block_mismatch.append(str(pair.source))
        if extract_link_targets(source_text) != extract_link_targets(target_text):
            link_target_mismatch.append(str(pair.source))

    return {
        "total": len(pairs),
        "missing_targets": missing_targets,
        "code_block_mismatch": code_block_mismatch,
        "link_target_mismatch": link_target_mismatch,
        "passed": not (missing_targets or code_block_mismatch or link_target_mismatch),
    }


def write_evidence(cfg: RuntimeConfig, name: str, content: str) -> None:
    cfg.evidence_dir.mkdir(parents=True, exist_ok=True)
    (cfg.evidence_dir / name).write_text(content, encoding="utf-8")


def write_mapping_evidence(cfg: RuntimeConfig, pairs: list[FilePair]) -> None:
    source_list = "\n".join(str(pair.source) for pair in pairs)
    mapping = "\n".join(f"{pair.source} -> {pair.target}" for pair in pairs)
    write_evidence(cfg, "task-1-source-list.txt", source_list + "\n")
    write_evidence(cfg, "task-1-mapping-check.txt", mapping + "\n")


def write_term_coverage_evidence(
    cfg: RuntimeConfig, glossary: list[GlossaryEntry]
) -> None:
    required = ["Event", "Playbook", "Metric", "Override", "Entrypoint"]
    available = {entry.source_term for entry in glossary}
    missing = [term for term in required if term not in available]
    report = {
        "required": required,
        "covered": sorted(available.intersection(required)),
        "missing": missing,
    }
    write_evidence(
        cfg,
        "task-2-coverage.txt",
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    )


def write_glossary_validation_evidence(
    cfg: RuntimeConfig, glossary: list[GlossaryEntry]
) -> None:
    invalid: list[str] = []
    mapping: dict[str, set[str]] = {}
    for entry in glossary:
        if not entry.source_term or not entry.policy:
            invalid.append(str(entry))
        mapping.setdefault(entry.source_term, set()).add(entry.target_term)
    conflicts = {k: sorted(v) for k, v in mapping.items() if len(v) > 1}
    write_evidence(
        cfg,
        "task-3-glossary-validate.txt",
        json.dumps(
            {"invalid": invalid, "count": len(glossary)}, ensure_ascii=False, indent=2
        )
        + "\n",
    )
    write_evidence(
        cfg,
        "task-3-glossary-conflicts.txt",
        json.dumps({"conflicts": conflicts}, ensure_ascii=False, indent=2) + "\n",
    )


def write_verify_evidence(cfg: RuntimeConfig, result: dict[str, object]) -> None:
    write_evidence(
        cfg,
        "task-8-structure-report.json",
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
    )


def write_translation_reports(cfg: RuntimeConfig, summary: TranslationSummary) -> None:
    stats = {
        "total": summary.total,
        "success_count": summary.success_count,
        "failure_count": summary.failure_count,
        "skipped_count": summary.skipped_count,
    }
    write_evidence(
        cfg,
        "task-7-full-run.log",
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
    )
    write_evidence(
        cfg,
        "task-7-failure-report.txt",
        json.dumps(summary.failures, ensure_ascii=False, indent=2) + "\n",
    )


def default_glossary_entries() -> list[GlossaryEntry]:
    return [
        GlossaryEntry("Event", "事件", "force"),
        GlossaryEntry("Playbook", "剧本", "force"),
        GlossaryEntry("Metric", "指标", "force"),
        GlossaryEntry("Metrics", "指标", "force"),
        GlossaryEntry("Override", "覆写", "force"),
        GlossaryEntry("Entrypoint", "入口点", "force"),
        GlossaryEntry("Runner", "运行器", "force"),
        GlossaryEntry("Hydra", "Hydra", "keep-en"),
        GlossaryEntry("CustomizedEnv", "CustomizedEnv", "keep-en"),
        GlossaryEntry("EnhancedMMARLEnv", "EnhancedMMARLEnv", "keep-en"),
        GlossaryEntry("MMARL", "MMARL", "keep-en"),
        GlossaryEntry("HARL", "HARL", "keep-en"),
        GlossaryEntry("MAPDN", "MAPDN", "keep-en"),
        GlossaryEntry("SUMO", "SUMO", "keep-en"),
        GlossaryEntry("MultiWalker", "MultiWalker", "keep-en"),
        GlossaryEntry("Checkpoint", "Checkpoint", "keep-en"),
        GlossaryEntry("Transient", "瞬态", "force"),
        GlossaryEntry("Curriculum", "课程", "force"),
        GlossaryEntry("Grid", "网格", "force"),
        GlossaryEntry("Config", "配置", "force"),
        GlossaryEntry("Interface", "接口", "force"),
        GlossaryEntry("Factory", "工厂", "force"),
        GlossaryEntry("Plugin", "插件", "force"),
    ]


def write_glossary_markdown(path: Path, entries: list[GlossaryEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# DeepWiki 术语表",
        "",
        "| source_term | target_term | policy |",
        "| --- | --- | --- |",
    ]
    for entry in entries:
        lines.append(f"| {entry.source_term} | {entry.target_term} | {entry.policy} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def ensure_api_key(cfg: RuntimeConfig) -> None:
    if cfg.api_key:
        return
    raise RuntimeError("OPENAI_API_KEY is required (or pass --api-key)")


def run_translation(cfg: RuntimeConfig) -> int:
    if not cfg.source_root.exists():
        raise RuntimeError(f"source not found: {cfg.source_root}")

    pairs = discover_files(cfg.source_root, cfg.target_root)
    write_mapping_evidence(cfg, pairs)

    if cfg.generate_glossary:
        write_glossary_markdown(cfg.glossary_path, default_glossary_entries())

    glossary = parse_glossary(cfg.glossary_path)
    write_term_coverage_evidence(cfg, glossary)
    write_glossary_validation_evidence(cfg, glossary)

    if cfg.verify_only:
        result = verify_pairs(pairs)
        write_verify_evidence(cfg, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if bool(result["passed"]) else 1

    if cfg.dry_run:
        payload = {
            "mode": "dry-run",
            "source_root": str(cfg.source_root),
            "target_root": str(cfg.target_root),
            "total": len(pairs),
            "excluded_prefix": str(cfg.target_root),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    ensure_api_key(cfg)
    client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)

    summary = TranslationSummary(total=len(pairs))
    for pair in pairs:
        try:
            source_text = pair.source.read_text(encoding="utf-8")
            translated = translate_text(client, cfg, glossary, source_text)
            translated = align_link_targets(source_text, translated)
            pair.target.parent.mkdir(parents=True, exist_ok=True)
            pair.target.write_text(translated, encoding="utf-8")
            summary.success_count += 1
        except Exception as exc:  # noqa: BLE001
            summary.failure_count += 1
            summary.failures.append({"file": str(pair.source), "error": str(exc)})

    write_translation_reports(cfg, summary)

    verify_result = verify_pairs(pairs)
    write_verify_evidence(cfg, verify_result)
    write_evidence(
        cfg,
        "task-8-glossary-report.txt",
        json.dumps({"glossary_count": len(glossary)}, ensure_ascii=False, indent=2)
        + "\n",
    )

    print(
        json.dumps(
            {
                "success_count": summary.success_count,
                "failure_count": summary.failure_count,
                "skipped_count": summary.skipped_count,
                "verify_passed": verify_result["passed"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if summary.failure_count == 0 and bool(verify_result["passed"]) else 1


def main() -> int:
    cfg = parse_args()
    try:
        return run_translation(cfg)
    except Exception as exc:  # noqa: BLE001
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
