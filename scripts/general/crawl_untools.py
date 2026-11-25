from __future__ import annotations

import argparse
import json
import re
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from html import unescape
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup, NavigableString, Tag


@dataclass(slots=True)
class CrawlConfig:
    base_url: str
    output_dir: Path
    timeout_seconds: int = 20
    delay_seconds: float = 0.15
    max_pages: int = 200


@dataclass(slots=True)
class PageRecord:
    url: str
    relative_path: str
    title_en: str
    title_zh: str
    category_en: str
    category_zh: str
    crawled_at_utc: str
    link_count: int


@dataclass(slots=True)
class CrawlState:
    visited: set[str] = field(default_factory=set)
    queued: set[str] = field(default_factory=set)
    records: list[PageRecord] = field(default_factory=list)


class UntoolsCrawler:
    _SKIP_EXTENSIONS: tuple[str, ...] = (
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".webp",
        ".pdf",
        ".zip",
        ".xml",
        ".css",
        ".js",
    )

    _KNOWN_CATEGORY: dict[str, str] = {
        "DECISION MAKING": "决策制定",
        "PROBLEM SOLVING": "问题解决",
        "SYSTEMS THINKING": "系统思维",
        "COMMUNICATION": "沟通表达",
    }

    def __init__(self, config: CrawlConfig):
        self.config = config
        self.session = requests.Session()
        self.state = CrawlState()
        self.translation_cache: dict[str, str] = {}
        self.base_host = urlparse(config.base_url).netloc

    def run(self) -> None:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        queue: deque[str] = deque()
        start_url = self._normalize_url(self.config.base_url)
        queue.append(start_url)
        self.state.queued.add(start_url)

        while queue and len(self.state.visited) < self.config.max_pages:
            url = queue.popleft()
            if url in self.state.visited:
                continue

            html = self._fetch_html(url)
            if html is None:
                self.state.visited.add(url)
                continue

            soup = BeautifulSoup(html, "html.parser")
            markdown_en = self._extract_markdown(soup, url)
            markdown_zh = self._translate_markdown(markdown_en)
            links = self._extract_internal_links(soup, url)
            record = self._write_page(url, markdown_en, markdown_zh, links)
            self.state.records.append(record)

            for link in links:
                if link not in self.state.visited and link not in self.state.queued:
                    queue.append(link)
                    self.state.queued.add(link)

            self.state.visited.add(url)
            time.sleep(self.config.delay_seconds)

        self._write_index_files()

    def _fetch_html(self, url: str) -> str | None:
        try:
            response = self.session.get(url, timeout=self.config.timeout_seconds)
            response.raise_for_status()
            if "text/html" not in response.headers.get("Content-Type", ""):
                return None
            return response.text
        except requests.RequestException:
            return None

    def _extract_markdown(self, soup: BeautifulSoup, url: str) -> str:
        for tag_name in ("script", "style", "noscript"):
            for tag in soup.find_all(tag_name):
                tag.decompose()

        main_candidate = soup.find("main")
        main = main_candidate if isinstance(main_candidate, Tag) else soup
        blocks = self._collect_content_blocks(main)
        title = self._extract_title(soup, blocks)
        category = self._extract_category(blocks)

        lines: list[str] = [f"# {title}", "", f"- URL: {url}"]
        if category:
            lines.append(f"- Category: {category}")
        lines.extend(["", "## Content", ""])

        for block in blocks:
            rendered = self._render_block_to_markdown(block)
            if rendered:
                lines.append(rendered)

        compact = self._compact_lines(lines)
        return "\n".join(compact).strip() + "\n"

    def _collect_content_blocks(self, root: Tag | BeautifulSoup) -> list[Tag]:
        selectors = (
            "div[class*='article-module--top--']",
            "div[class*='article-module--when-useful--']",
            "div[class*='article-module--content--']",
            "div[class*='article-module--sources--']",
            "div[class*='page-module--top--']",
            "div[class*='page-module--content--']",
            "section",
        )

        blocks: list[Tag] = []
        for selector in selectors:
            for node in root.select(selector):
                if isinstance(node, Tag):
                    blocks.append(node)

        if blocks:
            return blocks

        fallback_tags: list[Tag] = []
        for node in root.find_all(
            ["h1", "h2", "h3", "p", "ul", "ol", "blockquote", "figure"]
        ):
            if isinstance(node, Tag):
                fallback_tags.append(node)
        if not fallback_tags:
            return [root] if isinstance(root, Tag) else []
        return fallback_tags

    def _extract_title(self, soup: BeautifulSoup, blocks: list[Tag]) -> str:
        for block in blocks:
            heading = block.find(["h1", "h2"])
            if heading:
                text = self._clean_text(heading.get_text(" ", strip=True))
                if text:
                    return text

        fallback_h1 = soup.find("h1")
        if fallback_h1:
            text = self._clean_text(fallback_h1.get_text(" ", strip=True))
            if text:
                return text

        title = soup.title.get_text(" ", strip=True) if soup.title else "Untools"
        return self._clean_text(title.split("|")[0].strip()) or "Untools"

    def _extract_category(self, blocks: list[Tag]) -> str:
        candidates: list[str] = []
        for block in blocks[:3]:
            for node in block.find_all(["span", "p", "h3"], recursive=True):
                text = self._clean_text(node.get_text(" ", strip=True))
                if not text:
                    continue
                upper = text.upper()
                if upper in self._KNOWN_CATEGORY:
                    return upper
                if text == upper and len(text) <= 24 and " " in text:
                    candidates.append(upper)
        return candidates[0] if candidates else ""

    def _render_block_to_markdown(self, block: Tag) -> str:
        if block.name in {"h1", "h2", "h3", "h4"}:
            level = int(block.name[1])
            return f"{'#' * level} {self._render_inline(block)}"
        if block.name == "p":
            return self._render_inline(block)
        if block.name == "blockquote":
            text = self._render_inline(block)
            return f"> {text}" if text else ""
        if block.name == "ul":
            return self._render_list(block, ordered=False)
        if block.name == "ol":
            return self._render_list(block, ordered=True)
        if block.name == "figure":
            image = block.find("img")
            if isinstance(image, Tag):
                src_value = image.get("src")
                alt_value = image.get("alt")
                src = src_value.strip() if isinstance(src_value, str) else ""
                alt = self._clean_text(alt_value) if isinstance(alt_value, str) else ""
                if src:
                    return f"![{alt}]({src})"
            return ""

        if block.name in {"div", "section", "main", "article"}:
            lines: list[str] = []
            for child in block.find_all(recursive=False):
                if not isinstance(child, Tag):
                    continue
                rendered = self._render_block_to_markdown(child)
                if rendered:
                    lines.append(rendered)
            return "\n\n".join(lines)

        if block.name == "li":
            return self._render_inline(block)

        return ""

    def _render_list(self, node: Tag, ordered: bool) -> str:
        lines: list[str] = []
        items = node.find_all("li", recursive=False)
        for index, item in enumerate(items, start=1):
            if not isinstance(item, Tag):
                continue
            text = self._render_inline(item)
            if not text:
                continue
            marker = f"{index}." if ordered else "-"
            lines.append(f"{marker} {text}")
        return "\n".join(lines)

    def _render_inline(self, node: Tag) -> str:
        fragments: list[str] = []
        for child in node.children:
            if isinstance(child, NavigableString):
                text = self._clean_text(str(child))
                if text:
                    fragments.append(text)
                continue

            if not isinstance(child, Tag):
                continue

            if child.name == "a":
                label = self._clean_text(child.get_text(" ", strip=True))
                href_value = child.get("href")
                href = href_value.strip() if isinstance(href_value, str) else ""
                if href:
                    absolute_href = urljoin(self.config.base_url, href)
                    fragments.append(f"[{label}]({absolute_href})")
                elif label:
                    fragments.append(label)
                continue

            if child.name == "br":
                fragments.append("\n")
                continue

            nested = self._render_inline(child)
            if nested:
                fragments.append(nested)

        merged = " ".join(part for part in fragments if part)
        merged = merged.replace(" \n ", "\n")
        merged = re.sub(r"\s+", " ", merged)
        return merged.strip()

    def _extract_internal_links(
        self, soup: BeautifulSoup, current_url: str
    ) -> list[str]:
        links: set[str] = set()
        for anchor in soup.find_all("a", href=True):
            if not isinstance(anchor, Tag):
                continue
            href_value = anchor.get("href")
            if not isinstance(href_value, str):
                continue
            normalized = self._normalize_url(urljoin(current_url, href_value))
            if not normalized:
                continue
            if normalized == current_url:
                continue
            links.add(normalized)
        return sorted(links)

    def _normalize_url(self, raw_url: str) -> str:
        parsed = urlparse(raw_url)
        if parsed.scheme not in {"http", "https"}:
            return ""
        if parsed.netloc != self.base_host:
            return ""
        if any(parsed.path.lower().endswith(ext) for ext in self._SKIP_EXTENSIONS):
            return ""

        cleaned = parsed._replace(fragment="", query="")
        path = cleaned.path or "/"
        if path != "/" and not path.endswith("/"):
            path = f"{path}/"

        if path in {"/tags/", "/feed/"}:
            return ""

        normalized = cleaned._replace(path=path)
        return urlunparse(normalized)

    def _write_page(
        self,
        url: str,
        markdown_en: str,
        markdown_zh: str,
        links: list[str],
    ) -> PageRecord:
        relative_path = self._url_to_relative_markdown_path(url)
        output_path = self.config.output_dir / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        title_en = self._pick_meta_value(markdown_en, "# ")
        title_zh = self._pick_meta_value(markdown_zh, "# ")
        category_en = self._pick_meta_value(markdown_en, "- Category: ")
        category_zh = self._KNOWN_CATEGORY.get(category_en, category_en)

        translated_doc = self._compose_bilingual_doc(
            url=url,
            markdown_en=markdown_en,
            markdown_zh=markdown_zh,
        )
        output_path.write_text(translated_doc, encoding="utf-8")

        return PageRecord(
            url=url,
            relative_path=relative_path,
            title_en=title_en,
            title_zh=title_zh,
            category_en=category_en,
            category_zh=category_zh,
            crawled_at_utc=datetime.now(UTC).isoformat(),
            link_count=len(links),
        )

    def _compose_bilingual_doc(
        self, url: str, markdown_en: str, markdown_zh: str
    ) -> str:
        return "\n".join(
            [
                "# 页面快照（中文 + 英文）",
                "",
                f"- 来源: {url}",
                f"- 抓取时间(UTC): {datetime.now(UTC).isoformat()}",
                "",
                "## 中文翻译",
                "",
                markdown_zh.strip(),
                "",
                "## English Source",
                "",
                markdown_en.strip(),
                "",
            ]
        )

    def _url_to_relative_markdown_path(self, url: str) -> str:
        parsed = urlparse(url)
        path = parsed.path.strip("/")
        if not path:
            return "pages/index.md"
        return f"pages/{path}/index.md"

    def _pick_meta_value(self, markdown: str, prefix: str) -> str:
        for line in markdown.splitlines():
            if line.startswith(prefix):
                return line[len(prefix) :].strip()
        return ""

    def _translate_markdown(self, markdown_en: str) -> str:
        translated_lines: list[str] = []
        for line in markdown_en.splitlines():
            translated_lines.append(self._translate_markdown_line(line))
        compact = self._compact_lines(translated_lines)
        return "\n".join(compact).strip() + "\n"

    def _translate_markdown_line(self, line: str) -> str:
        stripped = line.strip()
        if not stripped:
            return ""
        if stripped.startswith("```"):
            return line
        if stripped.startswith("!["):
            return line

        match = re.match(r"^(\s*(?:#{1,6}\s+|>\s+|-\s+|\d+\.\s+)?)\s*(.*)$", line)
        if not match:
            return line

        prefix = match.group(1)
        content = match.group(2).strip()
        if not content:
            return prefix.strip()

        translated = self._translate_text(content)
        return f"{prefix}{translated}".rstrip()

    def _translate_text(self, text: str) -> str:
        clean = text.strip()
        if not clean:
            return text
        if clean in self.translation_cache:
            return self.translation_cache[clean]

        # ============================== #
        # 中文翻译策略: MyMemory 公共接口 #
        # - 无需 API Key                #
        # - 失败时优雅回退到英文原文      #
        # ============================== #
        url = "https://api.mymemory.translated.net/get"
        params = {"q": clean, "langpair": "en|zh-CN"}

        translated = clean
        for _ in range(2):
            try:
                response = self.session.get(
                    url, params=params, timeout=self.config.timeout_seconds
                )
                response.raise_for_status()
                payload = response.json()
                response_data = payload.get("responseData", {})
                candidate = response_data.get("translatedText", "")
                candidate = self._clean_text(unescape(candidate))
                if candidate:
                    translated = candidate
                    break
            except requests.RequestException:
                time.sleep(0.2)

        self.translation_cache[clean] = translated
        return translated

    def _write_index_files(self) -> None:
        records_sorted = sorted(self.state.records, key=lambda item: item.relative_path)
        index_path = self.config.output_dir / "README.md"
        json_path = self.config.output_dir / "site_index.json"

        lines: list[str] = [
            "# Untools 递归抓取结果（中文）",
            "",
            f"- 抓取页面数: {len(records_sorted)}",
            f"- 生成时间(UTC): {datetime.now(UTC).isoformat()}",
            "",
            "## 页面目录",
            "",
        ]

        for record in records_sorted:
            title = record.title_zh or record.title_en or "(无标题)"
            category = record.category_zh or record.category_en or "未分类"
            lines.append(
                f"- [{title}]({record.relative_path}) | {category} | {record.url}"
            )

        index_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        json_path.write_text(
            json.dumps(
                [asdict(record) for record in records_sorted],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _clean_text(text: str) -> str:
        compact = re.sub(r"\s+", " ", text or "")
        return compact.strip()

    @staticmethod
    def _compact_lines(lines: list[str]) -> list[str]:
        compacted: list[str] = []
        previous_blank = False
        for line in lines:
            current = line.rstrip()
            is_blank = current == ""
            if is_blank and previous_blank:
                continue
            compacted.append(current)
            previous_blank = is_blank
        return compacted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="递归抓取 untools.co 并生成中文 Markdown"
    )
    parser.add_argument("--base-url", default="https://untools.co/")
    parser.add_argument("--output-dir", default="docs/untools_zh")
    parser.add_argument("--max-pages", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = CrawlConfig(
        base_url=args.base_url,
        output_dir=Path(args.output_dir),
        max_pages=args.max_pages,
    )
    crawler = UntoolsCrawler(config)
    crawler.run()


if __name__ == "__main__":
    main()
