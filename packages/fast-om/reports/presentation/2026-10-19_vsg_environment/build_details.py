"""Render the local, table-based environment description without dependencies."""
from html import escape
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def render(markdown):
    lines = markdown.splitlines()
    result, i, heading = [], 0, 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                row = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', c) for c in row):
                    rows.append(row)
                i += 1
            result.append('<div class="table-wrap"><table><thead><tr>' + ''.join(
                '<th>' + escape(c) + '</th>' for c in rows[0]) + '</tr></thead><tbody>' + ''.join(
                '<tr>' + ''.join('<td>' + escape(c) + '</td>' for c in row) + '</tr>'
                for row in rows[1:]) + '</tbody></table></div>')
            continue
        if line.startswith('#'):
            level = len(line) - len(line.lstrip('#'))
            if level == 2:
                heading += 1
            identity = f' id="chapter-{heading}"' if level == 2 else ''
            result.append(f'<h{level}{identity} class="doc-heading">' +
                          escape(line.lstrip('#').strip()) + f'</h{level}>')
        else:
            result.append('<p>' + escape(line) + '</p>')
        i += 1
    return '\n'.join(result)


def table_blocks(text):
    return re.findall(r'(?:^\|.*\n)+', text, re.MULTILINE)


def replace_insert(page, name, before, content):
    start, end = f'<!-- {name}:start -->', f'<!-- {name}:end -->'
    page = re.sub(re.escape(start) + r'.*?' + re.escape(end), '', page, flags=re.DOTALL)
    return page.replace(before, start + content + end + before)


def main():
    text = (HERE / 'introduction.md').read_text()
    chapters = re.split(r'(?=^## \d+\.)', text, flags=re.MULTILINE)
    tables4 = table_blocks(next(c for c in chapters if c.startswith('## 4.')))
    tables5 = table_blocks(next(c for c in chapters if c.startswith('## 5.')))
    inventory = '<div class="detail-inventory"><h3>完整工况清单</h3><p>事件接口按地图后端校验。下表区分环境能力与已完成方法测试的具体工况。</p>' + render(tables4[0]) + '<h3>已完成测试的12个具体工况</h3><p>33节点联络线网络；每工况运行45秒。相电阻0.001 Ω、接地电阻0.01 Ω；故障清除命令与实际开断分别记录。</p>' + render(tables4[1]) + '</div>'
    dictionary = '<div class="detail-inventory"><h3>原始采集信号</h3>' + render(tables5[0]) + '<h3>恢复、同步与频率指标定义</h3>' + render(tables5[1]) + '<h3>功率、电气安全与诊断指标定义</h3>' + render(tables5[2]) + '<p class="footnote">电压、电流指标依赖后端提供量；安全阈值需显式启用。早期失步会截短累计指标，应结合存活率、恢复率与观察长度解释。</p></div>'
    page = (HERE / 'index.html').read_text()
    page = replace_insert(page, 'detailed-events', '<details class="scope-detail"><summary>查看地图范围与建模层级', inventory)
    # Place the dictionary within the metrics section, before the next section.
    anchor = '<section id="precision"'
    start, end = '<!-- detailed-metrics:start -->', '<!-- detailed-metrics:end -->'
    page = re.sub(re.escape(start) + r'.*?' + re.escape(end), '', page, flags=re.DOTALL)
    position = page.index(anchor)
    close = page.rfind('</section>', 0, position)
    page = page[:close] + start + dictionary + end + page[close:]
    if 'href="details.html"' not in page:
        page = page.replace('<nav aria-label="页面导航">', '<nav aria-label="页面导航"><a href="details.html">详细说明</a>')
    (HERE / 'index.html').write_text(page)
    toc = ''.join(f'<a href="#chapter-{i}">{name}</a>' for i, name in enumerate(
        ['任务定位', '网络与建模', '仿真闭环', '工况清单', '信号与指标', '数值精度', '并行速度', 'STAB方法比较', '记录与边界'], 1))
    document = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>环境详细说明 · Fast-OM</title><link rel="icon" href="favicon.svg"><link rel="stylesheet" href="styles.css"></head><body><header class="topbar"><a class="brand" href="index.html"><span class="brand-mark">∿</span> FAST-<span>OM</span></a><a class="source-link" href="introduction.md" download>下载完整Markdown ↗</a></header><main class="document-layout"><aside class="document-toc"><a class="back-link" href="index.html">← 返回交互概览</a>''' + toc + '''</aside><article class="document-body"><div class="eyebrow dark">ENVIRONMENT REFERENCE · Fast-OM</div>''' + render(text) + '''<p class="footnote">依据现有源码、冻结实验报告与10 μs性能探针整理。原始来源与SHA256见<a href="provenance.json">provenance.json</a>。</p></article></main></body></html>'''
    (HERE / 'details.html').write_text(document)
    standalone = page.replace('  <link rel="stylesheet" href="styles.css">', '<style>\n' + (HERE / 'styles.css').read_text() + '\n</style>')
    standalone = standalone.replace('  <script src="data.js" defer></script><script src="app.js" defer></script>', '')
    standalone = standalone.replace('  <link rel="icon" type="image/svg+xml" href="favicon.svg">', '')
    standalone = standalone.replace('</body>', '<script>\n' + (HERE / 'data.js').read_text() + '\n' + (HERE / 'app.js').read_text() + '\n</script>\n</body>')
    (HERE / 'vsg-environment.html').write_text(standalone)


if __name__ == '__main__':
    main()
