"""Extract electrical component instance data from the full VSG SLX.

Run from any directory: python openmodelica_vsg/scripts/extract_components.py
Only a restricted arithmetic grammar is evaluated; unresolved expressions are reported.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
SLX = ROOT / 'IEEEcase39_全VSG' / 'NE39bus.slx'
SCRIPT = ROOT / 'IEEEcase39_全VSG' / 'NE39bus_data.m'
OUTPUT = ROOT / 'openmodelica_vsg' / 'data' / 'extracted' / 'components.json'
CATEGORIES = {
    'PISectionLine': 'lines',
    'ParallelRLCLoad': 'loads',
    'TransformerTwoWindings': 'transformers',
    'ThreePhaseFault': 'faults',
    'SeriesRLCBranch': 'source_branches',
}


def arithmetic(expression: str, names: dict[str, float]) -> float:
    node = ast.parse(expression.strip(), mode='eval').body
    def visit(item: ast.AST) -> float:
        if isinstance(item, ast.Constant) and isinstance(item.value, (int, float)):
            return float(item.value)
        if isinstance(item, ast.Name) and item.id in names:
            return names[item.id]
        if isinstance(item, ast.UnaryOp) and isinstance(item.op, (ast.UAdd, ast.USub)):
            value = visit(item.operand)
            return value if isinstance(item.op, ast.UAdd) else -value
        if isinstance(item, ast.BinOp) and isinstance(item.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left, right = visit(item.left), visit(item.right)
            return {ast.Add: lambda: left + right, ast.Sub: lambda: left - right,
                    ast.Mult: lambda: left * right, ast.Div: lambda: left / right}[type(item.op)]()
        raise ValueError(f'unsupported arithmetic: {expression}')
    return visit(node)


def matrix_values(expression: str, names: dict[str, float], line_rows: list[dict] | None = None) -> list[float]:
    body = expression.strip().strip('[]')
    if line_rows is not None:
        body = re.sub(r'line\((\d+),(\d+)\)',
                      lambda m: str(line_rows[int(m[1])-1]['converted'][int(m[2])-1]), body)
    body = re.sub(r'\s*([*/+-])\s*', r'\1', body)
    tokens = re.findall(r'[^\s,;]+', body)
    values = []
    for token in tokens:
        values.append(arithmetic(token, names))
    return values


def parse_line_rows(source: str) -> list[dict]:
    match = re.search(r'(?m)^line=\[\.\.\.(.*?)\];', source, re.S)
    if match is None:
        raise ValueError('line matrix missing')
    rows = []
    for offset, raw in enumerate(match[1].splitlines()):
        raw = raw.split('%', 1)[0].strip().rstrip(';')
        if not raw:
            continue
        cells = [float(t) for t in raw.split()]
        if len(cells) != 8:
            raise ValueError(f'line row width {len(cells)}: {raw}')
        zbase = cells[7] ** 2 / cells[6]
        converted = cells.copy()
        converted[2] *= zbase
        converted[3] *= zbase / (120 * 3.141592653589793)
        converted[4] /= zbase * (120 * 3.141592653589793)
        rows.append({'row': len(rows)+1, 'script_line': source[:match.start(1)].count('\n') + offset + 1,
                     'raw_pu': cells, 'converted': converted, 'zbase_ohm': zbase})
    return rows


def extract() -> dict:
    source = SCRIPT.read_text()
    line_rows = parse_line_rows(source)
    s_match = re.search(r'(?m)^s\s*=\s*([^;\n]+)', source)
    if s_match is None:
        raise ValueError('s assignment missing')
    names = {'s': arithmetic(s_match[1], {})}
    result = {'schema': 'vsg39-components-v1',
              'sources': {'slx': {'path': str(SLX.relative_to(ROOT)), 'sha256': hashlib.sha256(SLX.read_bytes()).hexdigest()},
                          'script': {'path': str(SCRIPT.relative_to(ROOT)), 'sha256': hashlib.sha256(SCRIPT.read_bytes()).hexdigest()}},
              'script_context': {'s': {'expression': s_match[1], 'value': names['s'], 'line': source[:s_match.start()].count('\n') + 1},
                                 'line_conversion': ['line(:,3)=line(:,3).*zbase',
                                                     'line(:,4)=line(:,4).*zbase/(120*pi)',
                                                     'line(:,5)=line(:,5)./zbase/(120*pi)'],
                                 'line_rows': line_rows},
              'lines': [], 'loads': [], 'transformers': [], 'faults': [], 'source_branches': [],
              'unresolved': []}
    with zipfile.ZipFile(SLX) as archive:
        for xml_path in sorted(n for n in archive.namelist() if re.fullmatch(r'simulink/systems/system_\w+\.xml', n)):
            root = ET.fromstring(archive.read(xml_path))
            for block in root.iter('Block'):
                props = {p.get('Name'): p.text for p in block.findall('P')}
                source_block = props.get('SourceBlock') or ''
                category = next((v for k, v in CATEGORIES.items() if k in source_block), None)
                if category is None:
                    continue
                instance = block.find('InstanceData')
                raw = {p.get('Name'): p.text for p in instance.findall('P')} if instance is not None else {}
                entry = {'name': block.get('Name'), 'sid': block.get('SID'),
                         'system_xml': xml_path, 'source_block': source_block,
                         'raw': raw, 'resolved': {}, 'provenance': {'parameters': 'InstanceData/P in SLX',
                                                                  'script': str(SCRIPT.relative_to(ROOT))}}
                fields = {'lines': ['Length', 'Frequency', 'Resistances', 'Inductances', 'Capacitances'],
                          'loads': ['NominalVoltage', 'NominalFrequency', 'ActivePower', 'InductivePower', 'CapacitivePower'],
                          'transformers': ['NominalPower', 'Winding1', 'Winding2', 'Rm', 'Lm'],
                          'faults': ['SwitchTimes', 'FaultResistance', 'GroundResistance', 'SnubberResistance', 'SnubberCapacitance'],
                          'source_branches': ['Resistance', 'Inductance', 'InitialCurrent']}[category]
                for field in fields:
                    expression = raw.get(field)
                    if expression is None:
                        result['unresolved'].append({'sid': entry['sid'], 'field': field, 'reason': 'not specified in SLX instance'})
                        continue
                    try:
                        if expression.strip().lower() == 'inf':
                            raise ValueError('infinite value retained as raw expression')
                        entry['resolved'][field] = (matrix_values(expression, names, line_rows) if '[' in expression
                                                     else arithmetic(expression, names))
                    except (ValueError, SyntaxError, IndexError, ZeroDivisionError) as exc:
                        result['unresolved'].append({'sid': entry['sid'], 'field': field, 'expression': expression, 'reason': str(exc)})
                result[category].append(entry)
    result['unresolved_defaults'] = [
        {'category': 'lines', 'issue': 'SPS library internal discretization, mutual coupling implementation, and initial capacitor voltages are absent from the SLX instance'},
        {'category': 'loads', 'issue': 'LoadType=constant PQ concerns powergui Load Flow initialization only; the running block remains passive RLC. Source initialization and RLC initial states require SPS verification'},
        {'category': 'transformers', 'issue': 'D1 phase mapping, magnetizing branch placement, zero-sequence/core topology and neutral semantics require terminal tests against SPS'},
        {'category': 'faults', 'issue': 'SPS switch/snubber implementation requires runtime confirmation; raw snubber capacitance is inf'},
    ]
    return result


if __name__ == '__main__':
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data = extract()
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print({k: len(data[k]) for k in CATEGORIES.values()})
    print(f"unresolved: {len(data['unresolved'])}")
