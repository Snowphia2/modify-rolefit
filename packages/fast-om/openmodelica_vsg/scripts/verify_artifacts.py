"""Verify final run provenance and CSV integrity; this is not an equivalence test."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='final_v2')
    args = parser.parse_args()
    rows = []
    for case, stop in [('B0',20), ('F0',20), ('L5',11), ('L10',11), ('L20',11)]:
        build = ROOT / 'build' / f'network_{case}_{stop}_{args.tag}'
        out = ROOT / 'results' / f'{case}_{stop}s_{args.tag}'
        run = json.loads((build / 'run.json').read_text())
        metadata = json.loads((out / 'metadata.json').read_text())
        assert run['status'] == 'completed', (case, run['status'])
        assert metadata['status'] == 'completed', (case, metadata['status'])
        assert run['stop_s'] == stop
        assert metadata['initialization_mode'] == 'source_startup_candidate'
        assert metadata.get('event_sample_selection') == 'last raw row at repeated timestamp (right-continuous)'
        assert digest(out / 'signals.csv') == metadata['csv_sha256'], case
        assert digest(build / Path(run['result_csv']).name) == run['result_csv_sha256'], case
        snapshot = build / 'source_snapshot'
        for name, expected in run['file_sha256'].items():
            candidate = snapshot / Path(name).name
            assert candidate.is_file(), str(candidate)
            assert digest(candidate) == expected, (case, name)
        for model_file in ('Components.mo', 'Controls.mo', 'Network.mo'):
            assert digest(snapshot / model_file) == digest(ROOT / 'modelica/VSG39' / model_file), (case, model_file)
        component_sha = digest(snapshot / 'Components.mo')
        assert component_sha == digest(ROOT / 'modelica/VSG39/Components.mo'), case
        rows.append({'case': case, 'stop_s':stop, 'result_rows':run['result_rows'],
                     'component_sha256':component_sha, 'canonical_csv_sha256':metadata['csv_sha256'],
                     'omc_wall_s':run['elapsed_wall_s'],
                     'event_sample_selection': metadata.get('event_sample_selection'),
                     'artifact_integrity':'passed', 'cross_tool_equivalence':'not_assessed'})
    report = {'tag':args.tag, 'runs':rows,
              'scope':'File integrity and recorded provenance only; source initialization and SPS equivalence remain unverified.'}
    target = ROOT / 'reports/artifact_integrity.json'
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
