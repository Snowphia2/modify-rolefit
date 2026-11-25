"""Compare frozen duration scans without granting native CCT qualification."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .specs import ScenarioSpec
from .validate import compare
from .experiment import write_json,digest


def compare_scans(coarse: Path,fine: Path,output: Path,frequency_hz: float=.001,
                  angle_deg: float=.1,contact_time_s: float=.00011):
    coarse=coarse.resolve();fine=fine.resolve();output=output.resolve()
    reports=[json.loads((root/'frontier.json').read_text()) for root in (coarse,fine)]
    c,f=reports
    templates=[ScenarioSpec.from_dict(report['template']) for report in reports]
    left,right=(spec.to_dict() for spec in templates)
    left.pop('integration_s');right.pop('integration_s')
    if left!=right:raise ValueError('Frontier physical templates differ')
    if templates[1].integration_s>=templates[0].integration_s:
        raise ValueError('Fine frontier must use a strictly smaller integration step')
    if c['checkpoint_sha256']!=f['checkpoint_sha256'] or c['controller']!=f['controller']:
        raise ValueError('Frontier frozen controller identity differs')
    if c['outcome_field']!=f['outcome_field']:raise ValueError('Frontier outcome definitions differ')
    durations=[[row['duration_command_s'] for row in report['scenarios']] for report in reports]
    if durations[0]!=durations[1]:raise ValueError('Frontier duration grids differ')
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for index,(a,b) in enumerate(zip(c['scenarios'],f['scenarios'])):
        row=dict(duration_command_s=a['duration_command_s'],coarse_passed=a['passed'],fine_passed=b['passed'],
            precision_sensitive=a['status']=='scored' and b['status']=='scored' and a['passed']!=b['passed'])
        if a['status']!='scored' or b['status']!='scored':
            row.update(status='unavailable_invalid_scan_case',numerical_comparison_passed=False)
        else:
            try:
                paths=[Path(item['artifact']) if 'artifact' in item else root/item['scenario_id']
                    for root,item in ((coarse,a),(fine,b))]
                for path,item in zip(paths,(a,b)):
                    result=json.loads((path/'result.json').read_text())
                    for field in ('survived','recovered','safety_pass','end_s'):
                        if result[field]!=item[field]:raise ValueError('Frontier row differs from saved result')
                gate=compare(paths[1],paths[0],output/f'gate_{index}.json',frequency_hz,angle_deg,contact_time_s)
                row.update(status='compared',gate=gate,gate_sha256=digest(output/f'gate_{index}.json'),
                    numerical_comparison_passed=bool(gate['passed'] and not row['precision_sensitive']))
            except Exception as error:
                row.update(status='comparison_invalid',numerical_comparison_passed=False,
                    error_type=type(error).__name__,error=str(error))
        rows.append(row)
    fields=('continuous_through_s','maximum_tested_pass_s','first_failure_s','upper_scan_passed',
        'nonmonotonic','boundary_kind','exact_CCT_claim')
    result=dict(coarse=str(coarse),fine=str(fine),
        inputs_sha256={str(root/'frontier.json'):digest(root/'frontier.json') for root in (coarse,fine)},
        controller=c['controller'],checkpoint_sha256=c['checkpoint_sha256'],
        coarse_integration_s=templates[0].integration_s,fine_integration_s=templates[1].integration_s,
        numerical_comparison_passed=bool(rows and all(row['numerical_comparison_passed'] for row in rows)),
        precision_sensitive=any(row['precision_sensitive'] for row in rows),
        comparison_invalid_count=sum(row['status']!='compared' for row in rows),
        coarse_boundary={key:c[key] for key in fields},fine_boundary={key:f[key] for key in fields},
        recommended_reporting_scan='fine',numerical_qualification_complete=False,exact_CCT_claim=False,
        scope='coarse_fine_frozen_scan_comparison_requires_independent_native_gate_for_final_boundary',cases=rows)
    write_json(output/'comparison.json',result);return result


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('coarse',type=Path);parser.add_argument('fine',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=compare_scans(args.coarse,args.fine,args.output)
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
    if not result['numerical_comparison_passed']:raise SystemExit(1)


if __name__=='__main__':main()
