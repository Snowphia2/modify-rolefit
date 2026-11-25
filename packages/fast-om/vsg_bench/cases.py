"""Pinned MATPOWER cases, parsed as data without executing MATLAB code.

The only supported post-table transformations are explicit case33bw units.
Open branches remain in the source table; dynamic builders choose their topology.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parent/'data/matpower'


@dataclass(frozen=True)
class PowerFlowCase:
    name: str
    base_mva: float
    bus: np.ndarray
    gen: np.ndarray
    branch: np.ndarray
    source_sha256: str
    source_url: str
    source_commit: str
    conversions: tuple[str, ...]

    def __post_init__(self):
        for name in ('bus','gen','branch'):
            value = np.array(getattr(self,name), dtype=float, copy=True)
            if value.ndim != 2 or not np.isfinite(value).all():
                raise ValueError('Case tables must be finite rectangular numerical data')
            value.flags.writeable = False
            object.__setattr__(self,name,value)
        n = len(self.bus)
        if not np.array_equal(self.bus[:,0], np.arange(1,n+1)):
            raise ValueError('Case loader requires contiguous one-based bus identifiers')
        for identifiers in (self.gen[:,0], self.branch[:,:2].ravel()):
            if np.any(identifiers != identifiers.astype(int)) or np.any((identifiers<1)|(identifiers>n)):
                raise ValueError('Case table refers to an invalid bus identifier')

    def mutable_tables(self) -> dict:
        return {name: getattr(self,name).copy() for name in ('bus','gen','branch')}

    def metadata(self) -> dict:
        return dict(name=self.name,base_mva=self.base_mva,buses=len(self.bus),
                    source_generators=len(self.gen),source_branches=len(self.branch),
                    closed_source_branches=int((self.branch[:,10] != 0).sum()),
                    load_mw=float(self.bus[:,2].sum()),load_mvar=float(self.bus[:,3].sum()),
                    conversions=list(self.conversions),source_sha256=self.source_sha256,
                    source_url=self.source_url,source_commit=self.source_commit,
                    scope='power_flow_data_not_a_dynamic_VSG_map')


def load_matpower_case(name: str) -> PowerFlowCase:
    if name not in {'case33bw','case9','case39'}:
        raise ValueError('Unknown pinned MATPOWER case')
    manifest = json.loads((ROOT/'manifest.json').read_text())
    record = next(r for r in manifest['files'] if r['name'] == name+'.m')
    data = (ROOT/(name+'.m')).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != record['sha256']:
        raise ValueError('Pinned MATPOWER case source hash differs')
    # Strip comments before parsing tables: comments can contain brackets and
    # references that are not executable numerical case entries.
    text = '\n'.join(line.split('%',1)[0] for line in data.decode().splitlines())
    base = float(re.search(r'mpc\.baseMVA\s*=\s*([0-9.eE+-]+)\s*;',text).group(1))
    tables = {}
    for key in ('bus','gen','branch'):
        body = re.search(rf'mpc\.{key}\s*=\s*\[(.*?)\];',text,re.S).group(1)
        rows = [row.split() for row in body.split(';') if row.strip()]
        tables[key] = np.array([[float(v) for v in row] for row in rows])
    conversions = ()
    if name == 'case33bw':
        # The official file stores demands in kW/kVAr and line R/X in ohms,
        # then executes these conversions after the numeric tables.
        tables['bus'][:,2:4] /= 1000.
        zbase_ohm = tables['bus'][0,9]**2/base
        tables['branch'][:,2:4] /= zbase_ohm
        conversions = ('demand_kW_kVAr_to_MW_MVAr','branch_ohm_to_pu_on_case_voltage_and_MVA')
    return PowerFlowCase(name,base,**tables,source_sha256=digest,source_url=record['url'],
                         source_commit=manifest['commit'],conversions=conversions)
