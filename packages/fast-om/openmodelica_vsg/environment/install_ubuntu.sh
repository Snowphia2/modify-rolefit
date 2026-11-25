#!/usr/bin/env bash
set -euo pipefail
# Ubuntu 22.04 amd64; run with privileges sufficient for apt.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
. /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_CODENAME" == jammy ]]
[[ "$(dpkg --print-architecture)" == amd64 ]]
command -v uv >/dev/null || { printf "%s\n" "uv is required before running this installer" >&2; exit 1; }
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl gnupg
curl -fsSL https://build.openmodelica.org/apt/openmodelica.asc -o /tmp/vsg-openmodelica.asc
gpg --batch --yes --dearmor -o /usr/share/keyrings/openmodelica-keyring.gpg /tmp/vsg-openmodelica.asc
printf '%s\n' 'deb [arch=amd64 signed-by=/usr/share/keyrings/openmodelica-keyring.gpg] https://build.openmodelica.org/apt jammy release' > /etc/apt/sources.list.d/openmodelica.list
apt-get update
apt-get install -y --no-install-recommends omc=1.27.1-1
uv venv "$PROJECT_ROOT/.venv" --python 3.12
uv pip sync --python "$PROJECT_ROOT/.venv/bin/python" "$PROJECT_ROOT/openmodelica_vsg/environment/requirements.lock"
printf '%s\n' 'updatePackageIndex();' 'installPackage(Modelica, "4.1.0", exactMatch=true);' 'getErrorString();' > /tmp/vsg-install-msl.mos
omc /tmp/vsg-install-msl.mos
"$PROJECT_ROOT/.venv/bin/python" "$PROJECT_ROOT/openmodelica_vsg/scripts/check_environment.py"
