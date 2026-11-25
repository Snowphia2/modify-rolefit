"""260705 四阶段故障场景下的 LLM 角色驱动 stage-switched rollout 入口。"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.mw.mw_llm_stage_switched_rollout import main  # noqa: E402


if __name__ == "__main__":
    main()
