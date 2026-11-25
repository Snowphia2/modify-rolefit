"""MultiWalker 论文式统一协同调度（单 LLM 提案 + 规则投票）。"""

from .manager import ConsensusScheduleOutput, MWConsensusScheduler

__all__ = ["ConsensusScheduleOutput", "MWConsensusScheduler"]
