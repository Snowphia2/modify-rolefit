"""Runner for on-policy MA algorithms."""

import numpy as np
import torch
from harl.runners.on_policy_base_runner import OnPolicyBaseRunner


class OnPolicyMARunner(OnPolicyBaseRunner):
    """Runner for on-policy MA algorithms."""

    def train(self):
        """Training procedure for MAPPO."""
        actor_train_infos = []

        # compute advantages
        if self.value_normalizer is not None:
            advantages = self.critic_buffer.returns[
                :-1
            ] - self.value_normalizer.denormalize(self.critic_buffer.value_preds[:-1])
        else:
            advantages = (
                self.critic_buffer.returns[:-1] - self.critic_buffer.value_preds[:-1]
            )

        # normalize advantages for FP
        if self.state_type == "FP":
            active_masks_collector = [
                self.actor_buffer[i].active_masks for i in range(self.num_agents)
            ]
            active_masks_array = np.stack(active_masks_collector, axis=2)
            advantages_copy = advantages.copy()
            advantages_copy[active_masks_array[:-1] == 0.0] = np.nan
            mean_advantages = np.nanmean(advantages_copy)
            std_advantages = np.nanstd(advantages_copy)
            advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

            # region agent log - 调试
            try:
                import json as _json
                import time as _time

                _adv = advantages
                _adv_min = float(np.nanmin(_adv))
                _adv_max = float(np.nanmax(_adv))
                _adv_mean = float(np.nanmean(_adv))
                _adv_std = float(np.nanstd(_adv))
                _adv_zero = int(np.sum(_adv == 0))
                _adv_size = int(_adv.size)
                with open(
                    "/root/proj/2507-multiwalker-harl/.cursor/debug.log", "a"
                ) as _f:
                    _f.write(
                        _json.dumps(
                            {
                                "sessionId": "debug-session",
                                "runId": "pre-fix",
                                "hypothesisId": "H1",
                                "location": "on_policy_ma_runner.py:train:advantages_post_norm",
                                "message": "advantages 统计（归一化后）",
                                "data": {
                                    "state_type": self.state_type,
                                    "adv_min": _adv_min,
                                    "adv_max": _adv_max,
                                    "adv_mean": _adv_mean,
                                    "adv_std": _adv_std,
                                    "adv_zero": _adv_zero,
                                    "adv_size": _adv_size,
                                },
                                "timestamp": int(_time.time() * 1000),
                            }
                        )
                        + "\n"
                    )
            except Exception:
                pass
            # endregion agent log - 调试

        # update actors
        if self.share_param:
            actor_train_info = self.actor[0].share_param_train(
                self.actor_buffer, advantages.copy(), self.num_agents, self.state_type
            )
            for _ in torch.randperm(self.num_agents):
                actor_train_infos.append(actor_train_info)
        else:
            for agent_id in range(self.num_agents):
                if self.state_type == "EP":
                    actor_train_info = self.actor[agent_id].train(
                        self.actor_buffer[agent_id], advantages.copy(), "EP"
                    )
                elif self.state_type == "FP":
                    actor_train_info = self.actor[agent_id].train(
                        self.actor_buffer[agent_id],
                        advantages[:, :, agent_id].copy(),
                        "FP",
                    )
                actor_train_infos.append(actor_train_info)

        # update critic
        critic_train_info = self.critic.train(self.critic_buffer, self.value_normalizer)

        return actor_train_infos, critic_train_info
