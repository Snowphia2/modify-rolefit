# 已实现环境一览

本仓库目前已实现并可运行的环境如下（仅列实现落地的部分）：

| EnvId | harl_name | 位置 | 说明 |
|---|---|---|---|
| PETTINGZOO_MW | pettingzoo_mw | `framework/envs/multiwalker/` | 主要参考环境，组件最完整 |
| MAPDN | mapdn | `framework/envs/mapdn/` | 电力调度场景 |
| SUMO | sumo | `framework/envs/sumo/` | 交通控制场景 |
| OVERCOOKED | overcooked | `framework/envs/overcooked/` | 厨房协作场景 |

> 说明：EnvId 中存在占位项（如 SMAC/MAMUJOCO 等），此处不列。

## 统一实现路径

每个环境都遵循相同结构：

```text
framework/envs/<env>/
  harl/     # 原始接口层
  mmarl/    # Hook 扩展层（events/metrics/playbooks/config）
```

对应入口类在 `EnvId` 的 interface_factory 中统一注册。

下一步详见：

- `docs/envs/multiwalker.md`
- `docs/envs/mapdn.md`
- `docs/envs/sumo.md`
- `docs/envs/overcooked.md`
