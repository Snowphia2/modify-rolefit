# 写入设计文档到 Craft

> **最后更新**: 2025-12-04 10:40:24 (Asia/Shanghai)

根据当前对话上下文或指定的文档，将内容写入 Craft 中对应的任务子块下面。

## 输入

用户提供以下之一：

- **已有文档**：`.ai/MMDD/HHMM/*.md` 格式的设计文档路径
- **上下文总结**：要求根据当前对话内容生成设计文档

以及：

- Craft 中目标任务的描述或日期标识（如 "251204"、"继续eval的playbook设计"）

## 执行步骤

1. **获取当前时间**：使用 `date` 命令获取上海时区时间戳

   ```bash
   TZ='Asia/Shanghai' date '+%Y-%m-%d %H:%M:%S'
   # 输出示例: 2025-12-04 12:10:35
   ```

2. **Git Commit**：在写入 Craft 之前，先执行 git commit

   ```bash
   git add -A
   git commit -m "docs: 准备写入 Craft - {文档标题}"
   ```

   - 记录返回的 commit hash（短格式，如 `a1b2c3d`）

3. **准备内容**：
   - 如果是已有文档：读取 `.md` 文件内容
   - 如果是上下文总结：根据对话内容生成结构化的设计文档

4. **获取 Craft 结构**：调用 `mcp_craft_documents_list` 和 `mcp_craft_blocks_get` 获取文档结构

5. **定位或创建目标位置（三层结构）**：
    注意，这些结构本质上都应该是"+"即可折叠块。

   a. 第一层：**找到或创建日期块**（如 `251204`）
      - 在 Craft 文档根层查找日期块
      - 如不存在则创建为 `YYMMDD` 格式（如 `+ 251204`）

   b. 第二层：**找到或创建任务块**（嵌套在日期块下一级的折叠块）
      - 根据用户指定的任务描述查找
      - 如不存在则创建为 `+ HH点: {任务描述}` 格式（如 `+ 10点: Wandb 迁移`、`+ 16点: 继续eval的playbook设计`）

   c. **创建文档页面块**
      - 创建 page 类型的块
      - **位置**：该块应该作为任务块下一级的折叠块
      - **标题格式**：`📋 HHmm: {文档标题}`（如 `📋 1040: 吸引域测试系统设计`）
      - **元信息**：在文档开头添加 commit hash

   **⚠️ 关键实现细节**：

   Craft 的折叠块层级是通过 `indentationLevel` 在**平面结构**中表示的，不是嵌套的 page.content。

   **正确插入方式**：

   ```python
   # ❌ 错误：使用 pageId 会插入到 page 的子内容中
   {"pageId": "1", "position": "end"}  # 这会破坏现有结构
   
   # ✅ 正确：使用 siblingId 在平面结构中插入
   {"siblingId": "xxx", "position": "after"}
   ```

   **插入流程**：

   1. 获取根页面所有直接子块：`mcp_craft_blocks_get(id="0", maxDepth=1)`
   2. 找到目标日期块（如 id="1" 的 "251204"）
   3. 找到该日期块下**最后一个子块**（通过 indentationLevel 判断）
   4. 在最后一个子块后插入新任务块：

      ```python
      mcp_craft_blocks_add(
          blocks=[{"type": "text", "listStyle": "toggle", "indentationLevel": 1, 
                   "markdown": "  + 12点: Entrypoint 框架优化"}],
          position={"siblingId": "8", "position": "after"}
      )
      ```

   5. 在新任务块后插入文档页面块：

      ```python
      mcp_craft_blocks_add(
          blocks=[{"type": "page", "textStyle": "page", "indentationLevel": 2,
                   "listStyle": "toggle", "markdown": "    + 📋 1210: Entrypoint CLI 入口重构"}],
          position={"siblingId": "669", "position": "after"}
      )
      ```

6. **添加内容**：使用 `mcp_craft_markdown_add` 分批添加文档内容到新创建的文档页面块中
   - 第一块内容应包含元信息：`> commit: {hash} | {时间戳}`

## 输出结构（三层嵌套）

```tree
+ 251204                              ← 第1层：日期块（如不存在则创建）
  + 10点: Wandb 迁移                  ← 第2层：任务块（如不存在则创建）
    + 📋 1055: Wandb 集成迁移         ← 第3层：文档页面块（新创建）
        ├── > commit: 7b9caa4 | 2025-12-04 10:55:00   ← Git 追溯信息
        ├── 一、背景
        ├── 二、原有的 train.py 中包含完整的 wandb...
        ├── 三、架构设计
        └── ...
```

**关键点**：

- ✅ 文档页面必须通过 `siblingId` 插入，使用 `indentationLevel` 控制层级
- 日期块格式：`+ YYMMDD`（如 `+ 251204`）
- 任务块格式：`+ HH点: {任务描述}`（如 `+ 10点: Wandb 迁移`）
- 文档页面格式：`+ 📋 HHmm: {标题}`（如 `+ 📋 1055: Wandb 集成迁移`）
- **注意空格**：冒号后有空格，提高可读性

## 示例用法

- `将上述讨论总结为设计文档，写入 Craft 的 251204 任务下`
- `@.ai/1204/0950/xxx.md 更新到 Craft 里的对应任务子块下面`
- `把刚才的 env_override 机制设计写入 Craft`
- `总结这次对话，写入 Craft 新建一个今天的任务`

## 追溯能力

通过 commit hash，可以：

- `git show {hash}` - 查看当时的代码状态
- `git log --oneline | grep {hash}` - 定位提交位置
- 建立 **Craft 文档 ↔ 代码版本** 的一一对应关系
