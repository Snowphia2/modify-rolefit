# 从 Craft 获取待办并执行

> **最后更新**: 2025-12-04 (Asia/Shanghai)

从 Craft 待办列表中获取未完成的任务，让用户选择一个，然后进行详细规划和执行。

## 工作流程

### 第一步：获取当前时间

```bash
TZ='Asia/Shanghai' date '+%Y-%m-%d %H:%M:%S'
# 输出示例: 2025-12-04 12:10:35
```

提取当前日期的 YYMMDD 格式（如 `251204`）用于查找今日任务。

### 第二步：获取 Craft 文档结构

1. **获取文档列表**：

```python
mcp_craft_documents_list()
```

找到目标文档（通常是 "2507多智能体RL" 或用户指定的文档）。

2. **获取文档的所有块**：

```python
mcp_craft_blocks_get(id="0", maxDepth=3)
```

注意：需要设置 `maxDepth=3` 以获取三层结构（日期块 → 任务块 → 子内容）。

### 第三步：解析待办事项

从获取的块结构中提取待办事项，筛选规则：

**识别待办任务**：
- 第一层：日期块（如 `+ 251204`，`+ 251203`）
- 第二层：任务块（如 `+ 10点: Wandb 迁移`，`+ 16点: 继续eval的playbook设计`）
- 通过 `listStyle: "toggle"` 和 `indentationLevel` 判断层级

**优先级排序**：
1. 今日任务（匹配当前 YYMMDD）优先级最高
2. 历史未完成任务（早于今日的日期块）按日期倒序
3. 未来计划任务（晚于今日的日期块）优先级最低

**过滤已完成任务**：
- 跳过标题中包含 `✅`、`[完成]`、`[已完成]`、`[DONE]` 的任务
- 跳过 `listStyle: "checked"` 的任务

### 第四步：展示任务列表

将待办事项格式化展示给用户，包含以下信息：

```
找到 X 个待办事项：

【今日任务】(251204)
  1. [10点] Wandb 迁移
  2. [16点] 继续eval的playbook设计

【历史未完成】
  3. [251203-14点] MultiWalker Metric 重构
  4. [251201-09点] Override 系统优化

【未来计划】
  5. [251205-11点] Basin of Attraction 实验设计

请选择要执行的任务编号 (1-5)：
```

### 第五步：用户选择

等待用户输入任务编号（1-N）。

**输入验证**：
- 必须是有效的数字
- 必须在范围内（1 到任务总数）

### 第六步：任务详情展示

展示选中任务的详细信息：

```markdown
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 选中任务：16点: 继续eval的playbook设计
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📅 日期：251204 (今日)
⏰ 时间：16点
🔗 Craft Block ID: {block_id}

【任务下已有内容】
  - 📋 1610: Playbook 系统架构设计
  - 📋 1625: Event 触发机制优化
  
【当前状态】未开始 / 进行中 / 待优化

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 第七步：生成执行计划

基于任务信息，分析并生成详细的执行计划：

**规划维度**：

1. **现状诊断**（Bug 现象层）
   - 分析任务的背景和动机
   - 识别要解决的具体问题

2. **架构分析**（架构本质层）
   - 梳理相关代码模块
   - 识别设计模式和架构约束
   - 找出潜在的系统性问题

3. **哲学思考**（代码哲学层）
   - 探索问题的本质
   - 思考设计原则和美学
   - 寻找优雅的解决方案

4. **具体步骤**（实施层）
   - 拆解为可执行的子任务
   - 估算每个步骤的工作量
   - 标注关键依赖和风险点

**输出格式**：

```markdown
## 🎯 任务执行计划

### 一、现状诊断
<!-- 当前痛点、背景、为什么要做 -->

### 二、架构分析
<!-- 涉及的模块、设计约束、系统性问题 -->

### 三、哲学思考
<!-- 本质规律、设计美学、优雅的方向 -->

### 四、实施步骤

#### 步骤 1：XXX (预计 30min)
- [ ] 子任务 1.1
- [ ] 子任务 1.2

#### 步骤 2：XXX (预计 1h)
- [ ] 子任务 2.1
- [ ] 子任务 2.2

...

### 五、验证标准
<!-- 如何判断任务完成？质量标准是什么？ -->

### 六、风险与依赖
<!-- 可能遇到的问题、需要的前置条件 -->
```

### 第八步：询问执行确认

展示计划后询问用户：

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
执行计划已生成，请选择：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. 立即开始执行（会创建 todo list）
2. 先将计划写入 Craft（格式：📋 HHmm: {任务标题}）
3. 修改计划后再执行
4. 取消，返回任务列表

请选择 (1-4)：
```

### 第九步：执行分支

#### 分支 1：立即开始执行

1. **创建 Todo List**：

   使用 `todo_write` 工具创建待办列表：

   ```python
   todo_write(
       merge=False,
       todos=[
           {"id": "task-1-1", "content": "子任务 1.1", "status": "pending"},
           {"id": "task-1-2", "content": "子任务 1.2", "status": "pending"},
           ...
       ]
   )
   ```

2. **开始执行第一个子任务**：

   - 将第一个 todo 标记为 `in_progress`
   - 根据子任务描述执行相应操作（读文件、搜索代码、编写代码等）

3. **循环执行**：

   - 完成一个子任务后标记为 `completed`
   - 自动开始下一个 `pending` 任务
   - 直到所有任务完成或遇到需要用户决策的点

#### 分支 2：写入 Craft

1. **生成文档内容**：

   将执行计划格式化为 Markdown 文档

2. **调用 sync-doc-to-craft 流程**：

   - 获取当前时间戳
   - 执行 git commit
   - 在对应任务块下创建新的文档页面块
   - 标题格式：`📋 HHmm: {从任务标题提取或生成}`
   - 添加元信息：`> commit: {hash} | {时间戳}`
   - 写入计划内容

3. **返回选择菜单**：

   写入完成后，再次询问用户是否要开始执行

#### 分支 3：修改计划

展示可编辑的计划摘要，询问用户：

```
请描述您想如何修改计划：
（例如："跳过步骤2"、"增加单元测试"、"先重构再实现"）
```

根据用户反馈调整计划，然后重新展示第八步的选择菜单。

#### 分支 4：取消

返回第四步的任务列表，让用户重新选择。

## 🎨 实现细节（Linus 品味检查）

### 消除特殊情况

**❌ 坏品味**：

```python
if task.is_today():
    priority = 1
elif task.is_past():
    priority = 2
elif task.is_future():
    priority = 3
else:
    priority = 4  # 特殊情况：无日期
```

**✅ 好品味**：

```python
@dataclass
class Task:
    date: str  # YYMMDD format
    
    def priority_key(self, today: str) -> tuple[int, str]:
        """排序键：(优先级, 日期倒序)"""
        if self.date == today:
            return (0, self.date)
        if self.date < today:
            return (1, self.date)
        return (2, self.date)

# 使用：统一排序逻辑，边界情况自然融入
tasks.sort(key=lambda t: t.priority_key(today))
```

### 类型安全的数据结构

**✅ 使用 dataclass**：

```python
@dataclass
class CraftTask:
    """Craft 任务数据"""
    block_id: str
    date: str        # YYMMDD
    time: str        # HH点
    title: str       # 任务描述
    children: list["CraftBlock"]  # 子内容
    is_completed: bool
    
    @property
    def display_name(self) -> str:
        """显示名称：[时间] 标题"""
        return f"[{self.time}] {self.title}"
    
    @property
    def full_display_name(self) -> str:
        """完整显示名称（含日期）：[日期-时间] 标题"""
        return f"[{self.date}-{self.time}] {self.title}"

@dataclass
class CraftBlock:
    """Craft 块数据"""
    id: str
    type: str
    markdown: str
    indentationLevel: int
    listStyle: str | None = None
```

### 函数职责单一化

每个函数只做一件事：

```python
def fetch_craft_blocks(doc_id: str) -> list[CraftBlock]:
    """获取 Craft 文档的所有块"""
    pass

def parse_tasks(blocks: list[CraftBlock]) -> list[CraftTask]:
    """从块列表中解析任务"""
    pass

def filter_incomplete_tasks(tasks: list[CraftTask]) -> list[CraftTask]:
    """过滤未完成任务"""
    pass

def prioritize_tasks(tasks: list[CraftTask], today: str) -> list[CraftTask]:
    """按优先级排序任务"""
    pass

def display_task_list(tasks: list[CraftTask], today: str) -> None:
    """展示任务列表"""
    pass

def prompt_task_selection(tasks: list[CraftTask]) -> CraftTask:
    """提示用户选择任务"""
    pass

def generate_execution_plan(task: CraftTask) -> ExecutionPlan:
    """生成任务执行计划"""
    pass
```

### 避免深度嵌套

**❌ 坏品味**（超过 3 层缩进）：

```python
def parse_blocks(blocks):
    result = []
    for block in blocks:
        if block.type == "text":
            if block.listStyle == "toggle":
                if block.indentationLevel == 1:
                    # 太深了！
                    pass
```

**✅ 好品味**（提前返回、提取函数）：

```python
def parse_blocks(blocks: list[CraftBlock]) -> list[CraftTask]:
    return [
        task
        for block in blocks
        if (task := try_parse_task_block(block)) is not None
    ]

def try_parse_task_block(block: CraftBlock) -> CraftTask | None:
    """尝试将块解析为任务，失败返回 None"""
    if block.type != "text":
        return None
    if block.listStyle != "toggle":
        return None
    if block.indentationLevel != 1:
        return None
    
    return CraftTask(...)  # 简单、直白
```

## 📋 示例用法

直接调用命令：

```
从 Craft 获取待办并开始执行
```

或者简化版：

```
开始今天的工作
```

## 🔧 技术依赖

- **MCP Craft 工具**：
  - `mcp_craft_documents_list()`
  - `mcp_craft_blocks_get(id, maxDepth)`
  - `mcp_craft_blocks_add(blocks, position)`
  - `mcp_craft_markdown_add(markdown, pageId)`

- **Cursor 工具**：
  - `todo_write(merge, todos)`
  - `mcp_Time-MCP_current_time(format, timezone)`

- **文件操作**：
  - `write()` - 创建临时规划文档
  - `run_terminal_cmd()` - Git 操作

## ⚠️ 注意事项

1. **Craft 块结构是平面的**：
   - 通过 `indentationLevel` 表示层级
   - 使用 `siblingId` 插入，不要用 `pageId`

2. **任务识别的健壮性**：
   - 兼容各种格式：`10点:`、`10点：`、`10：`
   - 兼容已完成标记：`✅`、`[完成]`、`[已完成]`

3. **避免重复创建 Todo**：
   - 检查当前是否已有未完成的 todo list
   - 如有，询问用户是覆盖还是追加

4. **执行中的容错**：
   - 随时可以中断（Ctrl+C）
   - 自动保存当前进度到 todo list
   - 下次可以从中断点继续

## 🎯 执行原则

> 代码是写给人看的，只是顺便让机器可以运行。

1. **简洁执念**：每个函数不超过 20 行
2. **好品味**：消除所有特殊情况
3. **实用主义**：先写能跑的最简单实现
4. **类型安全**：全程使用 dataclass
5. **三层穿梭**：现象 → 本质 → 哲学 → 现象

---

> "让数据像河流一样单向流动，  
> 让逻辑像诗句一样简洁明快，  
> 让架构像音乐一样和谐统一。"




