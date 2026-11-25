from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


OUT_PATH = Path("/root/2512-mmarl/RoleFit论文汇报_初稿.pptx")
REF_PATH = Path("/root/2512-mmarl/博资考.pptx")

SLIDE_W = 12192000
SLIDE_H = 6858000

NAVY = RGBColor(12, 32, 64)
NAVY_2 = RGBColor(23, 55, 94)
TEAL = RGBColor(33, 179, 166)
TEAL_2 = RGBColor(120, 219, 208)
GOLD = RGBColor(245, 184, 65)
INK = RGBColor(31, 41, 55)
MUTED = RGBColor(92, 103, 125)
BG = RGBColor(245, 247, 250)
WHITE = RGBColor(255, 255, 255)
PALE = RGBColor(231, 245, 243)
PALE_2 = RGBColor(230, 238, 248)
RED = RGBColor(221, 87, 70)

FONT_CN = "Microsoft YaHei"
FONT_EN = "Aptos"


def set_text_style(run, size, color, *, bold=False, font=FONT_CN):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_bg(slide, color=BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_top_band(slide, accent=TEAL):
    band = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE, 0, 0, SLIDE_W, Inches(0.34)
    )
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()

    bar = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(9.2), 0, Inches(0.8), Inches(0.34)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()


def add_footer(slide, page_no):
    tb = slide.shapes.add_textbox(Inches(0.45), Inches(7.05), Inches(9.0), Inches(0.25))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "RoleFit: 角色配置驱动的多智能体长期稳定控制"
    set_text_style(r, 10, MUTED)
    p.alignment = PP_ALIGN.LEFT

    num = slide.shapes.add_textbox(Inches(12.65), Inches(7.01), Inches(0.35), Inches(0.28))
    p = num.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = str(page_no)
    set_text_style(r, 11, NAVY, bold=True, font=FONT_EN)


def add_title(slide, section, title, subtitle=None):
    tag = slide.shapes.add_textbox(Inches(0.55), Inches(0.56), Inches(1.0), Inches(0.38))
    p = tag.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = section
    set_text_style(r, 18, TEAL, bold=True, font=FONT_EN)

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.92), Inches(10.9), Inches(0.7))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = title
    set_text_style(r, 28, INK, bold=True)

    if subtitle:
        st = slide.shapes.add_textbox(Inches(0.58), Inches(1.55), Inches(10.2), Inches(0.42))
        p = st.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = subtitle
        set_text_style(r, 13, MUTED)


def add_center_quote(slide, text, top, width=11.5):
    box = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(top), Inches(width), Inches(0.62)
    )
    box.fill.solid()
    box.fill.fore_color.rgb = PALE
    box.line.color.rgb = TEAL_2
    box.line.width = Pt(1.2)

    tb = slide.shapes.add_textbox(Inches(0.98), Inches(top + 0.08), Inches(width - 0.45), Inches(0.35))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    set_text_style(r, 16, NAVY, bold=True)


def add_bullet_box(slide, left, top, width, height, title, bullets, accent=TEAL, fill_color=WHITE):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = accent
    shape.line.width = Pt(1.5)

    cap = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        Inches(left + 0.22),
        Inches(top - 0.16),
        Inches(1.9),
        Inches(0.36),
    )
    cap.fill.solid()
    cap.fill.fore_color.rgb = accent
    cap.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.34), Inches(top - 0.12), Inches(1.5), Inches(0.24))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    set_text_style(r, 12, WHITE, bold=True)

    body = slide.shapes.add_textbox(Inches(left + 0.28), Inches(top + 0.28), Inches(width - 0.52), Inches(height - 0.36))
    tf = body.text_frame
    tf.word_wrap = True
    for idx, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = bullet
        p.level = 0
        p.space_after = Pt(6)
        p.bullet = True
        for run in p.runs:
            set_text_style(run, 16, INK)


def add_stat_pill(slide, left, top, width, title, value, accent):
    pill = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(1.1)
    )
    pill.fill.solid()
    pill.fill.fore_color.rgb = WHITE
    pill.line.color.rgb = accent
    pill.line.width = Pt(1.6)

    tb1 = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.18), Inches(width - 0.36), Inches(0.3))
    p = tb1.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    set_text_style(r, 13, MUTED, bold=True)

    tb2 = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.46), Inches(width - 0.32), Inches(0.4))
    p = tb2.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = value
    set_text_style(r, 24, accent, bold=True, font=FONT_EN)


def add_flow_card(slide, left, top, width, height, title, lines, accent, number=None):
    card = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = accent
    card.line.width = Pt(2)

    if number is not None:
        dot = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.OVAL, Inches(left - 0.14), Inches(top - 0.12), Inches(0.42), Inches(0.42)
        )
        dot.fill.solid()
        dot.fill.fore_color.rgb = accent
        dot.line.fill.background()
        tb = slide.shapes.add_textbox(Inches(left - 0.1), Inches(top - 0.085), Inches(0.34), Inches(0.24))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(number)
        set_text_style(r, 12, WHITE, bold=True, font=FONT_EN)

    title_box = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.18), Inches(width - 0.44), Inches(0.34))
    p = title_box.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = title
    set_text_style(r, 17, INK, bold=True)

    body = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.58), Inches(width - 0.44), Inches(height - 0.74))
    tf = body.text_frame
    tf.word_wrap = True
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = line
        p.level = 0
        p.space_after = Pt(5)
        for run in p.runs:
            set_text_style(run, 13.5, MUTED)


def add_arrow(slide, left, top, width=0.7, height=0.28, color=TEAL):
    arrow = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.CHEVRON, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = color
    arrow.line.fill.background()


def add_three_mode_cards(slide):
    cards = [
        ("Balanced Control", "贡献者充足\n系统接近稳态\n兼顾任务与基本稳定", TEAL),
        ("Redistribution Control", "部分节点受限\n其余节点承担补偿\n强调控制负担重分配", GOLD),
        ("Stabilization Control", "稳定性明显恶化\n优先安全与稳态恢复\n允许牺牲短期效率", RED),
    ]
    for idx, (title, body, color) in enumerate(cards):
        left = 0.7 + idx * 4.1
        card = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(left), Inches(2.1), Inches(3.55), Inches(1.75)
        )
        card.fill.solid()
        card.fill.fore_color.rgb = WHITE
        card.line.color.rgb = color
        card.line.width = Pt(1.8)

        stripe = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(left), Inches(2.1), Inches(3.55), Inches(0.18)
        )
        stripe.fill.solid()
        stripe.fill.fore_color.rgb = color
        stripe.line.fill.background()

        tb1 = slide.shapes.add_textbox(Inches(left + 0.18), Inches(2.34), Inches(3.2), Inches(0.32))
        p = tb1.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = title
        set_text_style(r, 16, INK, bold=True, font=FONT_EN)

        tb2 = slide.shapes.add_textbox(Inches(left + 0.24), Inches(2.78), Inches(3.04), Inches(0.76))
        tf = tb2.text_frame
        tf.word_wrap = True
        for line_idx, line in enumerate(body.split("\n")):
            p = tf.paragraphs[0] if line_idx == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            p.text = line
            for run in p.runs:
                set_text_style(run, 13.5, MUTED)


def make_title_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, NAVY)

    band = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.65), Inches(0.9), Inches(0.1), Inches(4.8)
    )
    band.fill.solid()
    band.fill.fore_color.rgb = TEAL
    band.line.fill.background()

    circle = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.OVAL, Inches(10.5), Inches(0.6), Inches(2.1), Inches(2.1)
    )
    circle.fill.solid()
    circle.fill.fore_color.rgb = TEAL
    circle.fill.transparency = 0.2
    circle.line.fill.background()

    circle2 = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.OVAL, Inches(9.7), Inches(4.7), Inches(3.0), Inches(1.9)
    )
    circle2.fill.solid()
    circle2.fill.fore_color.rgb = WHITE
    circle2.fill.transparency = 0.9
    circle2.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(1.0), Inches(1.0), Inches(8.7), Inches(2.5))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Horses for Courses"
    set_text_style(r, 28, TEAL_2, bold=True, font=FONT_EN)

    p = tf.add_paragraph()
    r = p.add_run()
    r.text = "基于角色配置的多智能体长期稳定控制"
    set_text_style(r, 30, WHITE, bold=True)

    p = tf.add_paragraph()
    p.space_before = Pt(8)
    r = p.add_run()
    r.text = "Role-Configuration-Driven Long-Horizon Stable Control for Multi-Agent Systems"
    set_text_style(r, 18, RGBColor(215, 223, 233), font=FONT_EN)

    tb2 = slide.shapes.add_textbox(Inches(1.02), Inches(4.2), Inches(6.3), Inches(1.2))
    tf = tb2.text_frame
    items = [
        "研究背景：为什么长期稳定控制是核心问题",
        "研究问题：现有 MARL 在动态控制重点切换上的不足",
        "研究方法：RoleFit 的角色识别、模式推理与策略切换",
        "研究结果：在电网、交通、协作机器人中的稳定性提升",
    ]
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = item
        p.bullet = True
        p.space_after = Pt(7)
        for run in p.runs:
            set_text_style(run, 15, WHITE)

    foot = slide.shapes.add_textbox(Inches(1.02), Inches(6.48), Inches(4.5), Inches(0.3))
    p = foot.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "论文汇报初稿 | 10 分钟版本"
    set_text_style(r, 12, RGBColor(188, 201, 218))


def make_background_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_top_band(slide)
    add_title(slide, "01", "研究背景：为什么关注长期稳定性", "真实协作系统的难点，不是“一次做对”，而是“长期做稳”。")
    add_center_quote(slide, "长期稳定控制要求系统在扰动、负载变化和能力退化下，持续保持可接受运行区间。", 2.0)
    add_bullet_box(
        slide,
        0.65,
        2.95,
        3.8,
        3.25,
        "应用场景",
        ["电网电压控制：持续调节电压与潮流", "交通信号控制：在需求波动下维持路网通行", "协作机器人运输：在干扰下保持姿态与协同"],
        accent=TEAL,
    )
    add_bullet_box(
        slide,
        4.7,
        2.95,
        3.8,
        3.25,
        "现实难点",
        ["长期运行中，局部扰动会通过协作与耦合逐步传播", "节点能力和调节余量会随时间变化", "系统需要在效率与安全之间动态调整控制重点"],
        accent=GOLD,
    )
    add_bullet_box(
        slide,
        8.75,
        2.95,
        3.8,
        3.25,
        "研究意义",
        ["比短回合成功率更贴近真实工业需求", "强调稳态保持、偏离抑制与恢复能力", "为智能体系统的长期可靠运行提供方法基础"],
        accent=NAVY_2,
    )
    add_footer(slide, 1)


def make_problem_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_top_band(slide, GOLD)
    add_title(slide, "02", "研究问题：现有方法缺什么", "核心问题：如何根据团队当前的角色配置，选择最合适的控制模式？")
    add_bullet_box(
        slide,
        0.8,
        2.1,
        5.35,
        3.9,
        "现有研究主要关注",
        ["回报、成功率、协作效率等任务表现", "固定控制目标下的策略最优化", "从局部观测直接映射到动作的单一策略范式"],
        accent=PALE_2,
        fill_color=WHITE,
    )
    add_bullet_box(
        slide,
        6.45,
        2.1,
        5.35,
        3.9,
        "长期稳定控制的新挑战",
        ["智能体的功能贡献会随时间与扰动条件变化", "同样的局部状态，不同拓扑位置可能需要不同响应", "单一策略难以同时兼顾效率、补偿与稳定优先"],
        accent=GOLD,
        fill_color=WHITE,
    )
    add_center_quote(slide, "论文把问题从“如何学一个通用策略”转向“何时采用哪种控制策略”。", 6.25, width=11.0)
    add_footer(slide, 2)


def make_method_overview_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_top_band(slide, TEAL)
    add_title(slide, "03", "研究方法 I：RoleFit 整体框架", "RoleFit = 角色识别 + 模式推理 + 策略切换")
    add_flow_card(slide, 0.75, 2.4, 2.6, 2.1, "输入证据", ["局部观测", "动作执行效果", "邻域耦合与稳定性上下文"], TEAL, number=1)
    add_arrow(slide, 3.5, 3.18)
    add_flow_card(slide, 4.0, 2.4, 2.6, 2.1, "角色识别", ["Primary Contributor", "Compensatory Contributor", "Limited Contributor"], GOLD, number=2)
    add_arrow(slide, 6.75, 3.18)
    add_flow_card(slide, 7.25, 2.4, 2.6, 2.1, "模式推理", ["Balanced", "Redistribution", "Stabilization"], NAVY_2, number=3)
    add_arrow(slide, 10.0, 3.18)
    add_flow_card(slide, 10.45, 2.4, 2.15, 2.1, "执行控制", ["调用对应预训练策略", "输出连续低层动作"], RED, number=4)

    add_bullet_box(
        slide,
        1.0,
        5.15,
        11.0,
        1.55,
        "设计要点",
        ["LLM 负责高层结构化判断，不直接生成控制动作；低层动作仍由训练好的策略网络执行，因此兼顾推理能力与控制稳定性。"],
        accent=TEAL,
        fill_color=PALE,
    )
    add_footer(slide, 3)


def make_role_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_top_band(slide, TEAL)
    add_title(slide, "04", "研究方法 II：从局部证据识别功能角色", "角色不是身份标签，而是智能体在当前时刻的功能定位。")
    add_bullet_box(
        slide,
        0.7,
        2.15,
        5.55,
        4.0,
        "三类角色证据",
        ["自状态证据：当前观测、滑动均值、变化趋势", "控制有效性证据：命令动作与实际执行动作是否一致", "耦合上下文证据：邻居状态、全局稳定指标、周边补偿能力"],
        accent=TEAL,
        fill_color=WHITE,
    )
    add_bullet_box(
        slide,
        6.5,
        2.15,
        5.0,
        4.0,
        "三类功能角色",
        ["Primary Contributor：承担主要控制责任", "Compensatory Contributor：缓冲和补偿系统失衡", "Limited Contributor：受限于能力、饱和或执行退化"],
        accent=GOLD,
        fill_color=WHITE,
    )
    add_center_quote(slide, "同一个智能体在不同时间可以承担不同角色，因此角色识别必须是动态的。", 6.3, width=10.8)
    add_footer(slide, 4)


def make_mode_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_top_band(slide, RED)
    add_title(slide, "05", "研究方法 III：从角色配置到控制模式", "高层做模式选择，低层做连续控制。")
    add_three_mode_cards(slide)
    add_bullet_box(
        slide,
        0.85,
        4.35,
        5.45,
        1.65,
        "模式推理输入",
        ["角色组成 + 拓扑分布 + 稳定性上下文，共同决定系统当前的控制重点。"],
        accent=NAVY_2,
    )
    add_bullet_box(
        slide,
        6.6,
        4.35,
        5.05,
        1.65,
        "执行机制",
        ["每种模式对应一个共享的角色条件策略，并通过最小驻留时间减少频繁切换。"],
        accent=RED,
    )
    add_footer(slide, 5)


def make_result_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_top_band(slide, GOLD)
    add_title(slide, "06", "研究结果：RoleFit 在三类任务中均取得更优表现", "RoleFit 的优势在于：能根据系统当前局势动态改变控制重点。")
    add_bullet_box(
        slide,
        0.75,
        2.05,
        3.45,
        3.9,
        "实验场景",
        ["电网电压控制", "交通信号控制", "协作机器人运输（MultiWalker）"],
        accent=TEAL,
    )
    add_stat_pill(slide, 4.45, 2.3, 2.25, "Power Grid", "86%", TEAL)
    add_stat_pill(slide, 7.0, 2.3, 2.25, "Traffic", "90%", GOLD)
    add_stat_pill(slide, 9.55, 2.3, 2.25, "MultiWalker", "87%", RED)
    add_bullet_box(
        slide,
        4.35,
        3.9,
        7.55,
        2.05,
        "主要结论",
        ["在任务成功率与长期稳定性上，RoleFit 整体优于 MAPPO、HAPPO、HASAC、启发式规则和 LLMASC 等基线。", "说明“角色配置驱动 + 控制模式切换”比单一策略更适合处理长期扰动下的稳定控制。"],
        accent=NAVY_2,
    )
    add_footer(slide, 6)


def make_analysis_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_top_band(slide, NAVY_2)
    add_title(slide, "07", "结果分析：为什么 RoleFit 有效", "RoleFit 的收益来自结构化决策，而不仅仅来自更大的模型。")
    add_bullet_box(
        slide,
        0.75,
        2.2,
        3.75,
        3.75,
        "消融实验",
        ["去掉角色识别模块，性能下降", "去掉模式推理模块，性能同样下降", "说明角色建模与模式选择都不可缺少"],
        accent=TEAL,
    )
    add_bullet_box(
        slide,
        4.75,
        2.2,
        3.75,
        3.75,
        "鲁棒性分析",
        ["扰动增强时所有方法都会退化", "但 RoleFit 仍保持最优表现", "环境越难稳定，其优势越明显"],
        accent=GOLD,
    )
    add_bullet_box(
        slide,
        8.75,
        2.2,
        3.0,
        3.75,
        "LLM 替换实验",
        ["替换不同 backbone 后方法仍然有效", "说明该框架不依赖单一模型", "关键在于结构化角色-模式决策链"],
        accent=RED,
    )
    add_footer(slide, 7)


def make_summary_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_top_band(slide, TEAL)
    add_title(slide, "08", "总结：这篇论文解决了什么问题", "相比单一策略优化，RoleFit 更像是在做面向系统状态的策略编排。")
    add_bullet_box(
        slide,
        0.85,
        2.2,
        5.2,
        3.8,
        "论文贡献",
        ["提出角色配置驱动的长期稳定控制视角", "构建角色识别、模式推理、策略切换的完整框架", "在电网、交通和协作机器人中验证方法有效"],
        accent=TEAL,
    )
    add_bullet_box(
        slide,
        6.35,
        2.2,
        5.2,
        3.8,
        "个人评价",
        ["把“角色”从行为分工提升为系统稳定控制中的功能分工", "让 LLM 做高层调度，而不是直接输出动作，这一结合方式更稳妥", "为多智能体长期稳定控制提供了清晰的新方向"],
        accent=GOLD,
    )
    add_footer(slide, 8)


def make_end_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, NAVY)
    dot = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.OVAL, Inches(9.85), Inches(1.15), Inches(2.25), Inches(2.25)
    )
    dot.fill.solid()
    dot.fill.fore_color.rgb = TEAL
    dot.fill.transparency = 0.18
    dot.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(1.1), Inches(2.05), Inches(6.5), Inches(1.2))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "谢谢"
    set_text_style(r, 32, WHITE, bold=True)

    p = tb.text_frame.add_paragraph()
    p.space_before = Pt(10)
    r = p.add_run()
    r.text = "Role-aware Long-Horizon Stable Control"
    set_text_style(r, 18, TEAL_2, font=FONT_EN)

    foot = slide.shapes.add_textbox(Inches(1.12), Inches(5.7), Inches(7.5), Inches(0.5))
    p = foot.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "如需我继续细化，可进一步补充：口头讲稿、动画层次、结果图表和参考文献页。"
    set_text_style(r, 13, RGBColor(203, 213, 225))


def main():
    if REF_PATH.exists():
        ref = Presentation(str(REF_PATH))
        page_size = (ref.slide_width, ref.slide_height)
    else:
        page_size = (SLIDE_W, SLIDE_H)

    prs = Presentation()
    prs.slide_width, prs.slide_height = page_size

    make_title_slide(prs)
    make_background_slide(prs)
    make_problem_slide(prs)
    make_method_overview_slide(prs)
    make_role_slide(prs)
    make_mode_slide(prs)
    make_result_slide(prs)
    make_analysis_slide(prs)
    make_summary_slide(prs)
    make_end_slide(prs)

    prs.save(str(OUT_PATH))
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()
