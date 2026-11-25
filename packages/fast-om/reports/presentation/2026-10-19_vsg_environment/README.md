# 多VSG仿真环境展示

　　详细文字介绍见introduction.md，网页交互入口为index.html，连续阅读入口为details.html。详细版包含9类工况、12个实际测试工况、7类采集记录和25项指标定义。交互主页已同步完整工况与指标表。该页面无第三方前端依赖，数据已随data.js保存，可在本地浏览器打开。vsg-environment.html为样式与脚本内嵌的单文件版本，便于转交。来源原文位于仓库中，若脱离仓库分享，来源链接不再可用；provenance.json保留原路径和SHA256。

　　在仓库根目录启动静态服务后，入口为`http://127.0.0.1:8767/reports/presentation/2026-10-19_vsg_environment/`。

```bash
python3 -m http.server 8767 --bind 127.0.0.1
```

　　页面展示现有实验记录，没有启动新的电网仿真或训练。控制效果基线指Kang式PPO、Yang式SAC；性能文献参照为NAPS Simulink Coder与TD3-VSG，两类比较分别标注。33节点方法统计与39节点10μs测速使用不同模型与实验配置。

　　交互包括四个设计节点、五类方法指标、五组工况筛选、8核/50核性能切换与累计物理时间换算。Playwright在1440、768、390像素宽度核查，无整页横向溢出。指标图均显示现有数据；工况表依据192条冻结评价标签生成。主要源码及数据来源见provenance.json。

　　UI检查未发现阻断问题。已核查按钮默认、选中、悬停、焦点、按下和键盘状态，原生折叠区和范围输入可用，支持减少动态效果。当前无加载态或空结果态。独立PDF打印版与其他浏览器引擎未验证。

　　preview-desktop.png为扩充后的交互主页截图，preview-details.png为详细阅读页首屏。preview-mobile.png保留首次交付的概览截图，未代表新增完整表格。verification.json记录交互核查结果。更新introduction.md后执行build_details.py，可重建详细阅读页、主页的详细表格与单文件HTML。
