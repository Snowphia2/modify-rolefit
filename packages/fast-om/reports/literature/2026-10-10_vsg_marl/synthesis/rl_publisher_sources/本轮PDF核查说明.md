# 本轮来源补核

　　E06_full.md、E10_full.md 保存本轮 Exa 返回的完整出版社网页文本。E06.pdf、E10.pdf 来自官方 mdpi-res article_deploy 地址；E06_full.txt、E10_full.txt 为带 PDF 页号的 fitz 抽取文本。

| 来源 | 官方地址 | 页数 | 页面图像核查 |
|---|---|---:|---|
| E06 | https://mdpi-res.com/d_attachment/energies/energies-19-00057/article_deploy/energies-19-00057.pdf | 21 | p10 式19–24；p11 式25 |
| E10 | https://mdpi-res.com/d_attachment/wevj/wevj-16-00347/article_deploy/wevj-16-00347.pdf | 19 | p8 式11；p10 式21–29；p16 Table3 |

　　E06 式19–20使用误差绝对值。式24使用相邻动作三维平方和的平方根，即负 L2 范数。网页文本遗漏绝对值和根号，因此公式以 PDF 页面为准。

　　E10 的惯量律确为初始惯量加邻边系数、通信连通性、节点频差与本站频率导数的乘积求和。原文求和上限写为邻站编号而非邻站总数，解释时用邻接集合，保留符号不规范说明。

　　E10 式29确有响应功率差绝对值，积分区间为 t0 到 t1−Δt。Table3 的指数尺度确为频率10^-4、功率10^-1。正文使用表面数值配未缩放单位，两处冲突来自原文。主分析保留表值和按表头换算的物理量，两者的比例比较相同。
