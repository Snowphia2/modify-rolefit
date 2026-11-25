---
name: a-review-and-commit
description: 先review，再生成执行情况总结，最后commit
disable-model-invocation: true
---
先review，如果发现问题，告知用户。
如果没发现问题，生成一份执行情况总结，存储到.ai/yyMMDD/MMDD-hhmm-{some-name}.md。some-name 最好用中文。如果你有其他推荐位置，也可以复制一份到推荐位置。例如，某个包下的./docs文件夹。
随后，进行commit。
