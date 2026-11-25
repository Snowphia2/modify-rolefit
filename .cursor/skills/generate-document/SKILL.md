---
name: generate-document
description: 根据讨论内容生成代码文档，存储到 .ai/yyMMDD/MMDD-hhmm-{some-name}.md
disable-model-invocation: true
---
根据上述所有讨论内容分析，生成一份代码文档，先存储到.ai/yyMMDD/MMDD-hhmm-{some-name}.md。some-name 最好用中文。
随后，如果你有其他推荐位置，也可以提问用户是否放到推荐位置。例如，某个包下的./docs文件夹。优先放到mmarl相关的包里。
