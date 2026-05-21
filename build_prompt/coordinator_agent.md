## 1 任务目标
构建多agent协同工作机制，通过赋予子agent不同的技能、工具、提示词，提高agent的工作质量，通过多agent并行执行任务，提高agent的工作效率。
## 2 系统架构
有主架构：
- 一个主agent作为coordinator，负责子agent的启动和终止、分配任务给agent并追踪任务进度、审查agent的工作结果并提出改进建议。
- 
