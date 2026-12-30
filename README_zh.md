# 大型视觉-语言模型综述：基准评测、强化对齐、应用与挑战

> **🌐 Language**: [English](README.md) · **简体中文**

[![Paper](https://img.shields.io/badge/📄_Paper-arXiv-b31b1b?style=for-the-badge)](https://arxiv.org/abs/2501.02189) [![VLM Trends](https://img.shields.io/badge/📡_VLM_Trends-每日看板-2f4d5e?style=for-the-badge)](https://zli12321.github.io/VLM_Survey/) [![Stars](https://img.shields.io/github/stars/zli12321/Vision-Language-Models-Overview?style=for-the-badge&color=f59e0b)](https://github.com/zli12321/Vision-Language-Models-Overview)

一个最前沿的视觉-语言模型论文、模型与代码仓库的综合整理与综述。

> **关于翻译范围**：为了便于维护并保留技术术语的精确性，下方各表格中的论文标题、模型名称、数据集名称与链接均保持英文原文；前言、章节标题、表格列名、以及小节描述均译为中文。

---

## 🧭 视觉-语言模型架构演进

视觉-语言模型（VLM）的设计在短短六年间经历了**四个截然不同的架构时代** —— 而第三代又分化为两个并行的分支。早期模型保持冻结的视觉塔与语言塔，通过对比学习对齐（CLIP），或用一个可学习的连接器桥接到冻结的 LM（BLIP-2、Flamingo）。2023–2025 年的一代将**预训练 LLM 作为主干**，把视觉作为外挂适配器接入（LLaVA、Qwen2.5-VL、GPT-4V）。2025–2026 年的一代更强调多模态联合训练与共享主干，但仍可能保留视觉编码器和投影器 —— 沿*输出*维度分叉为两支；而到了 2026 年，主干正在演变为能预测、能行动的**世界模型**：

- **第三代 a — 原生多模态输入 → 文本输出。** 图像、视频、（有时）音频统一进入早期融合的 token 流，但生成仍然是自回归文本。这一输入/输出类别涵盖以下模型；内部融合方式须按各自披露核实：**Qwen3.5 / Qwen3.6、Gemma 4、Gemini 3、GPT-5.4、Phi-4-Reasoning-Vision、Claude Opus 4.6、Nemotron 3 Nano Omni**。
- **第三代 b — 全模态统一 I/O。** 同样的融合主干，再加上专用的**图像 / 视频解码器**（VAE / DiT / Flow-Matching）和/或**音频编解码器**解码头，使得模型也能*生成*图像、视频与语音 —— 通过自回归，或日益流行的**离散扩散 / AR-扩散**（LLaDA2.0-Uni、Mamoda2.5）。最新一批 3b 模型（**SenseNova-U1.5**，2026/09）连图像 VAE 也一并去掉，改用一条**免编码器且免 VAE**的混合 Transformer 主干同时完成理解、推理与生成。这是统一模型采用的设计：**SenseNova-U1.5、BAGEL、Qwen3.5-Omni、InternVL-U、Emu3 / Emu3.5、Erin 5.0、DeepSeek-Janus-Pro、LLaDA2.0-Uni、Mamoda2.5**。纯生成的专用模型共享同一解码栈而不含理解侧 —— **Sora 2、Veo 3、Kling** 现已能生成**带同步音频**的视频，并且它们正是第四代世界模型的底座（DreamX-World 基于 Wan，OmniDreams 基于 Cosmos，SolarWM 基于 Wan2.2 / LTX-2.5 / MiniMax-H3）。
- **第四代 — 世界-行动模型（2026 →）。** 统一主干将**行动**作为一等模态纳入，并与环境闭环：模型预测未来观测、维持持久状态与空间记忆，并输出行动 —— **生成器、感知器与策略合而为一**。奠基之作：**Cosmos 3、Kairos、DreamX-World 1.0、OmniDreams**；2026 年 8–9 月这一波：**DreamX-Phi 1.0**（WorldArena 2.0 Track 1 冠军）、**SimWAM**（NAVSIM 91.5 PDMS）、**ZimaBlue**（12 万小时视频预训练）、**G0.5**（单条自回归流兼顾推理与行动）、**Puffin-World**（原生 3D 世界状态）、**SolarWM**（开源 5B–33B，实时分钟级到小时级 rollout）。

<p align="center">
  <img src="assets/vlm_architecture_evolution.svg" alt="视觉-语言模型架构演进图：从对比/桥接式双塔，到 LLM 主干适配器模型，再到原生融合输入文本输出的模型、全模态统一 I/O 模型，以及世界-行动模型" width="100%"/>
</p>

> **图示阅读（从左至右）。** *第一代*采用**双塔**设计 —— 通过对比学习对齐（CLIP：没有生成式解码器），或经由可学习的跨模态桥（如 Q-Former）连接到冻结的 LM —— 仅文本输出。*第二代*以**预训练 LLM** 为中心；MLP/Resampler 将视觉 token 投影到 LLM 的词表空间，由 LLM 完成全部推理 —— 仍是文本输出。*第三代 a* 联合处理多模态输入；视觉编码器、分词器与投影器的设计因模型而异 —— 但输出依然是自回归**文本**。*第三代 b* 保留这一融合主干，并加入**解码头**（图像/视频 DiT、VAE、音频编解码），使模型能原生输出*文本、图像、视频和/或语音* —— 纯生成的视频模型（Sora 2、Veo 3、Kling）复用同一解码栈，如今还带有同步音频。*第四代*加入**行动** token 流、持久状态与**策略头**，闭合"观测 → 行动 → 下一观测"的循环：世界-行动模型同时是生成器、感知器与策略。第三代 a、b 与第四代并存；选择基本上取决于"你需要模型*生成*多少 —— 以及是否要它*行动*？"。

> **2026-10-09 主流模型更新：** [本期报告](progressive%20reports/2026-10-09.md#8-architecture-changes-worth-tracking) 聚焦 GPT、Claude、Qwen、Kimi、DeepSeek、腾讯混元，并补充 Gemini 与 GLM。架构重点为因果编码器–解码器、混合注意力、条件记忆与残差连接。上图是概念分类；“原生多模态”不意味着取消视觉编码器或投影器。闭源模型未公开的内部设计保留“未披露”。

---

## 🆕 本仓库内容

下面我们汇编了**精选**的论文、模型和 GitHub 仓库，涵盖：
- **前沿视觉-语言模型** 从最新到最早的 VLM 收录（持续更新新模型与基准）。
- **评估** VLM 评测基准及其对应工作的链接。
- **后训练 / 对齐** 包括 RL、SFT 等 VLM 对齐方面的最新工作。
- **应用** VLM 在具身智能、机器人等领域的应用。
- 欢迎贡献相关的**综述**、**观点**与**数据集**。

### 📡 VLM Trends

**[VLM Trends](https://zli12321.github.io/VLM_Survey/)** 是本仓库的在线看板。本 README 记录*已有的工作*，而 VLM Trends 追踪*今天有什么变化* —— 每日从 arXiv、Hugging Face、GitHub 与 Semantic Scholar 抓取新发布的模型、论文、基准与数据集，按公开的评分标准打分，并按主题与模型系列归类。它同时把本综述做成可检索的形式，并以图表呈现各研究方向随时间的变化趋势。

### 渐进研究报告

我们用带日期的小型综述追踪那些尚未折叠到主表中的新 VLM、基准与后训练方法：

<details>
<summary><b>📂 展开全部 11 期报告</b> — 最新：<code>2026-10-09</code>，主流闭源与开放权重模型：发布、架构与可用性</summary>

- 📰 [`2026-10-09`](progressive%20reports/2026-10-09.md) — **最新：主流模型发布进展**。**GPT-6 / 6.1、Claude 5.5、Qwen3.8-Omni-Flash / Qwen-Image-2.1、DeepSeek V4.1-Flash、Kimi、腾讯 Hy Image 3.5 / Hy4、Gemini 3.8 Live / 4 Argon、GLM-5.3-Flash**。区分新发布、往期补录、论文披露与 API 更新；列出权重和许可状态，修正 Kimi K3 的视觉编码器描述。
- 📰 [`2026-09-13`](progressive%20reports/2026-09-13.md) — **第四代（世界-行动模型）从个别宣言变为一种范式** —— 五周内六个世界-行动系统上线：**DreamX-Phi 1.0**（WorldArena 2.0 Track 1 冠军）、**SimWAM**（NAVSIM 91.5 PDMS）、**ZimaBlue**（12 万小时视频预训练，RTX 4090 上 30 Hz）、**G0.5**（一条自回归流同时输出推理与动作）、**Puffin-World**（原生 3D 世界状态）、**SolarWM**（开源 5B–33B）。统一模型继续"脱壳" —— **SenseNova-U1.5** 推出 8B 混合 Transformer 主干，*免视觉编码器**且**免 VAE*，原生 4K。首个面向自动驾驶的 VL *基础*模型：**Qwen-Drive-1.0**（阿里）。语音统一：**AuK**（腾讯 Hunyuan，4 步推理加速 4.5×）。首个开源 >700B 多模态 RL 后训练栈：**Miles v0.1**（GLM-5.2 744B-A40B，64 卡 GB300，263 秒/步）。评测在连续设定下重新拉开差距 —— VideoGAIA 让 GPT-5.5/Kimi K3 得分 <60%；EgoMonth：Gemini 71.8% vs 人类 94.2%；StateSight 探测潜在状态；**WorldReward** 与 **PAWBench** 为世界模型引入奖励模型与概率对齐两条新轴 —— 8 月 10 日以来 **50 条新条目**。
- 📰 [`2026-08-10`](progressive%20reports/2026-08-10.md) — **评测不再只问模型能否看见** —— HumanCLAW（VLM 能否通过身体行动？）、GST-Bench（从视频建立全局空间意识）、ChronoVision（基于潜在状态重建的时序推理）、WorldExam（重"反应"而非"外观"）；"评判"本身成为研究问题：OSReward、ConfBench、TruthLens。模型侧：**Qwen3.8-Max**（2.4T · 95B 激活，Vision Arena 第 2）、**DiffusionGemma**（26B-A4B 扩散版 Gemma）、Hunyuan3D-Buffalo 1.0（统一 3D）；以及 N₀-VTLA（触觉 VLA）、Metis、Ego2Robot、VideoCoCo、OmniPack —— 7 月 22 日以来 **29 条新条目**。

- 📰 [`2026-07-22`](progressive%20reports/2026-07-22.md) — 世界模型成为**评估器** —— GigaWorld-1 + WMBench、RoboWorld（与真实世界相关性 r = 0.989）、世界-行动模型教程；Gemma 4 技术报告（**免编码器 12B**）、PRA-GRPO（4B 模型 V-Star 93.2%）、VRRL（可训练的自我反思）、LingBot-VLA 2.0（**60,000 小时**语料）、ROSA（机器人工厂推理服务）、ISPA（KV 缓存削减 50%）、OmniFocus、MoHallBench / LongVQUBench / 科学可视化素养基准；以及 **7 月前沿浪潮**：Gemini 3.6 Flash、Kimi K3（2.8T 开源 MoE）、GPT-5.5 / GPT-5.6 Sol、Grok 4.5、Qwen3.7-Plus —— 6 月 27 日以来 **19 条新条目**。
- 📰 [`2026-06-27`](progressive%20reports/2026-06-27.md) — 世界模型基础模型密集发布 —— **Cosmos 3**（NVIDIA 全模态家族：最佳开源 T2I/I2V + RoboArena 最佳策略）、**Kairos**（4B 边缘实时世界模型栈，胜过 14B）、**DreamX-World 1.0**（5B MIT 开源交互式世界模型）；"持久状态核心"批判 + Echo-Memory；ZPPO（提示内教师胜过 GRPO）、Qwen-RobotManip（38,100 小时语料）、Supervise What Survives、VisCritic（GUI 视觉过程奖励）、HPP（长视频）、IMCBench（医疗对话安全）—— 6 月 23 日以来 **11 条新条目**。
- 📰 [`2026-06-23`](progressive%20reports/2026-06-23.md) — 聚焦**世界模型** —— NVIDIA OmniDreams（实时闭环驾驶世界模型）、Mirage（隐空间空间记忆）、Reward-as-Agent（面向世界模型的 GRPO）、WorldOlympiad 与 LongSpace-Bench（世界模型基准）；以及 PP-OCRv6（34.5M 参数在 OCR 上超越 235B VLM）、Occ-VLM（3D 接地）、离散扩散 RL 推理、VLA 层剪枝、Hy-Embodied-0.5-VLA、RT-VLA（驾驶推理加速 44.8×）、VLA 语言引导 —— 6 月 2 日以来 **12 条新条目**。
- 📰 [`2026-06-02`](progressive%20reports/2026-06-02.md) — Mamoda2.5（AR-扩散 DiT-MoE，编辑加速 95.9×）、VLM3（原生 3D 学习者）、AlphaGRPO（面向统一模型生成的 RL）、阶段式偏好优化、FastOCR / WindowQuant（KV 缓存高效化）、Fast-dDrive / CLOVER / CoWorld-VLA（驾驶 VLA）、Lost in Fog（推理一致性作为安全信号）、LiteGUI（免 SFT 的 GUI 智能体）、Health-Conditioned VLA、POLAR、TOC-Bench / VGenST-Bench（视频）、HalluCXR（医学）—— 5 月 16 日以来 **16 条新条目**。
- 📰 [`2026-05-16`](progressive%20reports/2026-05-16.md) — LensVLM（Apple）、Nemotron 3 Nano Omni（NVIDIA）、LLaDA2.0-Uni、PLaMo 2.1-VL、S-GRPO / Faithful GRPO / GRPO-TTA / OpenSearch-VL、MindVLA-U1（超越人类驾驶）、VLADriver-RAG、Green-VLA、Anticipation-VLA、VLA Foundry、LAMO、ScreenExplorer、VideoZeroBench、Video-Oasis、MedThinkVQA、数据筛选实现 87× 更低算力 —— 4 月 28 日以来 **34 条新条目**。
- 📰 [`2026-04-28`](progressive%20reports/2026-04-28.md) — Qwen3.6-27B & Qwen3.6-35B-A3B、Claude Mythos（受限预览）、S1-VL、GLM-5V-Turbo、FreshPER / GMPO / ARPO / GRPO-VPS、QUOTA、Fast-dVLM、VLA-World、SpanVLA、VLA-Forget、R-VLM、UILoop、WebForge、WorldMark、Video-MME-v2、CrossMath、BabyVision、SlowBA —— 4 月 13 日以来 **30 条新条目**。
- 📰 [`2026-04-13`](progressive%20reports/2026-04-13.md) — LFM2.5-VL-450M、EXAONE 4.5、Gemma 4、Granite 4.0 3B Vision、InternVL-U、GLM-4.6V、Vero、MolmoWeb、UniDriveVLA、QAPruner、Firebolt-VL、CoME-VL 等。
- 📰 [`2026-03-25`](progressive%20reports/2026-03-25.md) — GPT-5.4、Phi-4-Reasoning-Vision-15B、Gemini 3.0、Qwen3.5、Claude Opus 4.6、Molmo2 等。

</details>

欢迎贡献与讨论！

---

🤩 标有 ⭐️ 的论文由本仓库的维护者贡献。如果您觉得有用，欢迎给本仓库 Star 或引用我们的论文。

---

## 目录
* [📄 论文链接](https://arxiv.org/abs/2501.02189) / [⛑️ 引用](#Citations)
* 1. [📚 前沿视觉-语言模型](#vlms)
	* 1.1.  [🌍 世界模型](#worldmodels)
* 2. [🗂️ 数据集与评估](#Dataset)
	* 2.1.  [大规模预训练与后训练数据集](#TrainingDatasetforVLM)
	* 2.2.  [VLM 数据集与评估](#DatasetforVLM)
	* 2.3.  [具身 VLM 的基准、仿真器与生成模型](#DatasetforEmbodiedVLM)

* 3. ##### 🔥 [后训练 / 对齐 / 提示工程](#posttraining) 🔥
	* 3.1.  [VLM 强化学习对齐](#alignment)
	* 3.2.  [常规微调 (SFT)](#sft) 
	* 3.3.  [VLM 对齐相关 GitHub 仓库](#vlm_github)
	* 3.4.  [提示工程](#vlm_prompt_engineering)

* 4. [⚒️ 应用](#Toolenhancement)
	* 4.1. 	[具身 VLM 智能体](#EmbodiedVLMagents)
	* 4.2.	[生成式视觉媒体应用](#GenerativeVisualMediaApplications)
	* 4.3.	[机器人与具身智能](#RoboticsandEmbodiedAI)
		* 4.3.1.  [机械臂操作](#Manipulation)
		* 4.3.2.  [导航](#Navigation)
		* 4.3.3.  [人机交互](#HumanRobotInteraction)
  		* 4.3.4.  [自动驾驶](#AutonomousDriving)
	* 4.4. [以人为中心的 AI](#Human-CenteredAI)
		* 4.4.1. [网页 / GUI 智能体](#WebAgent)
		* 4.4.2. [无障碍](#Accessibility)
		* 4.4.3. [医疗与健康](#Healthcare)
		* 4.4.4. [社会公益](#SocialGoodness)
* 5. [⛑️ 挑战与局限](#Challenges)
	* 5.1. [幻觉](#Hallucination)
	* 5.2. [安全](#Safety)
	* 5.3. [公平性](#Fairness)
	* 5.4. [对齐](#Alignment)
  		* 5.4.1. [多模态对齐](#MultimodalityAlignment)
    		* 5.4.2. [常识与物理对齐](#CommonsenseAlignment)
 	* 5.5. [高效训练与微调](#EfficientTrainingandFineTuning)
 	* 5.6. [高质量数据稀缺](#ScarceofHighqualityDataset)


## 0. <a name='Citations'></a>引用

```
@InProceedings{Li_2025_CVPR,
    author    = {Li, Zongxia and Wu, Xiyang and Du, Hongyang and Liu, Fuxiao and Nghiem, Huy and Shi, Guangyao},
    title     = {A Survey of State of the Art Large Vision Language Models: Benchmark Evaluations and Challenges},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2025},
    pages     = {1587-1606}
}
```

---

##  1. <a name='vlms'></a>📚 前沿视觉-语言模型 

<p align="center">
  <img src="assets/vlm_model_sizes.svg" alt="视觉-语言模型规模随时间的演变：按发布日期展示总参数量（对数刻度），从 CLIP（0.36B，2021）到 Kimi K3（2.8T MoE，2026），前沿模型迈向万亿级而边缘模型缩至 1B 以下" width="100%"/>
</p>

> 表格按发布时间从新到旧排序。各列依次为：模型 · 年份 · 架构 · 训练数据 · 参数量 · 视觉编码器/分词器 · 预训练主干。

| 模型 | 年份 | 架构 | 训练数据 | 参数量 | 视觉编码器/分词器 | 预训练主干 |
|--------------------------------------------------------------|------|----------------|-----------------------------|----------------|-----------------------------------------------|---------------------------------------------------|
| [Claude Haiku 5.5](https://www.anthropic.com/claude-haiku-5-5) | 10/07/2026 | 架构未披露；面向快速智能体任务的托管模型 | 未披露 | 未披露 | 未披露 | 未披露 |
| [GPT-6.1 Sol](https://openai.com/index/introducing-gpt-6-1-sol/) | 09/29/2026 | 架构未披露；托管文档理解 / 计算机操作模型 | 未披露 | 未披露 | 未披露 | 未披露 |
| [Claude Sonnet 5.5](https://www.anthropic.com/claude-sonnet-5-5) | 09/28/2026 | 架构未披露；托管图像理解 / 智能体模型 | 未披露 | 未披露 | 未披露 | 未披露 |
| [GPT-6 Sol / Luna](https://openai.com/index/introducing-gpt-6-sol-and-luna/) | 09/22/2026 | 架构未披露；文本 + 图像输入，文本输出 | 未披露 | 未披露 | 未披露 | 未披露 |
| [Claude Opus 5.5](https://www.anthropic.com/claude-opus-5-5) | 09/22/2026 | 架构未披露；托管视觉 / 计算机操作模型 | 未披露 | 未披露 | 未披露 | 未披露 |
| [Qwen3.8-Omni-Flash](https://arxiv.org/abs/2609.25611) | 09/18/2026 发布；09/22 论文 | 稀疏 MoE；原生多模态联合训练；1M 上下文 | 原生多模态联合训练 | 此处未列出 | 此处未列出 | Qwen3.8-Next；模型托管，智能体工具开源 |
| [Gemini 3.8 Live / Extended Thinking](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-8-live-gemini-3-8-live-extended-thinking/) | 09/15/2026 | 托管实时对话与视觉定位；架构未披露 | 未披露 | 未披露 | 未披露 | 未披露 |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | 09/10/2026 | 因果编码器–解码器 MoE；CSA2 | 45T 多模态 token | 552B 主干；另有 196B Engram；8B 输入 / 16B 输出激活 | DeepSeek-ViT + MLP 投影器 | 从头训练；MIT 权重 |
| [SenseNova-U1.5](https://arxiv.org/abs/2609.11929) | 09/10/2026 | **免视觉编码器且免 VAE** 的原生统一视觉智能；混合 Transformer（MoT）；理解 + 推理 + 生成同一主干；原生分辨率支持 4K | Undisclosed | 8B MoT | 无（编码器已并入主干） | 从零预训练 — [HF](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT) · [Code](https://github.com/OpenSenseNova/SenseNova-U1) |
| [GPT-6 Astra](https://openai.com/index/gpt-6-astra/) | 09/03/2026 | 托管视觉 / 计算机操作；架构未披露 | 未披露 | 未披露 | 未披露 | 未披露 |
| [Claude Fable 5.1 / Mythos 5.1](https://www.anthropic.com/claude-fable-and-mythos-5-1) | 09/01/2026 | 同一底层模型，不同安全措施；Mythos 为受限访问 | 未披露 | 未披露 | 未披露 | 未披露 |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 08/26/2026 | MoE；Gated DeltaNet + QSA；Gated Residual；n-gram 记忆 | 预训练 + 后训练 | 125B 主模型 / 6B 激活；另加 51B 嵌入与 4B MTP | 有视觉编码器 | Qwen4 架构预览；Qwen Community 1.0 权重 |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 08/14/2026 | 稠密视觉语言模型 | 见模型卡 | 27B 语言模型 | 见模型卡 | Qwen3.8；权重已发布 |
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | 2026 (往期补录) | MoE；混合稀疏 / 线性注意力；mHC | 30T 多模态 token | 320B 总参数 / 18B 激活 | 见模型卡 | 新预训练底座；MIT 权重 |
| [Qwen3.8-Max (Alibaba)](https://www.aimadetools.com/blog/qwen-3-8-max-vs-kimi-k3/) | 08/03/2026 | Sparse MoE + hybrid attention; text + vision in, 1M context; Vision Arena #2 | Undisclosed | 2.4T total · 95B active | Native multimodal | Qwen3.8 |
| [DiffusionGemma (Google)](https://arxiv.org/abs/2608.00146) | 08/05/2026 | **Diffusion** (non-autoregressive) language model in the Gemma family | Undisclosed | 26B total · 4B active | Native multimodal | Gemma |
| [Hunyuan3D-Buffalo 1.0 (Tencent)](https://arxiv.org/abs/2608.02711) | 08/05/2026 | Unified multimodal — 3D generation + understanding + editing | Undisclosed | Undisclosed | Undisclosed | Undisclosed |
| [Gemini 3.6 Flash (Google)](https://deepmind.google/models/gemini/) | 07/21/2026 | Decoder-only / natively multimodal input (text, image, speech, video → text) | Undisclosed | Undisclosed | Native multimodal | Gemini 3.x |
| [Kimi K3 (Moonshot AI)](https://huggingface.co/moonshotai/Kimi-K3) | 07/16/2026 | MoE；KDA + Gated MLA；Attention Residuals；1M 上下文 | 见官方报告 | 2.8T 总参数 / 104B 激活 | MoonViT-V2（401M） | Kimi K3；权重已发布，Kimi K3 License |
| [GPT-5.6 Sol (OpenAI)](https://openai.com/index/gpt-5-6/) | 07/09/2026 | Decoder-only; text + image in, 1.05M context / 128K output; max & ultra reasoning modes, sub-agent orchestration (Ultra); family: Luna / Terra / Sol | Undisclosed | Undisclosed | Undisclosed | Undisclosed |
| [Grok 4.5 (xAI)](https://artificialanalysis.ai/models/grok-4-5) | 07/08/2026 | Decoder-only reasoning (extended thinking); text + image + files in, 500K context | Undisclosed | ~1.5T (reported) | Undisclosed | Undisclosed |
| [Qwen3.7-Plus (Alibaba)](https://www.marktechpost.com/2026/06/02/alibabas-qwen-team-launches-qwen3-7-plus-adding-vision-deep-reasoning-tool-invocation-and-autonomous-iteration-on-the-bailian-platform/) | 06/01/2026 | Natively multimodal agent — image + video understanding, GUI grounding, tool invocation (note: Qwen3.7-**Max** is text-only) | Undisclosed | Undisclosed | Native multimodal ViT | Qwen3.7 |
| [Mamoda2.5 (InclusionAI)](https://arxiv.org/abs/2605.02641) | 05/04/2026 | AR-Diffusion + DiT-MoE (unified understanding + generation; 128 experts, Top-8) | Multimodal und. + image/video generation & editing | 25B total · 3B active | Semantic tokenizer + DiT decoder head | Mamoda2 |
| [Nemotron 3 Nano Omni (NVIDIA)](https://arxiv.org/abs/2604.24954) | 04/28/2026 | Hybrid MoE (omni-modal: vision + audio + text) | Vision + audio + text joint training | 30B total · 3B active | Dynamic-res ViT + Conv3D temporal | Nemotron 3 |
| [GPT-5.5 (OpenAI)](https://openai.com/index/introducing-gpt-5-5/) | 04/23/2026 | Decoder-only; text + image in (GPT-5 input stack), computer-use screen reading in Codex; topped AA Intelligence Index at release | Undisclosed | Undisclosed | Undisclosed | Undisclosed |
| [Qwen3.6-27B (Alibaba)](https://qwen.ai/blog?id=qwen3.6-27b) | 04/22/2026 | Decoder-only / natively multimodal input (thinking + non-thinking) | Multimodal pretraining + agentic mid-training | 27B dense | Native multimodal ViT | Qwen3.6 |
| [Qwen3.6-35B-A3B (Alibaba)](https://qwen.ai/blog?id=qwen3.6-35b-a3b) | 04/15/2026 | MoE / natively multimodal input | Multimodal pretraining + agentic SFT/RL | 35B total · 3B active | Native multimodal ViT | Qwen3.6 |
| [LFM2.5-VL-450M (Liquid AI)](https://www.marktechpost.com/2026/04/11/liquid-ai-releases-lfm2-5-vl-450m-a-450m-parameter-vision-language-model-with-bounding-box-prediction-multilingual-support-and-sub-250ms-edge-inference/) | 04/11/2026 | Liquid Foundation Model | Undisclosed | 450M | Non-overlapping tile ViT | LFM2.5 |
| [EXAONE 4.5 (LG AI Research)](https://en.sedaily.com/finance/2026/04/09/lg-unveils-exaone-45-multimodal-ai-claims-victory-over) | 04/09/2026 | Unified VL | Undisclosed | 33B | Proprietary vision encoder | EXAONE 4.5 |
| [Claude Mythos (Anthropic, gated preview)](https://whatllm.org/blog/new-ai-models-april-2026) | 04/07/2026 | Decoder-only (frontier; *Project Glasswing* gated) | Undisclosed | Undisclosed | Undisclosed | Undisclosed |
| [Gemma 4 (Google)](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/) | 04/02/2026 | Decoder-only / MoE | Undisclosed (140+ languages) | E2B / E4B / 26B MoE / 31B Dense | Native multimodal | [Gemini 3](https://deepmind.google/models/gemini/) |
| [Granite 4.0 3B Vision (IBM)](https://www.marktechpost.com/2026/04/01/ibm-releases-granite-4-0-3b-vision-a-new-vision-language-model-for-enterprise-grade-document-data-extraction/) | 04/01/2026 | Decoder-only | Enterprise document corpora | 3B | Undisclosed | Granite 4.0 |
| [GLM-5V-Turbo (Zhipu / Z.AI)](https://www.marktechpost.com/2026/04/01/z-ai-launches-glm-5v-turbo-a-native-multimodal-vision-coding-model-optimized-for-openclaw-and-high-capacity-agentic-engineering-workflows-everywhere/) | 04/01/2026 | Natively multimodal (vision-coding) with Multi-Token Prediction | 30+ task joint RL | Undisclosed | CogViT | GLM-5 |
| [InternVL-U (Shanghai AI Lab)](https://arxiv.org/abs/2603.09877) | 03/10/2026 | Unified (MLLM + MMDiT) | Multimodal understanding + generation | 4B | InternViT | InternVL |
| [GPT-5.4 / GPT-5.4 Thinking (OpenAI)](https://openai.com/index/introducing-gpt-5-4/) | 03/06/2026 | Decoder-only | Undisclosed | Undisclosed | Undisclosed | Undisclosed |
| [Phi-4-Reasoning-Vision-15B (Microsoft)](https://arxiv.org/abs/2603.03975) | 03/04/2026 | Decoder-only | Curated synthetic + filtered data | 15B | High-res dynamic-resolution ViT | Phi-4 |
| [Gemini 3.0 (Google)](https://deepmind.google/models/gemini/) | 03/2026 | Unified Model | Undisclosed | Undisclosed | Undisclosed | Undisclosed |
| [Qwen3.5 (Alibaba)](https://github.com/QwenLM/Qwen3.5) | 02/16/2026 | Unified VL (early fusion) | Trillions of multimodal tokens | 0.8B–397B (MoE, 17B active) | ViT (native) | Qwen3.5 |
| [Claude Opus 4.6 (Anthropic)](https://docs.anthropic.com/en/docs/about-claude/models) | 02/2026 | Decoder-only | Undisclosed | Undisclosed | Undisclosed | Undisclosed |
| [Erin 5.0 (Baidu)](https://arxiv.org/pdf/2602.04705) | 02/05/2026 | Unified Model (Visual, Text, Audio) |Unified Modality Dataset | - |  CNN–ViT (Understanding)/Next-Frame-and-Scale Prediction (Generation) | Unified Autoregressive Transformer
| [Molmo2 (Allen AI)](https://arxiv.org/abs/2601.10611) | 01/15/2026 | Decoder-only | 7 new video + 2 multi-image datasets (9.19M videos) | 4B / 7B / 8B | Bi-directional attention ViT | [Qwen 3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) / [OLMo](https://huggingface.co/allenai)
| [Gemini 3](https://aistudio.google.com/models/gemini-3) | 11/18/2025 | Unified Model |Undisclosed| - | - | -
| [Emu3.5](https://arxiv.org/pdf/2510.26583) | 10/30/2025 | Deconder-only |Unified Modality Dataset | - | SigLIP | [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f)
| [DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR/blob/main/DeepSeek_OCR_paper.pdf) | 10/20/2025 | Encoder-Deconder |70% OCR, 20% general vision, 10% text-only | [3B](https://huggingface.co/deepseek-ai/DeepSeek-OCR) | DeepEncoder | DeepSeek-3B
| [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 10/11/2025 | Decoder-Only |- | [8B/4B](https://huggingface.co/collections/Qwen/qwen3-vl-68d2a7c1b8a8afce4ebd2dbe) | ViT | [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f)
| [Qwen3-VL-MoE](https://github.com/QwenLM/Qwen3-VL) | 09/25/2025 | Decoder-Only |- | [235B-A22B](https://huggingface.co/collections/Qwen/qwen3-vl-68d2a7c1b8a8afce4ebd2dbe) | ViT | [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f)
| [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni/blob/main/assets/Qwen3_Omni.pdf) (Visual/Audio/Text)| 09/21/2025 | - |Video/Audio/Image | 30B | ViT | Qwen3-Omni-MoE-Thinker
| [LLaVA-Onevision-1.5](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-1.5)| 09/15/2025 | - |[Mid-Training-85M](https://huggingface.co/datasets/lmms-lab/LLaVA-One-Vision-1.5-Mid-Training-85M) & [SFT](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-1.5-Insturct-Data) | 8B | Qwen2VLImageProcessor | [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f)
| [InternVL3.5](https://arxiv.org/abs/2508.18265)| 08/25/2025 | Decoder-Only |multimodal & text-only | 30B/38B/241B | InternViT-300M/6B | [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) / [GPT-OSS](https://huggingface.co/collections/openai/gpt-oss-68911959590a1634ba11c7a4)
| [SkyWork-Unipic-1.5B](https://huggingface.co/Skywork/Skywork-UniPic-1.5B)| 07/29/2025 | - |image/video.. | - | - | -
| [Grok 4](https://x.ai/news/grok-4)				   | 07/09/2025 | - |image/video.. | 1-2 Trillion | - | -
| [Kwai Keye-VL (Kuaishou)](https://arxiv.org/abs/2507.01949)				   | 07/02/2025 | Decdoer-only	|image/video.. | 8B | ViT | [QWen-3-8B](https://huggingface.co/Qwen/Qwen3-8B)
| [OmniGen2](https://arxiv.org/abs/2506.18871)				   | 06/23/2025 | Decdoer-only & VAE	|LLaVA-OneVision/ SAM-LLaVA.. | - | ViT | [QWen-2.5-VL](https://huggingface.co/collections/Qwen/qwen25-vl-6795ffac22b334a837c0f9a5)
| [Gemini-2.5-Pro](https://deepmind.google/models/gemini/pro/)				   | 06/17/2025 | - |-| - | - | -
| [GPT-o3/o4-mini](https://openai.com/index/introducing-o3-and-o4-mini/)                   | 06/10/2025 | Decoder-only   | Undisclosed                 | Undisclosed    | Undisclosed                                  | Undisclosed                                       |
| [Mimo-VL (Xiaomi)](https://arxiv.org/abs/2506.03569)				   | 06/04/2025 | Decdoer-only	|24 Trillion MLLM tokens | 7B | [Qwen2.5-ViT | [Mimo-7B-base](https://huggingface.co/XiaomiMiMo/MiMo-7B-Base)
| [BAGEL (Bytedance)](https://arxiv.org/abs/2505.14683)				   | 05/20/2025 | Unified Model	| Video/Image/Text | 7B | SigLIP2-so400m/14](https://arxiv.org/abs/2502.14786) | [Qwen2.5](https://arxiv.org/abs/2412.15115)
| [BLIP3-o](https://www.arxiv.org/abs/2505.09568)				   | 05/14/2025 | Decdoer-only	|(BLIP3-o 60K) GPT-4o Generated Image Generation Data | 4/8B | ViT | [QWen-2.5-VL](https://huggingface.co/collections/Qwen/qwen25-vl-6795ffac22b334a837c0f9a5)
| [InternVL-3](https://arxiv.org/abs/2504.10479)				   | 04/14/2025 | Decdoer-only	|200 Billion Tokens | 1/2/8/9/14/38/78B | ViT-300M/6B | [InterLM2.5/QWen2.5](https://huggingface.co/OpenGVLab/InternVL3-78B)
| [LLaMA4-Scout/Maverick](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)				   | 04/04/2025 | Decdoer-only	|40/20 Trillion Tokens | 17B | [MetaClip](https://github.com/facebookresearch/MetaCLIP) | [LLaMA4](https://huggingface.co/collections/meta-llama/llama-4-67f0c30d9fe03840bc9d0164)
| [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215)				   | 03/26/2025 | Decdoer-only	|Video/Audio/Image/Text | 7B |Qwen2-Audio/Qwen2.5-VL ViT | [End-to-End Mini-Omni](https://arxiv.org/abs/2408.16725)
| [QWen2.5-VL](https://arxiv.org/abs/2502.13923)				   | 01/28/2025 | Decdoer-only	|Image caption, VQA, grounding agent, long video | 3B/7B/72B |Redesigned ViT | [Qwen2.5](https://huggingface.co/Qwen)
| [GLM-4.6V (Zhipu / Z.AI)](https://z.ai/blog/glm-4.6v) | 12/2025 | Decoder-only | Undisclosed | 106B / 9B (Flash) | Undisclosed | GLM-4.6 |
| [Ola](https://arxiv.org/pdf/2502.04328)					   | 2025 | Decoder-only	|Image/Video/Audio/Text		| 7B			|[OryxViT](https://huggingface.co/THUdyh/Oryx-ViT)| [Qwen-2.5-7B](https://qwenlm.github.io/blog/qwen2.5/), [SigLIP-400M](https://arxiv.org/pdf/2303.15343), [Whisper-V3-Large](https://arxiv.org/pdf/2212.04356), [BEATs-AS2M(cpt2)](https://arxiv.org/pdf/2212.09058)
| [Ocean-OCR](https://arxiv.org/abs/2501.15558)				   | 2025 | Decdoer-only	| Pure Text, Caption, [Interleaved](https://github.com/OpenGVLab/MM-Interleaved), [OCR](https://github.com/X-PLUG/mPLUG-DocOwl/tree/main/DocOwl1.5) | 3B | [NaViT](https://arxiv.org/pdf/2307.06304) | Pretrained from scratch      
| [SmolVLM](https://huggingface.co/blog/smolervlm)             | 2025 | Decoder-only   | [SmolVLM-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct/blob/main/smolvlm-data.pdf) | 250M & 500M     | SigLIP                                | [SmolLM](https://huggingface.co/blog/smollm)   
| [DeepSeek-Janus-Pro](https://janusai.pro/wp-content/uploads/2025/01/janus_pro_tech_report.pdf)             | 2025 | Decoder-only   | Undisclosed | 7B     | SigLIP                                | [DeepSeek-Janus-Pro](https://huggingface.co/deepseek-ai/Janus-Pro-7B)                                      |
| [Inst-IT](https://arxiv.org/abs/2412.03565) | 2024 | Decoder-only | [Inst-IT Dataset](https://huggingface.co/datasets/Inst-IT/Inst-It-Dataset), [LLaVA-NeXT-Data](https://huggingface.co/datasets/lmms-lab/LLaVA-NeXT-Data) | 7B | CLIP/Vicuna, SigLIP/Qwen2 | [LLaVA-NeXT](https://huggingface.co/liuhaotian/llava-v1.6-vicuna-7b) |
| [DeepSeek-VL2](https://arxiv.org/pdf/2412.10302)             | 2024 | Decoder-only   | [WiT](https://huggingface.co/datasets/google/wit), [WikiHow](https://huggingface.co/datasets/ajibawa-2023/WikiHow) | 4.5B x 74      | SigLIP/SAMB                                  | [DeepSeekMoE](https://arxiv.org/pdf/2412.10302)                                      |
| [xGen-MM (BLIP-3)](https://arxiv.org/pdf/2408.08872) | 2024 | Decoder-only | [MINT-1T](https://arxiv.org/pdf/2406.11271), [OBELICS](https://arxiv.org/pdf/2306.16527), [Caption](https://github.com/salesforce/LAVIS/tree/xgen-mm?tab=readme-ov-file#data-preparation) | 4B | ViT + [Perceiver Resampler](https://arxiv.org/pdf/2204.14198) | [Phi-3-mini](https://arxiv.org/pdf/2404.14219) |
| [TransFusion](https://arxiv.org/pdf/2408.11039)              | 2024 | Encoder-decoder| Undisclosed                 | 7B             | VAE Encoder                                  | Pretrained from scratch on transformer architecture |
| [Baichuan Ocean Mini](https://arxiv.org/pdf/2410.08565)      | 2024 | Decoder-only   | Image/Video/Audio/Text      | 7B             | CLIP ViT-L/14                                | [Baichuan](https://arxiv.org/pdf/2309.10305)                                         |
| [LLaMA 3.2-vision](https://arxiv.org/pdf/2407.21783)         | 2024 | Decoder-only   | Undisclosed                 | 11B-90B        | CLIP                                         | [LLaMA-3.1](https://arxiv.org/pdf/2407.21783)                                        |
| [Pixtral](https://arxiv.org/pdf/2410.07073)                  | 2024 | Decoder-only   | Undisclosed                 | 12B            | CLIP ViT-L/14                                | [Mistral Large 2](https://mistral.ai/)                                  |
| [Qwen2-VL](https://arxiv.org/pdf/2409.12191)                 | 2024 | Decoder-only   | Undisclosed        | 7B-14B         | EVA-CLIP ViT-L                               | [Qwen-2](https://arxiv.org/pdf/2407.10671)                                           |
| [NVLM](https://arxiv.org/pdf/2409.11402)                     | 2024 | Encoder-decoder| [LAION-115M ](https://laion.ai/blog/laion-5b/)      | 8B-24B         | Custom ViT                                   | [Qwen-2-Instruct](https://arxiv.org/pdf/2407.10671)                                  |
| [Emu3](https://arxiv.org/pdf/2409.18869)                     | 2024 | Decoder-only   | [Aquila](https://arxiv.org/pdf/2408.07410)         | 7B             | MoVQGAN                                      | [LLaMA-2](https://arxiv.org/pdf/2307.09288)                                          |
| [Claude 3](https://claude.ai/new)                            | 2024 | Decoder-only   | Undisclosed                 | Undisclosed    | Undisclosed                                  | Undisclosed                                       |
| [InternVL](https://arxiv.org/pdf/2312.14238)                 | 2023 | Encoder-decoder| [LAION-en, LAION- multi](https://laion.ai/blog/laion-5b/)        | 7B/20B         | Eva CLIP ViT-g                               | [QLLaMA](https://arxiv.org/pdf/2304.08177)                                           |
| [InstructBLIP](https://arxiv.org/pdf/2305.06500)             | 2023 | Encoder-decoder| [CoCo](https://cocodataset.org/#home), [VQAv2](https://huggingface.co/datasets/lmms-lab/VQAv2)            | 13B            | ViT                                          | [Flan-T5](https://arxiv.org/pdf/2210.11416), [Vicuna](https://lmsys.org/blog/2023-03-30-vicuna/)                                       |
| [CogVLM](https://arxiv.org/pdf/2311.03079)                   | 2023 | Encoder-decoder| [LAION-2B](https://sisap-challenges.github.io/2024/datasets/) ,[COYO-700M](https://github.com/kakaobrain/coyo-dataset)       | 18B            | CLIP ViT-L/14                                | [Vicuna](https://lmsys.org/blog/2023-03-30-vicuna/)                                                |
| [PaLM-E](https://arxiv.org/pdf/2303.03378)                   | 2023 | Decoder-only   | All robots, [WebLI](https://arxiv.org/pdf/2209.06794)            | 562B           | ViT                                          | [PaLM](https://arxiv.org/pdf/2204.02311)                                             |
| [LLaVA-1.5](https://arxiv.org/pdf/2310.03744)                | 2023 | Decoder-only   | [COCO](https://cocodataset.org/#home)         | 13B            | CLIP ViT-L/14                                | [Vicuna](https://lmsys.org/blog/2023-03-30-vicuna/)                                           |
| [Gemini](https://arxiv.org/pdf/2312.11805)                   | 2023 | Decoder-only   | Undisclosed                 | Undisclosed    | Undisclosed                                  | Undisclosed                                       |
| [GPT-4V](https://arxiv.org/pdf/2309.17421)                   | 2023 | Decoder-only   | Undisclosed                 | Undisclosed    | Undisclosed                                  | Undisclosed                                       |
| [BLIP-2](https://arxiv.org/pdf/2301.12597)                   | 2023 | Encoder-decoder| [COCO](https://cocodataset.org/#home), [Visual Genome](https://huggingface.co/datasets/ranjaykrishna/visual_genome) | 7B-13B         | ViT-g                                        | [Open Pretrained Transformer (OPT)](https://arxiv.org/pdf/2205.01068)                |
| [Flamingo](https://arxiv.org/pdf/2204.14198)                 | 2022 | Decoder-only   | [M3W](https://arxiv.org/pdf/2204.14198), [ALIGN](https://huggingface.co/docs/transformers/en/model_doc/align) | 80B            | Custom                                       | [Chinchilla](https://arxiv.org/pdf/2203.15556)                                        |
| [BLIP](https://arxiv.org/pdf/2201.12086)                     | 2022 | Encoder-decoder| [COCO](https://cocodataset.org/#home), [Visual Genome](https://huggingface.co/datasets/ranjaykrishna/visual_genome/) | 223M-400M      | ViT-B/L/g                                    | Pretrained from scratch                           |
| [CLIP](https://arxiv.org/pdf/2103.00020)                     | 2021 | Encoder-decoder| 400M image-text pairs       | 63M-355M       | ViT/ResNet                                   | Pretrained from scratch                           |




###  1.1. <a name='worldmodels'></a>🌍 世界模型

2026 年中，世界模型从研究演示走向可发布的工程产物：统一主干同时充当**生成器、感知器与策略**。下表先列基础模型发布，随后是记忆 / 状态分析与基准。

| 模型 | 日期 | 类型 | 规模 / 许可 | 关键结果 | 链接 |
|-------|------|------|-----------------|------------|-------|
| [Ψ-0.6](https://arxiv.org/abs/2610.32177) | 10/23/2026 | 统一的自回归视觉语言世界模型 | 8B | 学习选择深度、光流、相机位姿或想象的视图来回答视觉问题 | [项目](https://neuroailab.github.io/psi-website/blog/psi-0-6.html) · [GitHub](https://github.com/neuroailab/psi-0.6) |
| [Puffin-World](https://arxiv.org/abs/2609.04196) | 09/03/2026 | 统一多模态模型，**原生 3D 世界状态** —— 通过 Omni-Camera 表示联合建模重力/纬度、深度与图像 | Puffin-16M 数据集；开源代码与权重 | 把物理理解、空间仿真、3D 世界生成与重建整合进同一架构 | [Paper](https://arxiv.org/abs/2609.04196) · [Project](https://kangliao929.github.io/projects/puffin-world/) |
| [SolarWM](https://arxiv.org/abs/2609.02886) | 09/02/2026 | 开源**交互式视频世界模型**基座；可重构的多源数据引擎 + 基于 Wan2.2 / LTX-2.5 / MiniMax-H3 的骨干原生适配 | 5B、12B、20B、33B；CC BY 4.0 | 仅在 5 秒序列上训练即可支持分钟级到小时级实时 rollout；数据 + 流水线 + 权重 + 框架全部开源 | [Paper](https://arxiv.org/abs/2609.02886) · [Project](https://junchao-cs.github.io/SolarWM-Web/) |
| [ZimaBlue](https://arxiv.org/abs/2609.00188) | 08/31/2026 | 通用**世界-行动模型**，>12 万小时人类 + 机器人第一视角视频预训练；异步 Slow-Fast 架构 | 120,000+ 小时 | 随预训练视频规模增大，零样本真机成功率 **36.1% → 77.8%**；RTX 4090 上 30 Hz | [Paper](https://arxiv.org/abs/2609.00188) |
| [Matrix-Game 3.5](https://arxiv.org/abs/2608.29910) | 08/30/2026 | 实时流式交互世界模型；**免参 patch memory** + tiled-PRoPE 几何感知记忆 + 两阶段渐进式蒸馏 | — | 支持分钟级实时生成；对"持久状态核心"批判的一种回应 | [Paper](https://arxiv.org/abs/2608.29910) · [Project](https://matrix-game-v3-5.github.io/) |
| [DreamX-Phi 1.0](https://arxiv.org/abs/2608.13489) | 08/13/2026 | 面向**机器人操作**的动作条件视频世界模型；PRoPE 风格几何编码承载各臂 SE(3) + 深度分支 + SAM3/V-JEPA 物体一致性 + DMD 少步蒸馏 | 开源权重 + 代码 | **WorldArena 2.0 Challenge：Track 1 第 1、Track 2 第 2** | [Paper](https://arxiv.org/abs/2608.13489) · [Code](https://github.com/AMAP-ML/DreamX-Phi) |
| [SimWAM](https://arxiv.org/abs/2608.07468) | 08/07/2026 | 面向端到端自动驾驶的**世界-行动模型**；视频专家 + 轻量动作专家联合流匹配训练 + RL 精调 | 开源权重 + 代码（CC BY 4.0） | NAVSIM **91.5 PDMS**，零样本迁移到 nuScenes | [Paper](https://arxiv.org/abs/2608.07468) · [Code](https://github.com/H-EmbodVis/SimWAM/) |
| [G0.5](https://arxiv.org/abs/2608.11739) | 08/12/2026 | **一条自回归流同时输出机器人推理与动作** —— 单个 Transformer 解码器在同一目标下发出推理与动作 token；跨形体动作分词器 + 多秒视觉记忆 | — | R1lite/R1pro 76.7%（π0.5 53.3%、GR00T-N1.7 24.4%）；零样本 DROID 82.5%、LIBERO 98.9%、SimplerEnv-Bridge 87.3% | [Paper](https://arxiv.org/abs/2608.11739) |
| [HelloWorld](https://arxiv.org/abs/2608.05070) | 08/06/2026 | Video world model with **socially interactive characters** | — | Pushes world models past physics and navigation into social dynamics: characters that respond to the viewer rather than merely persisting | [Paper](https://arxiv.org/abs/2608.05070) |
| [VideoCoCo](https://arxiv.org/abs/2607.27380) | 07/31/2026 | Agentic dual-engine text-to-video with **Code-as-CoT** | — | Infers temporal evolution symbolically via generated code instead of implicitly, then renders — a hybrid attack on physics violations in T2V | [Paper](https://arxiv.org/abs/2607.27380) |
| [StatePlay](https://huggingface.co/papers/2607.26754) | 07/29/2026 | State-aware **game** world model | — | Enforces mechanics consistency through explicit state, an answer to the persistent-state critique below | [Paper](https://huggingface.co/papers/2607.26754) |
| [Cosmos 3 (NVIDIA)](https://arxiv.org/abs/2606.02800) | 06/01/2026 | Omnimodal world-model family (language, image, video, audio, **action**) — mixture-of-transformers | Family; open code/checkpoints/data (OpenMDW-1.1) | SoTA across VL, video generation, robot policy; best open T2I/I2V + best RoboArena policy | [Paper](https://arxiv.org/abs/2606.02800) |
| [Kairos](https://arxiv.org/abs/2606.16533) | 06/15/2026 | Native world-model stack (understanding + generation + prediction) | 4B unified; Hybrid Linear Temporal Attention | Cross-embodiment data curriculum; real-time rollout on edge hardware; beats 14B on embodied benchmarks | [Paper](https://arxiv.org/abs/2606.16533) |
| [DreamX-World 1.0 (Alibaba AMAP)](https://arxiv.org/abs/2606.16993) | 06/15/2026 | General-purpose **interactive** T/I-to-video world model | 5B (Wan2.2-T2V-5B base); MIT open weights | Camera navigation, revisit consistency, promptable events; E-PRoPE encoding; few-step AR via causal forcing + DMD distillation | [HF](https://huggingface.co/GD-ML/DreamX-World-5B) · [Code](https://github.com/AMAP-ML/DreamX-World) |
| [NVIDIA OmniDreams](https://arxiv.org/abs/2606.03159) | 06/02/2026 | Real-time generative world model for closed-loop AV simulation | Mid/post-trained from Cosmos on 21k h driving | Action-conditioned sensor video; derived world-action model beats VLA-based Alpamayo 1.5 at 1/5 params | [Paper](https://arxiv.org/abs/2606.03159) |
| [Mirage](https://arxiv.org/abs/2606.09828) | 06/08/2026 | Latent spatial memory for video world models | — | 3D scene memory in diffusion latent space via depth-guided back-projection; faster + lighter than explicit-3D baselines | [Paper](https://arxiv.org/abs/2606.09828) |
| [Reward as An Agent](https://arxiv.org/abs/2606.19990) | 06/18/2026 | RL post-training for embodied world models | — | DynDiff-GRPO diversifies action-space exploration; agentic reward verification curbs reward hacking | [Paper](https://arxiv.org/abs/2606.19990) |

**基准与分析**

| 标题 | 日期 | 结论 | 链接 |
|-------|------|---------------|------|
| WorldReward | 09/03/2026 | 首个面向相机条件世界模型的 **VLM 成对偏好奖励模型**；把成对视频拆成动作对齐片段并聚合结构化视觉证据；在 WorldReward-Bench 三维度上分别领先 GPT-5.5 **3.42/1.45/3.56 分**；用于 RL 后训练可改进 HY-WorldPlay 1.5 | [Paper](https://arxiv.org/abs/2609.03952) |
| PAWBench | 08/27/2026 | **概率对齐**：把视频生成器当作世界动力学的随机采样器来评估，配套 PAWEval 用多次 rollout 生成经验分布；50 场景 × 11 系统，无一模型既匹配参考概率又覆盖所有合理行为 | [Paper](https://arxiv.org/abs/2608.27345) |
| GUI-CC | 09/01/2026 | 评估**作为智能体环境使用的 GUI 世界模型**的上下文一致性 —— 把"世界模型即环境"的批判推广到计算机使用场景 | [Paper](https://arxiv.org/abs/2609.00048) |
| WorldExam | 08/04/2026 | Separates *apparent appearance* from *inherent reactivity*: a world model can look right while reacting wrong, formalising the critique that visual realism has been over-weighted | [Paper](https://arxiv.org/abs/2608.02603) |
| WorldOlympiad | 06/09/2026 | Physics / geometry / interaction "triathlon": SoTA world models show substantial gaps in physical reasoning, 3D consistency, long-horizon control | [Paper](https://arxiv.org/abs/2606.11129) |
| Current World Models Lack a Persistent State Core | 06/18/2026 | World models treat the world as a "tracking shot" — off-screen entities freeze instead of evolving; persists across architectures and scales | [Paper](https://arxiv.org/abs/2606.20545) |
| Echo-Memory | 06/08/2026 | Controlled memory study: raw context beats compressed memory for capacity; state-space recurrence best for revisit consistency | [Paper](https://arxiv.org/abs/2606.09803) |
| LongSpace / LongSpace-Bench | 06/04/2026 | Video MLLMs fail long-horizon spatial recall without explicit spatial memory (3D cues + layer-aware retrieval) | [Paper](https://arxiv.org/abs/2606.05677) |

> 另见 [§2.3](#DatasetforEmbodiedVLM) 中更早的世界模型条目（UniSim、GAIA-1、LWM、Genesis、RoboGen），以及 [`2026-06-23`](progressive%20reports/2026-06-23.md) / [`2026-06-27`](progressive%20reports/2026-06-27.md) / [`2026-09-13`](progressive%20reports/2026-09-13.md) 三期渐进研究报告。


##  2. <a name='Dataset'></a>🗂️ 基准与评估
### 2.1. <a name='TrainingDatasetforVLM'></a> VLM 训练数据集

> 用于 VLM 预训练 / 后训练的大规模多模态语料。

| 数据集 | 任务 |  规模 |
|---------|------|---------------|
| [MolmoWebMix (Allen AI)](https://huggingface.tw/papers/2604.08516)(04/2026) | Web Agent Training Trajectories | 100K+ synthetic + 30K human demos |
| [Vero-600K](https://arxiv.org/html/2604.04917v1)(04/2026) | Broad Visual Reasoning RL Training | 600K samples from 59 datasets, 6 task categories |
| [BigEarthNet.txt](https://arxiv.org/abs/2603.29630)(03/2026) | Multi-sensor Earth Observation Image-Text | 464K images, 9.6M text annotations |
| [OmniScience](https://arxiv.org/abs/2602.13758)(02/2026) | Scientific Image Understanding | 1.5M figure-caption-context triplets |
| [MaD-Mix](https://arxiv.org/abs/2602.07790)(02/2026) | Multi-modal Data Mixture Optimization | Framework (0.5B–7B scale) |
| [OVID](https://openreview.net/pdf/54b83db2dc00f01b015b8356db617fdd6e38240f.pdf)(2026) | Open Video Pre-training | 10M hours, 300M frame-caption pairs |
| [Molmo2 Video Datasets](https://arxiv.org/abs/2601.10611)(01/2026) | Video Captions, QA, Tracking, Pointing | 9.19M videos (7 video + 2 multi-image datasets) |
| [MMFineReason](https://huggingface.co/datasets/OpenDataArena/MMFineReason-1.8M-Qwen3-VL-235B-Thinking)(/1/30/2026) | REasoning | 1.8M |
| [FineVision](https://huggingface.co/datasets/HuggingFaceM4/FineVision)(09/04/2025) | Mixed Domain | 24.3 M/4.48TB |



### 2.2. <a name='DatasetforVLM'></a> VLM 数据集与评估
### 🧮 视觉数学（含视觉数学推理）

| 数据集 | 任务 | 评估协议 | 标注者 | 规模 (K) | 代码 / 站点 |
|---------|------|---------------|------------|----------|-------------|
| [MathVision](https://arxiv.org/abs/2402.14804) | Visual Math | MC / Answer Match | Human | 3.04 | [Repo](https://mathllm.github.io/mathvision/) |
| [MathVista](https://arxiv.org/abs/2310.02255) | Visual Math | MC / Answer Match | Human | 6 | [Repo](https://mathvista.github.io) |
| [MathVerse](https://arxiv.org/abs/2403.14624) | Visual Math | MC | Human | 4.6 | [Repo](https://mathverse-cuhk.github.io) |
| [VisNumBench](https://arxiv.org/abs/2503.14939) | Visual Number Reasoning | MC | Python Program generated/Web Collection/Real life photos | 1.91 | [Repo](https://wwwtttjjj.github.io/VisNumBench/) |


### 💬 统一模型基准

| 数据集 | 任务 | 评估协议 | 标注者 | 规模 (K) | 代码 / 站点 |
|---------|------|---------------|------------|----------|-------------|
| [ROVER](https://openreview.net/pdf?id=gu3DRaDWiI) | Reciprocal Cross-Modal Reasoning | Visual Gen + Verbal Gen Eval | Human | 1.3 (1,876 images) | [Paper](https://openreview.net/pdf?id=gu3DRaDWiI) |
|| [RealUnify](https://arxiv.org/pdf/2509.24897) | Math, World knowledge, Image Gen | Direct & StepWise Eval (Sec 3.3) | Script & Humanverification | 1.0 | [Repo](https://github.com/FrankYang-17/RealUnify) |
| [Uni-MMMU](https://arxiv.org/abs/2510.13759) | Science, Code, Image Gen | DreamSim (Image Gen Eval) & String Matching (Understanding Eval) | - | 1.0 | [Repo](https://vchitect.github.io/Uni-MMMU-Project) |


### 🎞️ 视频理解

| 数据集 | 任务 | 评估协议 | 标注者 | 规模 (K) | 代码 / 站点 |
|---------|------|---------------|------------|----------|-------------|
| [VideoGAIA](https://arxiv.org/abs/2608.14718) | Agentic Video Understanding (tool-augmented multi-turn) | Human/model co-designed, triple-expert-verified | Expert | 0.27 (271 tasks) | [Paper](https://arxiv.org/abs/2608.14718) |
| [OmniAssistBench](https://arxiv.org/abs/2608.21360) | Real-Time Omni-LLM Assistants | Multi-turn guided interaction with predefined route priors | Expert (>1000 h) | - | [Project](https://xianyunsun.github.io/OmniAssistBench/) |
| [EgoMonth](https://arxiv.org/abs/2608.13113) | Month-Level Egocentric Video / Long-Term Spatiotemporal Memory | 14-task Schema Consolidation / Episodic Indexing / Cascading Reasoning | Human | 1.44 (300+ h, 20 participants) | [Paper](https://arxiv.org/abs/2608.13113) |
| [Video-IFBench](https://arxiv.org/abs/2608.25529) | Instruction Following in Video Understanding | - | - | - | [Paper](https://arxiv.org/abs/2608.25529) |
| [GST-Bench](https://arxiv.org/abs/2608.05747) | Global Spatial Awareness from Continuous Video | Long-traversal scene integration (vs. single-viewpoint local perception) | - | - | [Paper](https://arxiv.org/abs/2608.05747) |
| [ChronoVision](https://arxiv.org/abs/2608.05631) | Multi-step Temporal Reasoning | Latent state reconstruction | - | - | [Paper](https://arxiv.org/abs/2608.05631) |
| [MMOU](https://arxiv.org/abs/2603.14145) | Omni-modal Long Video Understanding | MC | Human | 15 (9,038 videos) | [Paper](https://arxiv.org/abs/2603.14145) |
| [Video-MMMU](https://arxiv.org/abs/2501.13826) | Knowledge Acquisition from Professional Videos | MC + Knowledge Gain | Expert | 0.9 (300 videos) | [Paper](https://arxiv.org/abs/2501.13826) |
| [MMVU](https://arxiv.org/abs/2501.12380) | Expert-Level Multi-Discipline Video Understanding | MC | Expert | 3 (27 subjects) | [Paper](https://arxiv.org/abs/2501.12380) |
|| [VideoHallu](https://arxiv.org/abs/2505.01481) | Video Understanding | LLM Eval | Human | 3.2 | [Repo](https://github.com/zli12321/VideoHallu) |
| [Video SimpleQA](https://arxiv.org/abs/2503.18923) | Video Understanding | LLM Eval | Human | 2.03 | [Repo](https://videosimpleqa.github.io) |
| [MovieChat](https://arxiv.org/abs/2307.16449) | Video Understanding | LLM Eval | Human | 1 | [Repo](https://rese1f.github.io/MovieChat/) |
| [Perception‑Test](https://arxiv.org/pdf/2305.13786) | Video Understanding | MC | Crowd | 11.6 | [Repo](https://github.com/google-deepmind/perception_test) |
| [VideoMME](https://arxiv.org/pdf/2405.21075) | Video Understanding | MC | Experts | 2.7 | [Site](https://video-mme.github.io/) |
| [EgoSchem](https://arxiv.org/pdf/2308.09126) | Video Understanding | MC | Synth / Human | 5 | [Site](https://egoschema.github.io/) |
| [Inst‑IT‑Bench](https://arxiv.org/abs/2412.03565) | Fine‑grained Image & Video | MC & LLM | Human / Synth | 2 | [Repo](https://github.com/inst-it/inst-it) |


### 💬 多模态对话

| 数据集 | 任务 | 评估协议 | 标注者 | 规模 (K) | 代码 / 站点 |
|---------|------|---------------|------------|----------|-------------|
| [VisionArena](https://arxiv.org/abs/2412.08687) | Multimodal Conversation | Pairwise Pref | Human | 23 | [Repo](https://huggingface.co/lmarena-ai) |



### 🧠 多模态通用智能

| 数据集 | 任务 | 评估协议 | 标注者 | 规模 (K) | 代码 / 站点 |
|---------|------|---------------|------------|----------|-------------|
| [StateSight](https://arxiv.org/abs/2608.20414) | Latent Spatial-State Reconstruction | Procedural cube-net / occluded-tower / connected-component tasks; StateSight-Steps 提供中间视觉状态 | Synth + oracle | 0.9 (300 items × 3 families) + 0.9 with interleaved steps | [Paper](https://arxiv.org/abs/2608.20414) |
| [GUI-Primitives](https://arxiv.org/abs/2608.21832) | Spatial Reasoning in GUI Grounding | 7 种空间关系；对比式点框判定 | Human validated | 0.99 (994 pairs) | [Paper](https://arxiv.org/abs/2608.21832) |
| [MBA](https://arxiv.org/abs/2608.11616) | Real-World Business Ideation Agents | 面向真实商业创意任务的多模态智能体质量评测 | - | - | [Paper](https://arxiv.org/abs/2608.11616) |
| [HumanCLAW](https://arxiv.org/abs/2607.27180) | Can a VLM Act Through a Body? | Decouples the decision from motor control so failures attribute to perception, planning, or actuation | - | - | [Paper](https://arxiv.org/abs/2607.27180) |
| [PerceptionBench](https://arxiv.org/abs/2607.24957) | Atomic Visual Perception | Decomposes perception into primitive operations rather than end-task accuracy | - | - | [Paper](https://arxiv.org/abs/2607.24957) |
| [C$^3$PO](https://arxiv.org/abs/2608.05381) | Cross-Modal Composition & Counterfactuals (omni-modal) | Compositional and counterfactual probes for any-to-any models | - | - | [Paper](https://arxiv.org/abs/2608.05381) |
| [OmniEarth](https://arxiv.org/abs/2603.09471) | Geospatial / Remote Sensing VLM Eval | MC + Open VQA | Human (verified) | 44.2 (9,275 images, 28 tasks) | [Paper](https://arxiv.org/abs/2603.09471) |
|| [MultiHaystack](https://arxiv.org/abs/2603.05697) | Multimodal Retrieval & Reasoning | Retrieval + QA | Human | 0.75 (46K+ candidates) | [Paper](https://arxiv.org/abs/2603.05697) |
|| [DatBench](https://arxiv.org/abs/2601.02316) | Discriminative, Faithful VLM Eval | MC (format-aware) | Synth | - | [Paper](https://arxiv.org/abs/2601.02316) |
|| [MMLU](https://arxiv.org/pdf/2009.03300) | General MM | MC | Human | 15.9 | [Repo](https://github.com/hendrycks/test) |
| [MMStar](https://arxiv.org/pdf/2403.20330) | General MM | MC | Human | 1.5 | [Site](https://mmstar-benchmark.github.io/) |
| [NaturalBench](https://arxiv.org/pdf/2410.14669) | General MM | Yes/No, MC | Human | 10 | [HF](https://huggingface.co/datasets/BaiqiL/NaturalBench) |
| [PHYSBENCH](https://arxiv.org/pdf/2501.16411) | Visual Math Reasoning | MC | Grad STEM | 0.10 | [Repo](https://github.com/USC-GVL/PhysBench) |


### 🔎 视觉推理 / VQA（含多语言与 OCR）

| 数据集 | 任务 | 评估协议 | 标注者 | 规模 (K) | 代码 / 站点 |
|---------|------|---------------|------------|----------|-------------|
| [EMMA](https://arxiv.org/abs/2501.05444) | Visual Reasoning | MC | Human + Synth | 2.8 | [Repo](emma-benchmark.github.io) |
| [MMTBENCH](https://arxiv.org/pdf/2404.16006) | Visual Reasoning & QA | MC | AI Experts | 30.1 | [Repo](https://github.com/tylin/coco-caption) |
| [MM‑Vet](https://arxiv.org/pdf/2308.02490) | OCR / Visual Reasoning | LLM Eval | Human | 0.2 | [Repo](https://github.com/yuweihao/MM-Vet) |
| [MM‑En/CN](https://arxiv.org/pdf/2307.06281) | Multilingual MM Understanding | MC | Human | 3.2 | [Repo](https://github.com/open-compass/VLMEvalKit) |
| [GQA](https://arxiv.org/abs/2305.13245) | Visual Reasoning & QA | Answer Match | Seed + Synth | 22 | [Site](https://cs.stanford.edu/people/dorarad/gqa) |
| [VCR](https://arxiv.org/abs/1811.10830) | Visual Reasoning & QA | MC | MTurks | 290 | [Site](https://visualcommonsense.com/) |
| [VQAv2](https://arxiv.org/pdf/1505.00468) | Visual Reasoning & QA | Yes/No, Ans Match | MTurks | 1100 | [Repo](https://github.com/salesforce/LAVIS/blob/main/dataset_card/vqav2.md) |
| [MMMU](https://arxiv.org/pdf/2311.16502) | Visual Reasoning & QA | Ans Match, MC | College | 11.5 | [Site](https://mmmu-benchmark.github.io/) |
| [MMMU-Pro](https://arxiv.org/abs/2409.02813) | Visual Reasoning & QA | Ans Match, MC | College | 5.19 | [Site](https://mmmu-benchmark.github.io/) |
| [R1‑Onevision](https://arxiv.org/pdf/2503.10615) | Visual Reasoning & QA | MC | Human | 155 | [Repo](https://github.com/Fancy-MLLM/R1-Onevision) |
| [VLM²‑Bench](https://arxiv.org/pdf/2502.12084) | Visual Reasoning & QA | Ans Match, MC | Human | 3 | [Site](https://vlm2-bench.github.io/) |
| [VisualWebInstruct](https://arxiv.org/pdf/2503.10582) | Visual Reasoning & QA | LLM Eval | Web | 0.9 | [Site](https://tiger-ai-lab.github.io/VisualWebInstruct/) |


### 📝 视觉文本 / 文档理解（含图表）

| 数据集 | 任务 | 评估协议 | 标注者 | 规模 (K) | 代码 / 站点 |
|---------|------|---------------|------------|----------|-------------|
| [ExtractBench](https://arxiv.org/abs/2607.29677) | Schema-Guided Enterprise Document Extraction | Scored against a target schema rather than free-form answers | - | - | [Paper](https://arxiv.org/abs/2607.29677) |
| [ConfBench](https://arxiv.org/abs/2608.01792) | Confidence Calibration on Document Extraction | Asks whether the model knows when it is wrong, not only whether it is right | - | - | [Paper](https://arxiv.org/abs/2608.01792) |
| [TableVision](https://arxiv.org/abs/2604.03660) | Spatially Grounded Table Reasoning | 3-level Cognitive Eval | Human | 6.8 (13 sub-categories) | [Paper](https://arxiv.org/abs/2604.03660) |
| [MMESGBench](https://arxiv.org/abs/2507.18932) | Multimodal Long-Document ESG QA (Single-/Cross-Page, Unanswerable) | Ans Match | Human-AI (Expert-Validated) | 0.93 | [Repo](https://github.com/Zhanglei1103/MMESGBench) |
| [TextVQA](https://arxiv.org/pdf/1904.08920) | Visual Text Understanding | Ans Match | Expert | 28.6 | [Repo](https://github.com/facebookresearch/mmf) |
| [DocVQA](https://arxiv.org/pdf/2007.00398) | Document VQA | Ans Match | Crowd | 50 | [Site](https://www.docvqa.org/) |
| [ChartQA](https://arxiv.org/abs/2203.10244) | Chart Graphic Understanding | Ans Match | Crowd / Synth | 32.7 | [Repo](https://github.com/vis-nlp/ChartQA) |


### 🌄 文本到图像生成

| 数据集 | 任务 | 评估协议 | 标注者 | 规模 (K) | 代码 / 站点 |
|---------|------|---------------|------------|----------|-------------|
| [Sci-VBench](https://arxiv.org/abs/2608.09873) | Knowledge- & Reasoning-Intensive Video Generation (Science) | 基于评分标准（Prompt Grounding、科学/因果正确性）；MLLM-as-Judge 已校准 | Expert | 1.25 (1,253 prompts × 60 subjects) | [Paper](https://arxiv.org/abs/2608.09873) |
| [PAWBench](https://arxiv.org/abs/2608.27345) | Probabilistically Aligned World Modeling | PAWEval —— 多次 rollout 得到经验分布 | Reference distributions | 50 场景 × 11 系统 | [Paper](https://arxiv.org/abs/2608.27345) |
| [VGI-Bench](https://arxiv.org/abs/2608.19583) | Visual Intelligence in Video Generation Models | 探测生成器自身的场景理解 | - | - | [Paper](https://arxiv.org/abs/2608.19583) |
| [FilmBench](https://arxiv.org/abs/2607.24241) | Film-Grade Cinematic Video Generation | Craft criteria — shot grammar, continuity, staging | - | - | [Paper](https://arxiv.org/abs/2607.24241) |
| [MPIE-Bench](https://arxiv.org/abs/2607.27616) | Anatomically Plausible Multi-Person Interaction Editing | Anatomical plausibility under multi-subject edits | - | - | [Paper](https://arxiv.org/abs/2607.27616) |
| [MultiBanana](https://arxiv.org/abs/2511.22989) | Multi-Reference Image Generation & Editing (up to 8 references) | MLLM 评审（Gemini 2.5、GPT-5），五项标准，1–10 分 | Gemini + 人工检查 | 3.77（3,769 个任务） | [Repo](https://github.com/matsuolab/multibanana) |
| [MSCOCO‑30K](https://arxiv.org/pdf/1405.0312) | Text‑to‑Image | BLEU, ROUGE, Sim | MTurks | 30 | [Site](https://cocodataset.org/#home) |
| [GenAI‑Bench](https://arxiv.org/pdf/2406.13743) | Text‑to‑Image | Human Rating | Human | 80 | [HF](https://huggingface.co/datasets/BaiqiL/GenAI-Bench) |


### 🚨 幻觉检测 / 控制

| 数据集 | 任务 | 评估协议 | 标注者 | 规模 (K) | 代码 / 站点 |
|---------|------|---------------|------------|----------|-------------|
| [HallusionBench](https://arxiv.org/pdf/2310.14566) | Hallucination | Yes/No | Human | 1.13 | [Repo](https://github.com/tianyi-lab/HallusionBench) |
| [POPE](https://arxiv.org/pdf/2305.10355) | Hallucination | Yes/No | Human | 9 | [Repo](https://github.com/RUCAIBox/POPE) |
| [CHAIR](https://arxiv.org/pdf/1809.02156) | Hallucination | Yes/No | Human | 124 | [Repo](https://github.com/LisaAnne/Hallucination) |
| [MHalDetect](https://arxiv.org/abs/2308.06394) | Hallucination | Ans Match | Human | 4 | [Repo](https://github.com/LisaAnne/Hallucination) |
| [Hallu‑Pi](https://arxiv.org/abs/2408.01355) | Hallucination | Ans Match | Human | 1.26 | [Repo](https://github.com/NJUNLP/Hallu-PI) |
| [HallE‑Control](https://arxiv.org/abs/2310.01779) | Hallucination | Yes/No | Human | 108 | [Repo](https://github.com/bronyayang/HallE_Control) |
| [AutoHallusion](https://arxiv.org/pdf/2406.10900) | Hallucination | Ans Match | Synth | 3.129 | [Repo](https://github.com/wuxiyang1996/AutoHallusion) |
| [BEAF](https://arxiv.org/abs/2407.13442) | Hallucination | Yes/No | Human | 26 | [Site](https://beafbench.github.io/) |
| [GAIVE](https://arxiv.org/abs/2306.14565) | Hallucination | Ans Match | Synth | 320 | [Repo](https://github.com/FuxiaoLiu/LRV-Instruction) |
| [HalEval](https://arxiv.org/abs/2402.15721) | Hallucination | Yes/No | Crowd / Synth | 2 | [Repo](https://github.com/WisdomShell/hal-eval) |
| [AMBER](https://arxiv.org/abs/2311.07397) | Hallucination | Ans Match | Human | 15.22 | [Repo](https://github.com/junyangwang0410/AMBER) |


### 2.3. <a name='DatasetforEmbodiedVLM'></a> 具身 VLM 的基准、仿真器与生成模型

> 涵盖机器人导航 / 操作仿真器、自动驾驶、世界模型等。

| 基准                                                                                                                                     |             领域              |                类型                |                                                     		项目					                                                     |
|-----------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------:|:----------------------------------:|:----------------------------------------------------------------------------------------------------------------------:|
| [RoboQuest](https://arxiv.org/abs/2610.10388) | Robotics (Mobile Manipulation) | Benchmark + Dataset | [Website](https://declare-lab.github.io/RoboQuest/), [Github Repo](https://github.com/declare-lab/RoboQuest) |
| [OSReward](https://arxiv.org/abs/2607.28609) | Computer-Use Agents | Cross-platform reward-model evaluation | [Paper](https://arxiv.org/abs/2607.28609) |
| [Drive-Bench](https://arxiv.org/abs/2501.04003) | Embodied AI | Autonomous Driving | [Website](https://drive-bench.github.io)  |
| [Habitat](https://arxiv.org/pdf/1904.01201), [Habitat 2.0](https://arxiv.org/pdf/2106.14405), [Habitat 3.0](https://arxiv.org/pdf/2310.13724) |      Robotics (Navigation)      |        Simulator + Dataset         |                                           [Website](https://aihabitat.org/)                                            |
| [Gibson](https://arxiv.org/pdf/1808.10654)                                                                                                    |      Robotics (Navigation)      |        Simulator + Dataset         |           [Website](http://gibsonenv.stanford.edu/), [Github Repo](https://github.com/StanfordVL/GibsonEnv)            |
| [iGibson1.0](https://arxiv.org/pdf/2012.02924), [iGibson2.0](https://arxiv.org/pdf/2108.03272)                                                |      Robotics (Navigation)      |        Simulator + Dataset         |            [Website](https://svl.stanford.edu/igibson/), [Document](https://stanfordvl.github.io/iGibson/)             |
| [Isaac Gym](https://arxiv.org/pdf/2108.10470)                                                                                                 |      Robotics (Navigation)      |             Simulator              |      [Website](https://developer.nvidia.com/isaac-gym), [Github Repo](https://github.com/isaac-sim/IsaacGymEnvs)       |
| [Isaac Lab](https://arxiv.org/pdf/2301.04195)                                                                                                 |      Robotics (Navigation)      |             Simulator              | [Website](https://isaac-sim.github.io/IsaacLab/main/index.html), [Github Repo](https://github.com/isaac-sim/IsaacLab)  |
| [AI2THOR](https://arxiv.org/abs/1712.05474) |  Robotics (Navigation)      |             Simulator | [Website](https://ai2thor.allenai.org/), [Github Repo](https://github.com/allenai/ai2thor)  |
| [ProcTHOR](https://arxiv.org/abs/2206.06994) |  Robotics (Navigation)      |              Simulator + Dataset | [Website](https://procthor.allenai.org/), [Github Repo](https://github.com/allenai/procthor)  |
| [VirtualHome](https://arxiv.org/abs/1806.07011) |  Robotics (Navigation)      |              Simulator | [Website](http://virtual-home.org/), [Github Repo](https://github.com/xavierpuigf/virtualhome)  |
| [ThreeDWorld](https://arxiv.org/abs/2007.04954) | Robotics (Navigation)      |              Simulator | [Website](https://www.threedworld.org/), [Github Repo](https://github.com/threedworld-mit/tdw)  |
| [VIMA-Bench](https://arxiv.org/pdf/2210.03094)                                                                                                |     Robotics (Manipulation)     |             Simulator              |                [Website](https://vimalabs.github.io/), [Github Repo](https://github.com/vimalabs/VIMA)                 |
| [VLMbench](https://arxiv.org/pdf/2206.08522)                                                                                                  |     Robotics (Manipulation)     |             Simulator              |                                 [Github Repo](https://github.com/eric-ai-lab/VLMbench)                                 |
| [CALVIN](https://arxiv.org/pdf/2112.03227)                                                                                                    |     Robotics (Manipulation)     |             Simulator              |              [Website](http://calvin.cs.uni-freiburg.de/), [Github Repo](https://github.com/mees/calvin)               |
| [GemBench](https://arxiv.org/pdf/2410.01345)                                                                                                  |     Robotics (Manipulation)     |             Simulator              | [Website](https://www.di.ens.fr/willow/research/gembench/), [Github Repo](https://github.com/vlc-robot/robot-3dlotus/) | 
| [WebArena](https://arxiv.org/pdf/2307.13854)                                                                                                  |            Web Agent            |             Simulator              |                [Website](https://webarena.dev/), [Github Repo](https://github.com/web-arena-x/webarena)                |
| [UniSim](https://openreview.net/pdf?id=sFyTZEqmUY)                                                                                            |     Robotics (Manipulation)     |   Generative Model, World Model    |                                [Website](https://universal-simulator.github.io/unisim/)                                |
| [GAIA-1](https://arxiv.org/pdf/2309.17080)                                                                                                    | Robotics (Automonous Driving)   |   Generative Model, World Model    |                                [Website](https://wayve.ai/thinking/introducing-gaia1/)                                 |                                                                                                   
| [LWM](https://arxiv.org/pdf/2402.08268)                                                                                                       |           Embodied AI           |   Generative Model, World Model    |        [Website](https://largeworldmodel.github.io/lwm/), [Github Repo](https://github.com/LargeWorldModel/LWM)        |
| [Genesis](https://github.com/Genesis-Embodied-AI/Genesis)                                                                                     |           Embodied AI           |   Generative Model, World Model    |                             [Github Repo](https://github.com/Genesis-Embodied-AI/Genesis)                              |
| [EMMOE](https://arxiv.org/pdf/2503.08604) | Embodied AI | Generative Model, World Model | [Paper](https://arxiv.org/pdf/2503.08604)  |
| [RoboGen](https://arxiv.org/pdf/2311.01455) | Embodied AI | Generative Model, World Model | [Website](https://robogen-ai.github.io/)  |
| [UnrealZoo](https://arxiv.org/abs/2412.20977) | Embodied AI (Tracking, Navigation, Multi Agent)| Simulator | [Website](http://unrealzoo.site/) | 


##  3. <a name='posttraining'></a>⚒️ 后训练 / 对齐

> 涵盖 RL 对齐、监督微调、相关开源仓库与提示工程。

### 3.1.  <a name='alignment'></a>VLM 强化学习对齐

| 标题 | 年份 | 论文 | RL 方法 | 代码 |
|----------------|------|--------|---------|------|
| TimeLens2: Generalist Video Temporal Grounding with Multimodal LLMs | 2026/07 | [Paper](https://arxiv.org/abs/2607.17423) | GRPO with temporal rewards | [Code](https://github.com/MCG-NJU/TimeLens2) |
| Video-o3: Native Interleaved Clue Seeking for Long Video Multi-Hop Reasoning | 2026 (ICML) | [Paper](https://proceedings.mlr.press/v306/zeng26y.html) | SFT + trajectory-guided RL | [Code](https://github.com/MCG-NJU/Video-o3) |
| Miles v0.1: Production-Level Post-Training | 09/08/2026 | [Paper](https://arxiv.org/abs/2609.08368) | 开源全栈异步 agentic RL；在 **GLM-5.2 744B-A40B MoE** 上 64 卡 NVIDIA GB300 演示（中位步耗 263 秒） | [Code](https://github.com/radixark/miles) |
| Reason Through the Latent! (CVRR) | 09/06/2026 | [Paper](https://arxiv.org/abs/2609.06746) | 因果视觉递归推理 —— 解码前**丢弃视觉 KV 缓存**，强制依赖递归状态；V*, MMVP, BLINK, MME-RealWorld-Lite 上表现强劲 | - |
| Tail-Likelihood Reinforcement Learning (TailRL) | 09/02/2026 | [Paper](https://arxiv.org/abs/2609.02987) | Tail-likelihood objective (log-probability of exceeding a random reward threshold); gradient is a harmonic mixture of Best-of-k gradients; drop-in replacement for the GRPO/RLOO advantage; GUI grounding with Qwen2.5-VL-3B/7B on ScreenSpot-Pro | [Code](https://github.com/Zanette-Labs/TailRL) |
| Beyond Data Scaling: Representation-Centric Continued Pre-training for VLAs (VLAct) | 08/27/2026 | [Paper](https://arxiv.org/abs/2608.27550) | 保留 VLM 先验 + 多头连续动作联合监督 + 跨形体部分统一；**仅用 20% 轨迹**即得 LIBERO-Plus 82.6%、RoboTwin 2.0 92.5% | [Project](https://starvla.github.io/VLAct) |
| Co-RL: Unsupervised Reasoning Emerges from Diverse Cohort in Multi-Agent RL | 08/18/2026 | [Paper](https://arxiv.org/abs/2608.17253) | 多智能体协作 RL 用同伴奖励 —— **无需真值标签**；7 个 LLM 基准平均提升 3.0–8.6%，4 个 VLM 基准平均提升 2.3–7.2% | [Code](https://github.com/DrStranded/Co-RL) |
| Spatial Memory Agent | 08/13/2026 | [Paper](https://arxiv.org/abs/2608.12743) | 经验驱动的运行时 —— 通过验证器引导的反思，自我进化**冻结** VLM 的空间推理，蒸馏出的经验按 Transfer Reliability Score 打分并检索 | - |
| Evidence-RL: Towards Evidence-intensive Visual Reasoning | 08/08/2026 | [Paper](https://arxiv.org/abs/2608.08021) | **反事实证据解耦**融入 GRPO —— 在无证据标注、无推理开销的前提下奖励基于证据的答案；9 个基准 × 4 个骨干均有增益 | - |
| Vero: An Open RL Recipe for General Visual Reasoning | 04/2026 | [Paper](https://arxiv.org/html/2604.04917v1) | Task-routed rewards; GRPO-based | [Code](https://github.com/TIGER-AI-Lab/Vero) |
| wDPO: Winsorized Direct Preference Optimization for Robust Alignment | 03/2026 | [Paper](https://arxiv.org/abs/2603.07211) | wDPO | - |
|| f-GRPO and Beyond: Divergence-Based RL for General LLM Alignment | 02/2026 | [Paper](https://arxiv.org/abs/2602.05946) | f-GRPO / f-HAL | - |
|| From Sight to Insight: Improving Visual Reasoning of MLLMs via Reinforcement Learning | 01/2026 | [Paper](https://arxiv.org/abs/2601.00215) | GRPO (6 reward functions) | - |
|| SaFeR-VLM: Safety-Aware Reinforcement Learning for Multimodal Reasoning | 2026 (ICLR) | [Paper](https://openreview.net/pdf/4f379d45027946b58a820908fd3a1711d66daa85.pdf) | GRPO + safety reward | - |
|| SAIL-RL: Guiding MLLMs in When and How to Think via Dual-Reward RL Tuning | 11/2025 | [Paper](https://arxiv.org/abs/2511.02280) | Dual-Reward (Thinking + Judging) | - |
|| GIFT: Group-relative Implicit Fine Tuning Integrates GRPO with DPO and UNA | 10/2025 | [Paper](https://arxiv.org/abs/2510.23868) | GIFT (convex MSE loss) | - |
|| Game-RL: Synthesizing Multimodal Verifiable Game Data to Boost VLMs' General Reasoning | 10/12/2025 | [Paper](https://arxiv.org/abs/2505.13886) | GRPO | - |
| Vision-Zero: Scalable VLM Self-Improvement via Strategic Gamified Self-Play | 09/29/2025 | [Paper](https://www.arxiv.org/abs/2509.25541) | GRPO | - |
| Vision-SR1: Self-rewarding vision-language model via reasoning decomposition | 08/26/2025 | [Paper](https://arxiv.org/abs/2508.19652) | GRPO | - |
| Group Sequence Policy Optimization | 06/24/2025 | [Paper](https://www.arxiv.org/abs/2507.18071) | GSPO | - |
| Visionary-R1: Mitigating Shortcuts in Visual Reasoning with Reinforcement Learning | 05/20/2025 | [Paper](https://arxiv.org/abs/2505.14677) | GRPO | - |
| VideoChat-R1: Enhancing Spatio-Temporal Perception via Reinforcement Fine-Tuning | 2025/04/10 | [Paper](https://arxiv.org/abs/2504.06958) | GRPO | [Code](https://github.com/OpenGVLab/VideoChat-R1) |
| OpenVLThinker: An Early Exploration to Complex Vision-Language Reasoning via Iterative Self-Improvement | 2025/03/21 | [Paper](https://arxiv.org/abs/2503.17352) | GRPO | [Code](https://github.com/yihedeng9/OpenVLThinker) |
| Boosting the Generalization and Reasoning of Vision Language Models with Curriculum Reinforcement Learning | 2025/03/10 | [Paper](https://arxiv.org/abs/2503.07065) | GRPO | [Code](https://github.com/ding523/Curr_REFT) |
| OmniAlign-V: Towards Enhanced Alignment of MLLMs with Human Preference | 2025 | [Paper](https://arxiv.org/abs/2502.18411) | DPO | [Code](https://github.com/PhoenixZ810/OmniAlign-V) |
| Multimodal Open R1/R1-Multimodal-Journey | 2025 | - | GRPO | [Code](https://github.com/EvolvingLMMs-Lab/open-r1-multimodal) |
| R1-VL: Learning to Reason with Multimodal Large Language Models via Step-wise Group Relative Policy Optimization | 2025 | [Paper](https://arxiv.org/abs/2503.12937) | GRPO | [Code](https://github.com/jingyi0000/R1-VL) |
| Agent-R1: Training Powerful LLM Agents with End-to-End Reinforcement Learning | 2025 | - | PPO/REINFORCE++/GRPO | [Code](https://github.com/0russwest0/Agent-R1) |
| MM-Eureka: Exploring Visual Aha Moment with Rule-based Large-scale Reinforcement Learning | 2025 | [Paper](https://arxiv.org/abs/2503.07365) | [REINFORCE Leave-One-Out (RLOO)](https://openreview.net/pdf?id=r1lgTGL5DE) | [Code](https://github.com/ModalMinds/MM-EUREKA) |
| MM-RLHF: The Next Step Forward in Multimodal LLM Alignment | 2025 | [Paper](https://arxiv.org/abs/2502.10391) | DPO | [Code](https://github.com/Kwai-YuanQi/MM-RLHF) |
| LMM-R1: Empowering 3B LMMs with Strong Reasoning Abilities Through Two-Stage Rule-Based RL | 2025 | [Paper](https://arxiv.org/pdf/2503.07536) | PPO | [Code](https://github.com/TideDra/lmm-r1) |
| Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models | 2025 | [Paper](https://arxiv.org/pdf/2503.06749) | GRPO | [Code](https://github.com/Osilly/Vision-R1) |
| Unified Reward Model for Multimodal Understanding and Generation | 2025 | [Paper](https://arxiv.org/abs/2503.05236) | DPO | [Code](https://github.com/CodeGoat24/UnifiedReward) |
| Can We Generate Images with CoT? Let's Verify and Reinforce Image Generation Step by Step | 2025 | [Paper](https://arxiv.org/pdf/2501.13926) | DPO | [Code](https://github.com/ZiyuGuo99/Image-Generation-CoT) |
| All Roads Lead to Likelihood: The Value of Reinforcement Learning in Fine-Tuning | 2025 | [Paper](https://arxiv.org/pdf/2503.01067) | Online RL | - |
| Video-R1: Reinforcing Video Reasoning in MLLMs | 2025 | [Paper](https://arxiv.org/abs/2503.21776) | GRPO | [Code](https://github.com/tulerfeng/Video-R1) |

### 3.2. <a name='sft'></a>VLM 监督微调 (SFT)
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| OneStreamer: Unifying Perception, Memory, and Proactive Response in Streaming Video Interaction | 2026/10 | [Paper](https://arxiv.org/abs/2610.01762) | - | [Code](https://github.com/MCG-NJU/OneStreamer) |
| VideoChat3: Fully Open Video MLLM for Efficient and Generalist Video Understanding | 2026/07 | [Paper](https://arxiv.org/abs/2607.14935) | - | [Code](https://github.com/MCG-NJU/VideoChat3) |
| JoyAI-VL-Interaction: Real-Time Vision-Language Interaction Intelligence | 2026/06 | [Paper](https://arxiv.org/abs/2606.14777) | - | [Code](https://github.com/jd-opensource/JoyAI-VL-Interaction) |
| Towards Physics of Multimodal Pretraining: Knowledge Flow, Modality Synergy, Early Unification, and Recipes | 08/2026 | [Paper](https://arxiv.org/abs/2608.05000) | - | - |
| SpatialCLI: Learning to Reason With Spatial Tools, Then Without Them | 07/2026 | [Paper](https://huggingface.co/papers/2607.27703) | - | - |
| AGFT: Alignment-Guided Fine-Tuning for Zero-Shot Adversarial Robustness of VLMs | 2026/03 | [Paper](https://arxiv.org/abs/2603.29410) | - | - |
|| CoVFT: Context-aware Visual Fine-tuning for Multimodal Large Language Models | 2026/03 | [Paper](https://arxiv.org/abs/2603.21077) | - | - |
|| MERGETUNE: Continued Fine-Tuning of Vision-Language Models | 2026/01 (ICLR 2026) | [Paper](https://arxiv.org/abs/2601.10497) | - | - |
|| Mask Fine-Tuning (MFT): Unlocking Hidden Capabilities in Vision-Language Models | 2025/12 | [Paper](https://arxiv.org/abs/2512.23073) | - | - |
|| Image-LoRA: Towards Minimal Fine-Tuning of VLMs | 2025/12 | [Paper](https://arxiv.org/abs/2512.19219) | - | - |
|| Reassessing the Role of Supervised Fine-Tuning: An Empirical Study in VLM Reasoning | 2025/12 | [Paper](https://arxiv.org/abs/2512.12690) | - | - |
|| Eagle 2.5: Boosting Long-Context Post-Training for Frontier Vision-Language Models | 2025/04/21 | [Paper](https://arxiv.org/abs/2504.15271) | [Website](https://nvlabs.github.io/EAGLE/) | [Code](https://github.com/NVlabs/EAGLE) |
| OMNICAPTIONER: One Captioner to Rule Them All | 2025/04/09 | [Paper](https://arxiv.org/abs/2504.07089) | [Website](https://alpha-innovator.github.io/OmniCaptioner-project-page/) | [Code](https://github.com/Alpha-Innovator/OmniCaptioner) |
| Inst-IT: Boosting Multimodal Instance Understanding via Explicit Visual Prompt Instruction Tuning | 2024 | [Paper](https://arxiv.org/abs/2412.03565) | [Website](https://github.com/Alpha-Innovator/OmniCaptioner) | [Code](https://github.com/inst-it/inst-it) |
| LLaVolta: Efficient Multi-modal Models via Stage-wise Visual Context Compression | 2024 | [Paper](https://arxiv.org/pdf/2406.20092) | [Website](https://beckschen.github.io/llavolta.html) | [Code](https://github.com/Beckschen/LLaVolta) |
| ViTamin: Designing Scalable Vision Models in the Vision-Language Era | 2024 | [Paper](https://arxiv.org/pdf/2404.02132) | [Website](https://beckschen.github.io/vitamin.html) | [Code](https://github.com/Beckschen/ViTamin) |
| Espresso: High Compression For Rich Extraction From Videos for Your Vision-Language Model | 2024 | [Paper](https://arxiv.org/pdf/2412.04729) | - | - |
| Should VLMs be Pre-trained with Image Data? | 2025 | [Paper](https://arxiv.org/pdf/2503.07603) | - | - |
| VisionArena: 230K Real World User-VLM Conversations with Preference Labels |  2024 | [Paper](https://arxiv.org/pdf/2412.08687) | - | [Code](https://huggingface.co/lmarena-ai) |

### 3.3. <a name='vlm_github'></a>VLM 对齐相关开源仓库
| 项目 | 仓库链接 |
|----------------|----------------|
|Verl|[🔗 GitHub](https://github.com/volcengine/verl) |
|EasyR1|[🔗 GitHub](https://github.com/hiyouga/EasyR1) |
|OpenR1|[🔗 GitHub](https://github.com/EvolvingLMMs-Lab/open-r1-multimodal) |
| LLaMAFactory | [🔗 GitHub](https://github.com/hiyouga/LLaMA-Factory) |
| MM-Eureka-Zero | [🔗 GitHub](https://github.com/ModalMinds/MM-EUREKA/tree/main) |
| MM-RLHF | [🔗 GitHub](https://github.com/Kwai-YuanQi/MM-RLHF) |
| LMM-R1 | [🔗 GitHub](https://github.com/TideDra/lmm-r1) |

### 3.4. <a name='vlm_prompt_engineering'></a>提示工程 / 提示优化
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| Efficient Test-Time Prompt Tuning for Vision-Language Models | 2026 (IJCV) | [Paper](https://link.springer.com/article/10.1007/s11263-026-03019-3) | - | - |
| EvoPrompt: Evolving Prompt Adaptation for Vision-Language Models | 2026/03 | [Paper](https://arxiv.org/abs/2603.09493) | - | - |
|| MMLoP: Multi-Modal Low-Rank Prompting for Efficient Vision-Language Adaptation | 2026/02 | [Paper](https://arxiv.org/abs/2602.21397) | - | - |
|| Multimodal Prompt Optimizer (MPO): Joint Optimization of Multimodal Prompts | 2025/10 | [Paper](https://arxiv.org/abs/2510.09201) | - | - |
|| Evolutionary Prompt Optimization Discovers Emergent Multimodal Reasoning Strategies | 2025/03 | [Paper](https://arxiv.org/abs/2503.23503) | - | - |
|| In-ContextEdit:EnablingInstructionalImageEditingwithIn-Context GenerationinLargeScaleDiffusionTransformer | 2025/04/30 | [Paper](https://arxiv.org/abs/2504.20690) | [Website](https://river-zhang.github.io/ICEdit-gh-pages/) | [Code](https://github.com/River-Zhang/ICEdit) |

## 4. <a name='Toolenhancement'></a> ⚒️ 应用

### 4.1 具身 VLM 智能体

| 标题 | 年份 | 论文链接 |
|----------------|------|------------|
| Intern-S2-Preview: 科学 Agentic 基础模型 —— 397B 主干 + 4B 记忆解码器（Intern-MemDec-4B）；在**不改动冻结主干**的情况下把 Biology-Instructions 平均分从 56.92 提升到 60.32 | 08/13/2026 | [Paper](https://arxiv.org/abs/2608.13505) |
| G0.5: One Autoregressive Stream for Robot Reasoning and Action | 08/12/2026 | [Paper](https://arxiv.org/abs/2608.11739) |
| LightNav-0: Eliciting VLM Spatial Intelligence for Generalist Embodied Navigation | 08/31/2026 | [Paper](https://arxiv.org/abs/2608.30935) |
| Embodied-Navigator (TAMP-Nav): 66.2% SR on R2R-CE | 08/18/2026 | [Paper](https://arxiv.org/abs/2608.17512) |
| SimpleMemVLA: Native-Video Memory for Vision-Language-Action Models | 09/06/2026 | [Paper](https://arxiv.org/abs/2609.05533) |
| UI-Mate: Open-Weight Foundation GUI Agent（UI-Mate-27B，基于 Qwen3.6-27B；OSWorld-Verified 77.0%、WindowsAgentArena 66.2%） | 08/16/2026 | [Paper](https://arxiv.org/abs/2608.15930) |
| UI-Venus-2 Technical Report —— 移动/网页/桌面通用 GUI 智能体开源基座 | 08/27/2026 | [Paper](https://arxiv.org/abs/2609.00028) |
| WM-R1: Training GUI Agents to Reason and Leverage World Models with RL | 09/01/2026 | [Paper](https://arxiv.org/abs/2608.27508) |
| ComBodied Agents: 面向"以人为中心的 Agentic AI"的新范式 | 08/14/2026 | [Paper](https://arxiv.org/abs/2608.10915) |
| Metis: Memory Foundation Model | 07/2026 | [Paper](https://huggingface.co/papers/2607.26760) |
| Aligning Cyber Space with Physical World: A Comprehensive Survey on Embodied AI | 2024 | [Paper](https://arxiv.org/pdf/2407.06886v1) |
| ScreenAI: A Vision-Language Model for UI and Infographics Understanding | 2024 | [Paper](https://arxiv.org/pdf/2402.04615) |
| ChartLlama: A Multimodal LLM for Chart Understanding and Generation | 2023 | [Paper](https://arxiv.org/pdf/2311.16483) |
| SciDoc2Diagrammer-MAF: Towards Generation of Scientific Diagrams from Documents guided by Multi-Aspect Feedback Refinement | 2024 | [📄 Paper](https://arxiv.org/pdf/2409.19242) |
| Training a Vision Language Model as Smartphone Assistant | 2024 | [Paper](https://arxiv.org/pdf/2404.08755) |
| ScreenAgent: A Vision-Language Model-Driven Computer Control Agent | 2024 | [Paper](https://arxiv.org/pdf/2402.07945) |
| Embodied Vision-Language Programmer from Environmental Feedback | 2024 | [Paper](https://arxiv.org/pdf/2310.08588) |
| VLMs Play StarCraft II: A Benchmark and Multimodal Decision Method | 2025 | [📄 Paper](https://arxiv.org/abs/2503.05383) | - | [💾 Code](https://github.com/camel-ai/VLM-Play-StarCraft2) |
| MP-GUI: Modality Perception with MLLMs for GUI Understanding | 2025 | [📄 Paper](https://arxiv.org/pdf/2503.14021) | - | [💾 Code](https://github.com/BigTaige/MP-GUI) | 


### 4.2. <a name='GenerativeVisualMediaApplications'></a>生成式视觉媒体应用
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| Motion-aware generative frame interpolation | 2026 (SCIS) | [Paper](https://link.springer.com/article/10.1007/s11432-025-4920-3) | - | [Code](https://github.com/MCG-NJU/MoG-VFI) |
| AuK (Tencent Hunyuan): 开源**语音生成与编辑**基础模型 —— 多模态 LLM + 联合训练的 VAE + 混合修正流 Transformer（MMDiT → 单流 DiT）；AuK-Flash 通过 4 步推理达成 4.5× 挂钟加速；训练量约 3.03B 指令-音频样本 / 195 万小时 | 09/08/2026 | [📄 Paper](https://arxiv.org/abs/2609.08936) | - | [💾 Code](https://github.com/Tencent-Hunyuan/AuK) |
| Chimera: Designing and Chinchilla-Scaling Hybrid Visual Diffusion Transformers | 07/2026 | [📄 Paper](https://huggingface.co/papers/2607.28611) | - | - |
| GPT4Motion: Scripting Physical Motions in Text-to-Video Generation via Blender-Oriented GPT Planning | 2023 | [📄 Paper](https://arxiv.org/pdf/2311.12631) | [🌍 Website](https://gpt4motion.github.io/) | [💾 Code](https://github.com/jiaxilv/GPT4Motion) |
| Spurious Correlation in Multimodal LLMs | 2025 | [📄 Paper](https://arxiv.org/abs/2503.08884) | - | - |
| WeGen: A Unified Model for Interactive Multimodal Generation as We Chat | 2025 |  [📄 Paper](https://arxiv.org/pdf/2503.01115) | - | [💾 Code](https://github.com/hzphzp/WeGen) |
| VideoMind: A Chain-of-LoRA Agent for Long Video Reasoning | 2025 | [📄 Paper](https://arxiv.org/pdf/2503.13444) | [🌍 Website](https://videomind.github.io/) | [💾 Code](https://github.com/yeliudev/VideoMind) |

### 4.3. <a name='RoboticsandEmbodiedAI'></a>机器人与具身智能
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| AHA: A Vision-Language-Model for Detecting and Reasoning Over Failures in Robotic Manipulation | 2024 | [📄 Paper](https://arxiv.org/pdf/2410.00371) | [🌍 Website](https://aha-vlm.github.io/) | - |
| SpatialVLM: Endowing Vision-Language Models with Spatial Reasoning Capabilities | 2024 | [📄 Paper](https://arxiv.org/pdf/2401.12168) | [🌍 Website](https://spatial-vlm.github.io/) | - |
| Vision-language model-driven scene understanding and robotic object manipulation | 2024 | [📄 Paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10711845&casa_token=to4vCckCewMAAAAA:2ykeIrubUOxwJ1rhwwakorQFAwUUBQhL_Ct7dnYBceWU5qYXiCoJp_yQkmJbmtiEVuX2jcpvB92n&tag=1) | - | - |
| Guiding Long-Horizon Task and Motion Planning with Vision Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2410.02193) | [🌍 Website](https://zt-yang.github.io/vlm-tamp-robot/) | - |
| AutoTAMP: Autoregressive Task and Motion Planning with LLMs as Translators and Checkers | 2023 | [📄 Paper](https://arxiv.org/pdf/2306.06531) | [🌍 Website](https://yongchao98.github.io/MIT-REALM-AutoTAMP/) | - |
| VLM See, Robot Do: Human Demo Video to Robot Action Plan via Vision Language Model | 2024 | [📄 Paper](https://arxiv.org/pdf/2410.08792) | - | - |
| Scalable Multi-Robot Collaboration with Large Language Models: Centralized or Decentralized Systems? | 2023 | [📄 Paper](https://arxiv.org/pdf/2309.15943) | [🌍 Website](https://yongchao98.github.io/MIT-REALM-Multi-Robot/) | - |
| DART-LLM: Dependency-Aware Multi-Robot Task Decomposition and Execution using Large Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2411.09022) | [🌍 Website](https://wyd0817.github.io/project-dart-llm/) | - |
| MotionGPT: Human Motion as a Foreign Language | 2023 | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/3fbf0c1ea0716c03dea93bb6be78dd6f-Paper-Conference.pdf) | - | [💾 Code](https://github.com/OpenMotionLab/MotionGPT) |
| Learning Reward for Robot Skills Using Large Language Models via Self-Alignment | 2024 | [📄 Paper](https://arxiv.org/pdf/2405.07162) | - | - |
| Language to Rewards for Robotic Skill Synthesis | 2023 | [📄 Paper](https://language-to-reward.github.io/assets/l2r.pdf) | [🌍 Website](https://language-to-reward.github.io/) | - |
| Eureka: Human-Level Reward Design via Coding Large Language Models | 2023 | [📄 Paper](https://arxiv.org/pdf/2310.12931) | [🌍 Website](https://eureka-research.github.io/) | - |
| Integrated Task and Motion Planning | 2020 | [📄 Paper](https://arxiv.org/pdf/2010.01083) | - | - |
| Jailbreaking LLM-Controlled Robots | 2024 | [📄 Paper](https://arxiv.org/pdf/2410.13691) | [🌍 Website](https://robopair.org/) | - |
| Robots Enact Malignant Stereotypes | 2022 | [📄 Paper](https://arxiv.org/pdf/2207.11569) | [🌍 Website](https://sites.google.com/view/robots-enact-stereotypes) | - |
| LLM-Driven Robots Risk Enacting Discrimination, Violence, and Unlawful Actions | 2024 | [📄 Paper](https://arxiv.org/pdf/2406.08824) | - | - |
| Highlighting the Safety Concerns of Deploying LLMs/VLMs in Robotics | 2024 | [📄 Paper](https://arxiv.org/pdf/2402.10340) | [🌍 Website](https://wuxiyang1996.github.io/adversary-vlm-robotics/) | - |
| EmbodiedBench: Comprehensive Benchmarking Multi-modal Large Language Models for Vision-Driven Embodied Agents | 2025 | [📄 Paper](https://arxiv.org/pdf/2502.09560) | [🌍 Website](https://embodiedbench.github.io/) | [💾 Code & Dataset](https://github.com/EmbodiedBench/EmbodiedBench) |
| Gemini Robotics: Bringing AI into the Physical World | 2025 | [📄 Technical Report](https://storage.googleapis.com/deepmind-media/gemini-robotics/gemini_robotics_report.pdf) | [🌍 Website](https://deepmind.google/technologies/gemini-robotics/) | - |
| GR-2: A Generative Video-Language-Action Model with Web-Scale Knowledge for Robot Manipulation | 2024 | [📄 Paper](https://arxiv.org/pdf/2410.06158) | [🌍 Website](https://gr2-manipulation.github.io/) | - |
| Magma: A Foundation Model for Multimodal AI Agents | 2025 | [📄 Paper](https://arxiv.org/pdf/2502.13130) | [🌍 Website](https://microsoft.github.io/Magma/) | [💾 Code](https://github.com/microsoft/Magma) |
| DayDreamer: World Models for Physical Robot Learning | 2022 | [📄 Paper](https://arxiv.org/pdf/2206.14176)| [🌍 Website](https://danijar.com/project/daydreamer/) | [💾 Code](https://github.com/danijar/daydreamer) |
| Hi Robot: Open-Ended Instruction Following with Hierarchical Vision-Language-Action Models | 2025 | [📄 Paper](https://arxiv.org/pdf/2206.14176)| - | - |
| RL-VLM-F: Reinforcement Learning from Vision Language Foundation Model Feedback | 2024 | [📄 Paper](https://arxiv.org/pdf/2402.03681)| [🌍 Website](https://rlvlmf2024.github.io/) | [💾 Code](https://github.com/yufeiwang63/RL-VLM-F) |
| KALIE: Fine-Tuning Vision-Language Models for Open-World Manipulation without Robot Data | 2024 | [📄 Paper](https://arxiv.org/pdf/2409.14066)| [🌍 Website](https://kalie-vlm.github.io/) | [💾 Code](https://github.com/gractang/kalie) |
| Unified Video Action Model | 2025 | [📄 Paper](https://arxiv.org/pdf/2503.00200)| [🌍 Website](https://unified-video-action-model.github.io/) | [💾 Code](https://github.com/ShuangLI59/unified_video_action) |
| HybridVLA: Collaborative Diffusion and Autoregression in a Unified Vision-Language-Action Model | 2025 | [📄 Paper](https://arxiv.org/abs/2503.10631)| [🌍 Website](https://hybrid-vla.github.io/) | [💾 Code](https://github.com/PKU-HMI-Lab/Hybrid-VLA) |
|| DAM-VLA: A Dynamic Action Model-Based Vision-Language-Action Framework for Robot Manipulation | 03/2026 | [📄 Paper](https://arxiv.org/abs/2603.00926) | - | - |
|| NS-VLA: Towards Neuro-Symbolic Vision-Language-Action Models | 03/2026 | [📄 Paper](https://arxiv.org/abs/2603.09542) | - | - |
|| Steerable Vision-Language-Action Policies for Embodied Reasoning and Hierarchical Control | 02/2026 | [📄 Paper](https://arxiv.org/abs/2602.13193) | - | - |
|| ST4VLA: Spatial Guided Training for Vision-Language-Action Models | 02/2026 | [📄 Paper](https://arxiv.org/abs/2602.10109) | - | - |

#### 4.3.1. <a name='Manipulation'></a>机械臂操作 (Manipulation)
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| G0.5: 一条自回归流兼顾机器人推理与行动 —— R1lite/R1pro 76.7%、零样本 DROID 82.5%、LIBERO 98.9% | 08/12/2026 | [📄 Paper](https://arxiv.org/abs/2608.11739) | - | - |
| DreamX-Phi 1.0: 面向机器人操作的动作条件视频世界模型 —— WorldArena 2.0 Track 1 冠军 | 08/13/2026 | [📄 Paper](https://arxiv.org/abs/2608.13489) | - | [💾 Code](https://github.com/AMAP-ML/DreamX-Phi) |
| ZimaBlue: 12 万+ 小时视频预训练的通用世界-行动模型 —— RTX 4090 上 30 Hz；零样本真机 36.1% → 77.8% | 08/31/2026 | [📄 Paper](https://arxiv.org/abs/2609.00188) | - | - |
| Beyond Data Scaling: Representation-Centric Continued Pre-training for VLAs (VLAct) —— 仅用 20% 轨迹达到 LIBERO-Plus 82.6%、RoboTwin 2.0 92.5% | 08/27/2026 | [📄 Paper](https://arxiv.org/abs/2608.27550) | [🌍 Project](https://starvla.github.io/VLAct) | - |
| SimpleMemVLA: Native-Video Memory for Vision-Language-Action Models | 09/06/2026 | [📄 Paper](https://arxiv.org/abs/2609.05533) | - | - |
| Ego2Robot: Scalable Robot Data Synthesis from Egocentric Human Data | 08/03/2026 | [📄 Paper](https://huggingface.co/papers/2608.02580) | - | - |
| N₀-VTLA: Scaling Vision-Tactile-Language-Action Model with Latent Tactile Tokens | 07/26/2026 | [📄 Paper](https://huggingface.co/papers/2607.23782) | - | - |
| VIMA: General Robot Manipulation with Multimodal Prompts | 2022 | [📄 Paper](https://arxiv.org/pdf/2210.03094) | [🌍 Website](https://vimalabs.github.io/) |
| Instruct2Act: Mapping Multi-Modality Instructions to Robotic Actions with Large Language Model | 2023 | [📄 Paper](https://arxiv.org/pdf/2305.11176) | - | - |
| Creative Robot Tool Use with Large Language Models | 2023 | [📄 Paper](https://arxiv.org/pdf/2310.13065) | [🌍 Website](https://creative-robotool.github.io/) | - |
| RoboVQA: Multimodal Long-Horizon Reasoning for Robotics | 2024 | [📄 Paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10610216) | - | - |
| RT-1: Robotics Transformer for Real-World Control at Scale | 2022 | [📄 Paper](https://robotics-transformer1.github.io/assets/rt1.pdf) | [🌍 Website](https://robotics-transformer1.github.io/) | - |
| RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control | 2023 | [📄 Paper](https://arxiv.org/pdf/2307.15818) | [🌍 Website](https://robotics-transformer2.github.io/) | - |
| Open X-Embodiment: Robotic Learning Datasets and RT-X Models | 2023 | [📄 Paper](https://arxiv.org/pdf/2310.08864) | [🌍 Website](https://robotics-transformer-x.github.io/) | - |
| ExploRLLM: Guiding Exploration in Reinforcement Learning with Large Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2403.09583) | [🌍 Website](https://explorllm.github.io/) | - |
| AnyTouch: Learning Unified Static-Dynamic Representation across Multiple Visuo-tactile Sensors | 2025 | [📄 Paper](https://arxiv.org/pdf/2502.12191) | [🌍 Website](https://gewu-lab.github.io/AnyTouch/) | [💾 Code](https://github.com/GeWu-Lab/AnyTouch) |
| Masked World Models for Visual Control | 2022 | [📄 Paper](https://arxiv.org/pdf/2206.14244)| [🌍 Website](https://sites.google.com/view/mwm-rl) | [💾 Code](https://github.com/younggyoseo/MWM) |
| Multi-View Masked World Models for Visual Robotic Manipulation | 2023 | [📄 Paper](https://arxiv.org/pdf/2302.02408)| [🌍 Website](https://sites.google.com/view/mv-mwm) | [💾 Code](https://github.com/younggyoseo/MV-MWM) |


#### 4.3.2. <a name='Navigation'></a>导航 (Navigation)
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| LightNav-0: 面向通用具身导航的紧凑生成模型 —— 双通道 pointing + 残差 VQ 动作分词器；在 10 个公开导航仿真器上单目成功率 SOTA | 08/31/2026 | [📄 Paper](https://arxiv.org/abs/2608.30935) | - | - |
| Embodied-Navigator (TAMP-Nav): Point-Think-Memorize-Align，Space-Time Indicator 记忆 —— **仅 9 万条训练轨迹即达 R2R-CE SR 66.2%** | 08/18/2026 | [📄 Paper](https://arxiv.org/abs/2608.17512) | - | - |
| ZSON: Zero-Shot Object-Goal Navigation using Multimodal Goal Embeddings | 2022 | [📄 Paper](https://arxiv.org/pdf/2206.12403) | - | - |
| LOC-ZSON: Language-driven Object-Centric Zero-Shot Object Retrieval and Navigation | 2024 | [📄 Paper](https://arxiv.org/pdf/2405.05363) | - | - |
| LM-Nav: Robotic Navigation with Large Pre-Trained Models of Language, Vision, and Action | 2022 | [📄 Paper](https://arxiv.org/pdf/2207.04429) | [🌍 Website](https://sites.google.com/view/lmnav) | - |
| NaVILA: Legged Robot Vision-Language-Action Model for Navigation | 2022 | [📄 Paper](https://arxiv.org/pdf/2412.04453) | [🌍 Website](https://navila-bot.github.io/) | - |
| VLFM: Vision-Language Frontier Maps for Zero-Shot Semantic Navigation | 2024 | [📄 Paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10610712&casa_token=qvFCSt20n0MAAAAA:MSC4P7bdlfQuMRFrmIl706B-G8ejcxH9ZKROKETL1IUZIW7m_W4hKW-kWrxw-F8nykoysw3WYHnd) | - | - |
| Navigation with Large Language Models: Semantic Guesswork as a Heuristic for Planning | 2023 | [📄 Paper](https://arxiv.org/pdf/2310.10103) | [🌍 Website](https://sites.google.com/view/lfg-nav/) | - |
| Vi-LAD: Vision-Language Attention Distillation for Socially-Aware Robot Navigation in Dynamic Environments | 2025 | [📄 Paper](https://arxiv.org/pdf/2503.09820) | - | - |
| Navigation World Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2412.03572) | [🌍 Website](https://www.amirbar.net/nwm/) | - |


#### 4.3.3. <a name='HumanRobotInteraction'></a>人机交互 (Human-Robot Interaction)
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| MUTEX: Learning Unified Policies from Multimodal Task Specifications | 2023 | [📄 Paper](https://arxiv.org/pdf/2309.14320) | [🌍 Website](https://ut-austin-rpl.github.io/MUTEX/) | - |
| LaMI: Large Language Models for Multi-Modal Human-Robot Interaction | 2024 | [📄 Paper](https://arxiv.org/pdf/2401.15174) | [🌍 Website](https://hri-eu.github.io/Lami/) | - |
| VLM-Social-Nav: Socially Aware Robot Navigation through Scoring using Vision-Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2404.00210) | - | - |

#### 4.3.4. <a name='AutonomousDriving'></a>自动驾驶 (Autonomous Driving)
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| Qwen-Drive-1.0（阿里）：首个面向自动驾驶的 VL 基础模型 —— 预训练 VLM 主干 + BEV 感知头（3D 检测、占用、地图分割）+ 规划专家 | 08/31/2026 | [📄 Paper](https://arxiv.org/abs/2609.00111) | - | [💾 Code](https://github.com/QwenLM/Qwen-Drive-1.0) |
| SimWAM: 端到端自动驾驶的简洁世界-行动模型 —— NAVSIM **91.5 PDMS**，零样本迁移到 nuScenes | 08/07/2026 | [📄 Paper](https://arxiv.org/abs/2608.07468) | - | [💾 Code](https://github.com/H-EmbodVis/SimWAM/) |
| UniDriveVLA: Unifying Understanding, Perception, and Action Planning for Autonomous Driving | 04/2026 | [📄 Paper](https://arxiv.org/abs/2604.02190) | - | - |
|| AutoMoT: A Unified Vision-Language-Action Model with Asynchronous Mixture-of-Transformers for End-to-End Autonomous Driving | 03/2026 | [📄 Paper](https://arxiv.org/abs/2603.14851) | - | - |
|| DriveVLM-RL: Neuroscience-Inspired Reinforcement Learning with Vision-Language Models for Safe Autonomous Driving | 03/2026 | [📄 Paper](https://arxiv.org/abs/2603.18315) | - | - |
|| HiST-VLA: A Hierarchical Spatio-Temporal Vision-Language-Action Model for End-to-End Autonomous Driving | 02/2026 | [📄 Paper](https://arxiv.org/abs/2602.13329) | - | - |
|| OpenDriveVLA: Towards End-to-end Autonomous Driving with Large Vision Language Action Model | 03/2025 | [📄 Paper](https://arxiv.org/abs/2503.23463) | - | - |
|| Are VLMs Ready for Autonomous Driving? An Empirical Study from the Reliability, Data, and Metric Perspectives | 01/07/2025 | [📄 Paper](https://arxiv.org/abs/2501.04003) | [🌍 Website](drive-bench.github.io) | - |
| DriveVLM: The Convergence of Autonomous Driving and Large Vision-Language Models | 2024 | [📄 Paper](https://arxiv.org/abs/2402.12289) | [🌍 Website](https://tsinghua-mars-lab.github.io/DriveVLM/) | - |
| GPT-Driver: Learning to Drive with GPT | 2023 | [📄 Paper](https://arxiv.org/abs/2310.01415) | - | - |
| LanguageMPC: Large Language Models as Decision Makers for Autonomous Driving | 2023 | [📄 Paper](https://arxiv.org/abs/2310.03026) | [🌍 Website](https://sites.google.com/view/llm-mpc) | - |
| Driving with LLMs: Fusing Object-Level Vector Modality for Explainable Autonomous Driving | 2023 | [📄 Paper](https://arxiv.org/abs/2310.01957) | - | - |
| Referring Multi-Object Tracking | 2023 | [📄 Paper](https://arxiv.org/pdf/2303.03366) | - | [💾 Code](https://github.com/wudongming97/RMOT) |
| VLPD: Context-Aware Pedestrian Detection via Vision-Language Semantic Self-Supervision | 2023 | [📄 Paper](https://arxiv.org/pdf/2304.03135) | - | [💾 Code](https://github.com/lmy98129/VLPD) |
| MotionLM: Multi-Agent Motion Forecasting as Language Modeling | 2023 | [📄 Paper](https://arxiv.org/pdf/2309.16534) | - | - |
| DiLu: A Knowledge-Driven Approach to Autonomous Driving with Large Language Models | 2023 | [📄 Paper](https://arxiv.org/abs/2309.16292) | [🌍 Website](https://pjlab-adg.github.io/DiLu/) | - |
| VLP: Vision Language Planning for Autonomous Driving | 2024 | [📄 Paper](https://arxiv.org/pdf/2401.05577) | - | - |
| DriveGPT4: Interpretable End-to-end Autonomous Driving via Large Language Model | 2023 | [📄 Paper](https://arxiv.org/abs/2310.01412) | - | - |


### 4.4. <a name='Human-CenteredAI'></a>以人为中心的 AI
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| DLF: Disentangled-Language-Focused Multimodal Sentiment Analysis | 2024 | [📄 Paper](https://arxiv.org/pdf/2412.12225) | - | [💾 Code](https://github.com/pwang322/DLF) |
| LIT: Large Language Model Driven Intention Tracking for Proactive Human-Robot Collaboration – A Robot Sous-Chef Application | 2024 | [📄 Paper](https://arxiv.org/abs/2406.13787) | - | - |
| Pretrained Language Models as Visual Planners for Human Assistance | 2023 | [📄 Paper](https://arxiv.org/pdf/2304.09179) | - | - |
| Promoting AI Equity in Science: Generalized Domain Prompt Learning for Accessible VLM Research | 2024 | [📄 Paper](https://arxiv.org/pdf/2405.08668) | - | - |
| Image and Data Mining in Reticular Chemistry Using GPT-4V | 2023 | [📄 Paper](https://arxiv.org/pdf/2312.05468) | - | - |

#### 4.4.1. <a name='WebAgent'></a>网页 / GUI 智能体
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| Video-DeepResearch: Towards the Next-Generation Multimodal Deepresearch Agent | 08/05/2026 | [📄 Paper](https://arxiv.org/abs/2608.03979) | - | - |
| StateAct: Program State, before Pixels, for Long-Horizon Computer-Use Agents | 07/24/2026 | [📄 Paper](https://huggingface.co/papers/2607.22798) | - | - |
| A Real-World WebAgent with Planning, Long Context Understanding, and Program Synthesis | 2023 | [📄 Paper](https://arxiv.org/pdf/2307.12856) | - | - |
| CogAgent: A Visual Language Model for GUI Agents | 2023 | [📄 Paper](https://arxiv.org/pdf/2312.08914) | - | [💾 Code](https://github.com/THUDM/CogAgent) |
| WebVoyager: Building an End-to-End Web Agent with Large Multimodal Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2401.13919) | - | [💾 Code](https://github.com/MinorJerry/WebVoyager) |
| ShowUI: One Vision-Language-Action Model for GUI Visual Agent | 2024 | [📄 Paper](https://arxiv.org/pdf/2411.17465) | - | [💾 Code](https://github.com/showlab/ShowUI) |
| ScreenAgent: A Vision Language Model-driven Computer Control Agent | 2024 | [📄 Paper](https://arxiv.org/pdf/2402.07945) | - | [💾 Code](https://github.com/niuzaisheng/ScreenAgent) |
| Web Agents with World Models: Learning and Leveraging Environment Dynamics in Web Navigation | 2024 | [📄 Paper](https://arxiv.org/pdf/2410.13232) | - | [💾 Code](https://huggingface.co/papers/2410.13232) |
|| MolmoWeb: Open Visual Web Agent and Open Data for the Open Web | 04/2026 | [📄 Paper](https://huggingface.tw/papers/2604.08516) | [🌍 Website](https://allenai.org/blog/molmoweb) | [💾 Code](https://github.com/allenai/molmoweb) |


#### 4.4.2. <a name='Accessibility'></a>无障碍 (Accessibility)
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| X-World: Accessibility, Vision, and Autonomy Meet | 2021 | [📄 Paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhang_X-World_Accessibility_Vision_and_Autonomy_Meet_ICCV_2021_paper.pdf) | - | - |
| Context-Aware Image Descriptions for Web Accessibility | 2024 | [📄 Paper](https://arxiv.org/pdf/2409.03054) | - | - |
| Improving VR Accessibility Through Automatic 360 Scene Description Using Multimodal Large Language Models | 2024 | [📄 Paper](https://dl.acm.org/doi/10.1145/3691573.3691619) | - | -


#### 4.4.3. <a name='Medical and Healthcare'></a>医疗与健康 (Healthcare)
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| RESPClinBench: Multimodal Clinical Decision-Making and Longitudinal Disease Tracking | 08/07/2026 | [📄 Paper](https://arxiv.org/abs/2608.04514) | - | - |
| CARE: Towards Clinical Accountability in Multi-Modal Medical Reasoning with an Evidence-Grounded Agentic Framework | 03/2026 | [📄 Paper](https://arxiv.org/abs/2603.01607) | - | - |
|| MedMO: Grounding and Understanding Multimodal Large Language Model for Medical Images | 02/2026 | [📄 Paper](https://arxiv.org/abs/2602.06965) | - | - |
|| Colon-X: Advancing Intelligent Colonoscopy from Multimodal Understanding to Clinical Reasoning | 12/2025 | [📄 Paper](https://arxiv.org/abs/2512.03667) | - | [💾 Code](https://github.com/ai4colonoscopy/Colon-X) |
| Frontiers in Intelligent Colonoscopy | 02/2025 | [📄 Paper](https://arxiv.org/pdf/2410.17241) | - | [💾 Code](https://github.com/ai4colonoscopy/IntelliScope) |
| VisionUnite: A Vision-Language Foundation Model for Ophthalmology Enhanced with Clinical Knowledge | 2024 | [📄 Paper](https://arxiv.org/pdf/2408.02865) | - | [💾 Code](https://github.com/HUANGLIZI/VisionUnite) |
| Multimodal Healthcare AI: Identifying and Designing Clinically Relevant Vision-Language Applications for Radiology | 2024 | [📄 Paper](https://arxiv.org/pdf/2402.14252) | - | - |
| M-FLAG: Medical Vision-Language Pre-training with Frozen Language Models and Latent Space Geometry Optimization | 2023 | [📄 Paper](https://arxiv.org/pdf/2307.08347) | - | - |
| MedCLIP: Contrastive Learning from Unpaired Medical Images and Text | 2022 | [📄 Paper](https://arxiv.org/pdf/2210.10163) | - | [💾 Code](https://github.com/RyanWangZf/MedCLIP) |
| Med-Flamingo: A Multimodal Medical Few-Shot Learner | 2023 | [📄 Paper](https://arxiv.org/pdf/2307.15189) | - | [💾 Code](https://github.com/snap-stanford/med-flamingo) |


#### 4.4.4. <a name='SocialGoodness'></a>社会公益 (Social Good)
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| Analyzing K-12 AI Education: A Large Language Model Study of Classroom Instruction on Learning Theories, Pedagogy, Tools, and AI Literacy | 2024 | [📄 Paper](https://www.sciencedirect.com/science/article/pii/S2666920X24000985) | - | - |
| Students Rather Than Experts: A New AI for Education Pipeline to Model More Human-Like and Personalized Early Adolescence | 2024 | [📄 Paper](https://arxiv.org/pdf/2410.15701) | - | - |
| Harnessing Large Vision and Language Models in Agriculture: A Review | 2024 | [📄 Paper](https://arxiv.org/pdf/2407.19679) | - | - |
| A Vision-Language Model for Predicting Potential Distribution Land of Soybean Double Cropping | 2024 | [📄 Paper](https://www.frontiersin.org/journals/environmental-science/articles/10.3389/fenvs.2024.1515752/abstract) | - | - |
| Vision-Language Model is NOT All You Need: Augmentation Strategies for Molecule Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2407.09043) | - | [💾 Code](https://github.com/Namkyeong/AMOLE) |
| DrawEduMath: Evaluating Vision Language Models with Expert-Annotated Students' Hand-Drawn Math Images | 2024 | [📄 Paper](https://openreview.net/pdf?id=0vQYvcinij) | - | - |
| MultiMath: Bridging Visual and Mathematical Reasoning for Large Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2409.00147) | - | [💾 Code](https://github.com/pengshuai-rin/MultiMath) |
| Vision-Language Models Meet Meteorology: Developing Models for Extreme Weather Events Detection with Heatmaps | 2024 | [📄 Paper](https://arxiv.org/pdf/2406.09838) | - | [💾 Code](https://github.com/AlexJJJChen/Climate-Zoo) |
| He is Very Intelligent, She is Very Beautiful? On Mitigating Social Biases in Language Modeling and Generation | 2021 | [📄 Paper](https://aclanthology.org/2021.findings-acl.397.pdf) | - | - |
| UrbanVLP: Multi-Granularity Vision-Language Pretraining for Urban Region Profiling | 2024 | [📄 Paper](https://arxiv.org/pdf/2403.168318) | - | - |


## 5. <a name='Challenges'></a>挑战与局限
### 5.1 <a name='Hallucination'></a>幻觉 (Hallucination)
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| TruthLens: Object Hallucination Detection via Self-Evaluating Truthfulness Scores in LVLMs | 08/07/2026 | [📄 Paper](https://arxiv.org/abs/2608.05616) | - | - |
| Focus Matters: Phase-Aware Suppression for Hallucination in Vision-Language Models | 04/2026 | [📄 Paper](https://arxiv.org/abs/2604.03556) | - | - |
|| VLMs Need Words: Vision Language Models Ignore Visual Detail in Favor of Semantic Anchors | 04/2026 | [📄 Paper](https://arxiv.org/abs/2604.02486) | - | - |
|| HALP: Detecting Hallucinations in Vision-Language Models without Generating a Single Token | 03/2026 | [📄 Paper](https://arxiv.org/abs/2603.05465) | [🌍 ACL](https://aclanthology.org/2026.eacl-long.287/) | - |
|| Tone Matters: The Impact of Linguistic Tone on Hallucination in VLMs | 01/2026 | [📄 Paper](https://arxiv.org/abs/2601.06460) | - | - |
|| Object Hallucination in Image Captioning | 2018 | [📄 Paper](https://arxiv.org/pdf/1809.02156) | - | - |
| Evaluating Object Hallucination in Large Vision-Language Models | 2023 | [📄 Paper](https://arxiv.org/pdf/2305.10355) | - | [💾 Code](https://github.com/RUCAIBox/POPE) |
| Detecting and Preventing Hallucinations in Large Vision Language Models | 2023 | [📄 Paper](https://arxiv.org/pdf/2308.06394) | - | - |
| HallE-Control: Controlling Object Hallucination in Large Multimodal Models | 2023 | [📄 Paper](https://arxiv.org/pdf/2310.01779) | - | [💾 Code](https://github.com/bronyayang/HallE_Control) |
| Hallu-PI: Evaluating Hallucination in Multi-modal Large Language Models within Perturbed Inputs | 2024 | [📄 Paper](https://arxiv.org/pdf/2408.01355) | - | [💾 Code](https://github.com/NJUNLP/Hallu-PI) |
| BEAF: Observing BEfore-AFter Changes to Evaluate Hallucination in Vision-Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2407.13442) | [🌍 Website](https://beafbench.github.io/) | - |
| HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models | 2023 | [📄 Paper](https://arxiv.org/pdf/2310.14566) | - | [💾 Code](https://github.com/tianyi-lab/HallusionBench) |
| AUTOHALLUSION: Automatic Generation of Hallucination Benchmarks for Vision-Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2406.10900) | [🌍 Website](https://wuxiyang1996.github.io/autohallusion_page/) | - |
| Mitigating Hallucination in Large Multi-Modal Models via Robust Instruction Tuning | 2023 | [📄 Paper](https://arxiv.org/pdf/2306.14565) | - | [💾 Code](https://github.com/FuxiaoLiu/LRV-Instruction) |
| Hal-Eval: A Universal and Fine-grained Hallucination Evaluation Framework for Large Vision Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2402.15721) | - | [💾 Code](https://github.com/WisdomShell/hal-eval) |
| AMBER: An LLM-free Multi-dimensional Benchmark for MLLMs Hallucination Evaluation | 2023 | [📄 Paper](https://arxiv.org/pdf/2311.07397) | - | [💾 Code](https://github.com/junyangwang0410/AMBER) |


### 5.2 <a name='Safety'></a>安全 (Safety)
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| SaFeR-VLM: Safety into Multimodal Reasoning via Reinforcement Learning | 2026 (ICLR) | [📄 Paper](https://openreview.net/pdf/4f379d45027946b58a820908fd3a1711d66daa85.pdf) | - | - |
|| HoliSafe: Holistic Safety Evaluation for Vision-Language Models | 2026 (ICLR) | [📄 Paper](https://openreview.net/pdf/c0a7991cefe100852616861d5046c3b90cfed936.pdf) | - | - |
|| JailbreakZoo: Survey, Landscapes, and Horizons in Jailbreaking Large Language and Vision-Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2407.01599) | [🌍 Website](https://chonghan-chen.com/llm-jailbreak-zoo-survey/) | - |
| Safe-VLN: Collision Avoidance for Vision-and-Language Navigation of Autonomous Robots Operating in Continuous Environments | 2023 | [📄 Paper](https://arxiv.org/pdf/2311.02817) | - | - |
| SafeBench: A Safety Evaluation Framework for Multimodal Large Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2410.18927) | - | - |
| JailBreakV: A Benchmark for Assessing the Robustness of MultiModal Large Language Models against Jailbreak Attacks | 2024 | [📄 Paper](https://arxiv.org/pdf/2404.03027) | - | - |
| SHIELD: An Evaluation Benchmark for Face Spoofing and Forgery Detection with Multimodal Large Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2402.04178) | - | [💾 Code](https://github.com/laiyingxin2/SHIELD) |
| Images are Achilles' Heel of Alignment: Exploiting Visual Vulnerabilities for Jailbreaking Multimodal Large Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2403.09792) | - | - |
| Jailbreaking Attack against Multimodal Large Language Model | 2024 | [📄 Paper](https://arxiv.org/pdf/2402.02309) | - | - |
|| Embodied Red Teaming for Auditing Robotic Foundation Models | 2025 | [📄 Paper](https://arxiv.org/pdf/2411.18676) | [🌍 Website](https://s-karnik.github.io/embodied-red-team-project-page/) | [💾 Code](https://github.com/Improbable-AI/embodied-red-teaming) |
| Safety Guardrails for LLM-Enabled Robots | 2025 | [📄 Paper](https://arxiv.org/pdf/2503.07885) | - | - |


### 5.3 <a name='Fairness'></a>公平性 (Fairness)
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| Hallucination of Multimodal Large Language Models: A Survey | 2024 | [📄 Paper](https://arxiv.org/pdf/2404.18930) | - | - |
| Bias and Fairness in Large Language Models: A Survey | 2023 | [📄 Paper](https://arxiv.org/pdf/2309.00770) | - | - |
| Fairness and Bias in Multimodal AI: A Survey | 2024 | [📄 Paper](https://arxiv.org/pdf/2406.19097) | - | - |
| Multi-Modal Bias: Introducing a Framework for Stereotypical Bias Assessment beyond Gender and Race in Vision–Language Models | 2023 | [📄 Paper](http://gerard.demelo.org/papers/multimodal-bias.pdf) | - | - |
| FMBench: Benchmarking Fairness in Multimodal Large Language Models on Medical Tasks | 2024 | [📄 Paper](https://arxiv.org/pdf/2410.01089) | - | - |
| FairCLIP: Harnessing Fairness in Vision-Language Learning | 2024 | [📄 Paper](https://arxiv.org/pdf/2403.19949) | - | - |
| FairMedFM: Fairness Benchmarking for Medical Imaging Foundation Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2407.00983) | - | - |
| Benchmarking Vision Language Models for Cultural Understanding | 2024 | [📄 Paper](https://arxiv.org/pdf/2407.10920) | - | - |

#### 5.4 <a name='Alignment'></a>对齐 (Alignment)
#### 5.4.1 <a name='MultimodalityAlignment'></a>多模态对齐
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| AWT: Transferring Vision-Language Models via Augmentation, Weighting, and Transportation | 2024 (NeurIPS) | [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2d4eaf042567f1c03c086103cc154c1f-Abstract-Conference.html) | - | [Code](https://github.com/MCG-NJU/AWT) |
| Mitigating Hallucinations in Large Vision-Language Models with Instruction Contrastive Decoding | 2024 | [📄 Paper](https://arxiv.org/pdf/2403.18715) | - | - |
| Enhancing Visual-Language Modality Alignment in Large Vision Language Models via Self-Improvement | 2024 | [📄 Paper](https://arxiv.org/pdf/2405.15973) | - | - |
| Assessing and Learning Alignment of Unimodal Vision and Language Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2412.04616) | [🌍 Website](https://lezhang7.github.io/sail.github.io/) | - |
| Extending Multi-modal Contrastive Representations | 2023 | [📄 Paper](https://arxiv.org/pdf/2310.08884) | - | [💾 Code](https://github.com/MCR-PEFT/Ex-MCR) |
| OneLLM: One Framework to Align All Modalities with Language | 2023 | [📄 Paper](https://arxiv.org/pdf/2312.03700) | - | [💾 Code](https://github.com/csuhan/OneLLM) |
| What You See is What You Read? Improving Text-Image Alignment Evaluation | 2023 | [📄 Paper](https://arxiv.org/pdf/2305.10400) | [🌍 Website](https://wysiwyr-itm.github.io/) | [💾 Code](https://github.com/yonatanbitton/wysiwyr) |
| Critic-V: VLM Critics Help Catch VLM Errors in Multimodal Reasoning | 2024 | [📄 Paper](https://arxiv.org/pdf/2411.18203) | [🌍 Website](https://huggingface.co/papers/2411.18203) | [💾 Code](https://github.com/kyrieLei/Critic-V) |

#### 5.4.2 <a name='CommonsenseAlignment'></a>常识与物理对齐
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| VBench: Comprehensive BenchmarkSuite for Video Generative Models | 2023 | [📄 Paper](https://arxiv.org/pdf/2311.17982) | [🌍 Website](https://vchitect.github.io/VBench-project/) | [💾 Code](https://github.com/Vchitect/VBench) |
| VBench++: Comprehensive and Versatile Benchmark Suite for Video Generative Models | 2024 | [📄 Paper](https://arxiv.org/pdf/2411.13503) | [🌍 Website](https://vchitect.github.io/VBench-project/) | [💾 Code](https://github.com/Vchitect/VBench) |
| PhysBench: Benchmarking and Enhancing VLMs for Physical World Understanding | 2025 | [📄 Paper](https://arxiv.org/pdf/2501.16411) | [🌍 Website](https://physbench.github.io/) | [💾 Code](https://github.com/USC-GVL/PhysBench) | 
| VideoPhy: Evaluating Physical Commonsense for Video Generation | 2024 | [📄 Paper](https://arxiv.org/pdf/2406.03520) | [🌍 Website](https://videophy.github.io/) | [💾 Code](https://github.com/Hritikbansal/videophy) | 
| WorldSimBench: Towards Video Generation Models as World Simulators | 2024 | [📄 Paper](https://arxiv.org/pdf/2410.18072) | [🌍 Website](https://iranqin.github.io/WorldSimBench.github.io/) | - |
| WorldModelBench: Judging Video Generation Models As World Models | 2025 | [📄 Paper](https://arxiv.org/pdf/2502.20694) | [🌍 Website](https://worldmodelbench-team.github.io/) | [💾 Code](https://github.com/WorldModelBench-Team/WorldModelBench/tree/main?tab=readme-ov-file) |
| VideoScore: Building Automatic Metrics to Simulate Fine-grained Human Feedback for Video Generation | 2024 | [📄 Paper](https://arxiv.org/pdf/2406.15252) | [🌍 Website](https://tiger-ai-lab.github.io/VideoScore/) | [💾 Code](https://github.com/TIGER-AI-Lab/VideoScore) |
| WISE: A World Knowledge-Informed Semantic Evaluation for Text-to-Image Generation | 2025 | [📄 Paper](https://arxiv.org/pdf/2503.07265) | - | [💾 Code](https://github.com/PKU-YuanGroup/WISE) |
| Content-Rich AIGC Video Quality Assessment via Intricate Text Alignment and Motion-Aware Consistency | 2025 | [📄 Paper](https://arxiv.org/pdf/2502.04076) | - | [💾 Code](https://github.com/littlespray/CRAVE) |
| Your Large Vision-Language Model Only Needs A Few Attention Heads For Visual Grounding | 2025 | [📄 Paper](https://arxiv.org/pdf/2503.06287) | - | - |
| SpatialVLM: Endowing Vision-Language Models with Spatial Reasoning Capabilities | 2024 | [📄 Paper](https://arxiv.org/pdf/2401.12168) | [🌍 Website](https://spatial-vlm.github.io/) | [💾 Code](https://github.com/remyxai/VQASynth) |
| Do generative video models understand physical principles? | 2025 | [📄 Paper](https://arxiv.org/pdf/2501.09038) | [🌍 Website](https://physics-iq.github.io/) | [💾 Code](https://github.com/google-deepmind/physics-IQ-benchmark) |
| PhysGen: Rigid-Body Physics-Grounded Image-to-Video Generation | 2024 | [📄 Paper](https://arxiv.org/pdf/2409.18964) | [🌍 Website](https://stevenlsw.github.io/physgen/) | [💾 Code](https://github.com/stevenlsw/physgen) |
| How Far is Video Generation from World Model: A Physical Law Perspective | 2024 | [📄 Paper](https://arxiv.org/pdf/2411.02385) | [🌍 Website](https://phyworld.github.io/) | [💾 Code](https://github.com/phyworld/phyworld) |
| Imagine while Reasoning in Space: Multimodal Visualization-of-Thought | 2025 | [📄 Paper](https://arxiv.org/abs/2501.07542) | - | - |
| VBench-2.0: Advancing Video Generation Benchmark Suite for Intrinsic Faithfulness | 2025 | [📄 Paper](https://arxiv.org/pdf/2503.21755) | [🌍 Website](https://vchitect.github.io/VBench-2.0-project/) | [💾 Code](https://github.com/Vchitect/VBench) |

### 5.5 <a name=' EfficientTrainingandFineTuning'></a> 高效训练与微调
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| MJev-Spatial: System One Spatial Intelligence via Native Attention Matching | 2026/10 | [Paper](https://arxiv.org/abs/2610.22276) | - | [Code](https://github.com/Fr0zenCrane/MJev-Spatial) |
| VideoJev: System One Model for Video Understanding and Interaction | 2026/10 | [Paper](https://arxiv.org/abs/2610.18615) | - | [Code](https://github.com/MCG-NJU/VideoJev) |
| FreeRet: MLLMs as Training-Free Retrievers | 2026 (ICML) | [Paper](https://proceedings.mlr.press/v306/zhu26ba.html) | - | [Code](https://github.com/MCG-NJU/FreeRet) |
| OmniPack: Unified Token Compression for Efficient Omni-modal Large Language Models | 08/05/2026 | [📄 Paper](https://arxiv.org/abs/2608.03812) | - | - |
| GSTEP: Global Spatio-Temporal Density-Driven Visual Token Pruning for Efficient Video LLMs | 08/05/2026 | [📄 Paper](https://arxiv.org/abs/2608.03083) | - | - |
| QAPruner: Quantization-Aware Vision Token Pruning for MLLMs | 04/2026 | [📄 Paper](https://arxiv.org/abs/2604.02816) | - | - |
|| Firebolt-VL: Efficient Vision-Language Understanding with Cross-Modality Modulation | 04/2026 | [📄 Paper](https://arxiv.org/abs/2604.04579) | - | - |
|| CoME-VL: Scaling Complementary Multi-Encoder Vision-Language Learning | 04/2026 | [📄 Paper](https://arxiv.org/abs/2604.03231) | - | - |
|| LoRA-Squeeze: Simple and Effective Post-Tuning and In-Tuning Compression of LoRA Modules | 02/2026 | [📄 Paper](https://arxiv.org/abs/2602.10993) | - | - |
|| GRACE: Gated Relational Alignment via Confidence-based Distillation for Efficient VLMs | 01/2026 | [📄 Paper](https://arxiv.org/abs/2601.22709) | - | - |
|| VLMQ: Post-Training Quantization for Large Vision-Language Models | 2026 (ICLR) | [📄 Paper](https://openreview.net/pdf?id=CXVf8Vx2E2) | - | - |
|| VILA: On Pre-training for Visual Language Models | 2023 | [📄 Paper](https://arxiv.org/pdf/2312.07533) | - | - |
| SimVLM: Simple Visual Language Model Pretraining with Weak Supervision | 2021 | [📄 Paper](https://arxiv.org/pdf/2108.10904) | - | - |
| LoRA: Low-Rank Adaptation of Large Language Models | 2021 | [📄 Paper](https://arxiv.org/pdf/2106.09685) | - | [💾 Code](https://github.com/microsoft/LoRA) |
| QLoRA: Efficient Finetuning of Quantized LLMs | 2023 | [📄 Paper](https://arxiv.org/pdf/2305.14314) | - | - |
| Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback | 2022 | [📄 Paper](https://arxiv.org/pdf/2204.05862) | - | [💾 Code](https://github.com/anthropics/hh-rlhf) |
| RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback | 2023 | [📄 Paper](https://arxiv.org/pdf/2309.00267) | - | - |


### 5.6 <a name='ScarceofHighqualityDataset'></a>高质量数据稀缺
| 标题 | 年份 | 论文 | 站点 | 代码 |
|----------------|------|--------|---------|------|
| A Survey on Bridging VLMs and Synthetic Data | 2025 | [📄 Paper](https://openreview.net/pdf?id=ThjDCZOljE) | - | [💾 Code](https://github.com/mghiasvand1/Awesome-VLM-Synthetic-Data/) |
| Inst-IT: Boosting Multimodal Instance Understanding via Explicit Visual Prompt Instruction Tuning | 2024 | [📄 Paper](https://arxiv.org/abs/2412.03565) | [Website](https://inst-it.github.io/) | [💾 Code](https://github.com/inst-it/inst-it) |
| SLIP: Self-supervision meets Language-Image Pre-training | 2021 | [📄 Paper](https://arxiv.org/pdf/2112.12750) | - | [💾 Code](https://github.com/facebookresearch/SLIP) |
| Synthetic Vision: Training Vision-Language Models to Understand Physics | 2024 | [📄 Paper](https://arxiv.org/pdf/2412.08619) | - | - |
| Synth2: Boosting Visual-Language Models with Synthetic Captions and Image Embeddings | 2024 | [📄 Paper](https://arxiv.org/pdf/2403.07750) | - | - |
| KALIE: Fine-Tuning Vision-Language Models for Open-World Manipulation without Robot Data | 2024 | [📄 Paper](https://arxiv.org/pdf/2409.14066) | - | - |
| Web Agents with World Models: Learning and Leveraging Environment Dynamics in Web Navigation | 2024 | [📄 Paper](https://arxiv.org/pdf/2410.13232) | - | - |
