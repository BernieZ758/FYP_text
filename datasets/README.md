# FYP 数据集下载清单

文件按数据集保存。SemEval 的 C/E 文件已从官方压缩包提取，其余已取得的数据保持发布时的格式和标签。

| 数据集 | 本地内容 | 来源 |
| --- | --- | --- |
| EmoWOZ | 作者发布的 DialMAGE、MultiWOZ 和官方划分，三份文件均通过作者提供的 MD5 校验。 | [Zenodo](https://zenodo.org/records/6506504) |
| DailyDialog | ACL Anthology 附件 `I17-1099.Datasets.zip` 的全量文本、情绪、对话行为、主题文件及官方 train/validation/test 划分。13,118 个对话、102,979 条 utterance；三分类训练集 11,182／72,143／2,245（Unhappy 2.62%，IR 32.13），排除 surprise。许可证 CC BY-NC-SA 4.0。 | [ACL Anthology](https://aclanthology.org/I17-1099/) |
| SemEval 2017 Task 4C/E | 英文训练包和测试包，以及提取出的 C/E 文字和原始标签。训练共 30,632 条，测试共 12,379 条。训练子文件名中的 2016 指原数据发布年份。 | [任务组织方数据页](https://alt.qcri.org/semeval2017/task4/index.php?id=data-and-tools) |
| MELD | 官方 train/dev/test 标签和转录。完整原始视频包 `MELD.Raw.tar.gz`（约 10.9 GB）已通过发布方的 SHA-256 校验。三分类实验提取了 7,136／743／1,866 部训练／验证／测试片段，一条验证标签没有匹配到视频。 | [官方仓库](https://github.com/declare-lab/MELD) · [官方视频包](https://huggingface.co/datasets/declare-lab/MELD/blob/main/MELD.Raw.tar.gz) |
| MVSA-Multiple | CLMLF 论文发布的预处理文字与标签，共 17,024 条，含 train/dev/test。作者提供的原始图文链接目前不可用，这份副本不含图片。 | [原作者数据页](https://mcrlab.net/research/mvsa-sentiment-analysis-on-multi-view-social-data/) · [CLMLF 数据目录](https://github.com/Link-Li/CLMLF/tree/master/dataset/data/MVSA-multiple/10-flod-1) |
| EComReviews-BD | 原版评论及英文翻译，各一份工作簿。不同语言版本可对应同一条评论。 | [Mendeley Data](https://data.mendeley.com/datasets/77dpfy4h9p/1) |
| BECS | 官方孟加拉语评论 CSV。 | [Mendeley Data](https://data.mendeley.com/datasets/93r2cxvbdx/1) |
| Amazon Reviews 2023 | `Subscription_Boxes.jsonl`，包含该商品类别的 16,216 条原始评论。该类别用于先核对格式和评分分布。 | [McAuley Lab 数据页](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) |
| MORSE | 尚未找到公开的原始视频或标签下载入口。 | [原论文](https://lit.eecs.umich.edu/files/icmi20a-sub1066-cam-i15.pdf) |
