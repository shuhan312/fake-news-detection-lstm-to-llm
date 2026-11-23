# 数据

## 来源

Kaggle：[Fake and Real News Dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset)  
最初使用于：*Social Media Fake Information Identification Method Based on LSTM*（Liu，GEFHR 2023）

## 文件

| 文件 | 行数 | 标签 |
|------|------|-------|
| `raw/Fake.csv` | 23,481 | 0（假） |
| `raw/True.csv` | 21,417 | 1（真） |

## 列

| 列 | 说明 |
|--------|-------------|
| `title` | 文章标题 |
| `text` | 完整正文 |
| `subject` | 类别标签（例如 politicsNews、News） |
| `date` | 发布日期 |

## 已知偏差

该数据集存在一个已被充分记录的来源泄漏问题：

- **`True.csv`**：几乎所有文章都来自路透社，并在正文中带有 `(Reuters)` 署名。
- **`subject` 列**：真新闻使用 `politicsNews` / `worldNews`；假新闻使用 `News` / `politics` 等。仅凭 subject 这一列几乎就是一个完美的分类器。

任何在该数据集上训练、却没有去除这些信号的模型，都可能学到的是来源风格，而不是内容的真实性。实验 notebook 会显式控制这一点。

## 处理后的数据

`src/data.py` 构建所有 notebook 共用的清洗后数据集：

| 文件 | 是否纳入 git | 内容 |
|------|--------|---------|
| `processed/splits.csv` | 是 | `doc_id` → `train` / `val` / `test`。锁定数据划分，使所有模型共用同一划分。 |
| `processed/clean_dataset.csv` | 否 | 缓存的清洗后文本；当 `src/data.py` 或原始 CSV 发生变化时会自动重建。 |

`doc_id` 的格式为 `fake_<row>` / `true_<row>`，其中 `<row>` 是原始 CSV 中的行号。清洗规则及其理由记录在 `src/data.py` 中；`notebooks/04_leakage_audit.ipynb` 衡量清洗之后还残留了什么。

## 外部数据集

用于检验在 ISOT 上训练的模型能否迁移到其他来源（`notebooks/05_cross_dataset.ipynb`）。`src/external.py` 会把它们下载到 `external/`（不纳入 git），校验其 MD5，并用与 ISOT 相同的清洗方式进行处理。

| 数据集 | 用途 | 许可证 | 备注 |
|---------|-----|---------|-------|
| **WELFake** — Verma, Agrawal & Prodan (2021)，*IEEE Transactions on Computational Social Systems*；Zenodo [10.5281/zenodo.4561253](https://doi.org/10.5281/zenodo.4561253) | 主要外部测试集，已去除所有与 ISOT 相关联的文章 | CC-BY-4.0 | **CSV 中的标签与 Zenodo 上的描述相反**（原始 `1` = 假）；`src/external.py` 每次构建时都会转换标签，并基于与 ISOT 的重叠部分重新核验。 |
| **LIAR** — Wang (2017)，"Liar, Liar Pants on Fire"，ACL 2017 | 次要用途：逐条经过事实核查的短陈述 | 仅限研究使用 | 6 类标签被二值化（true / mostly-true / half-true → 真）；原始标签保留在 `label6` 中。 |
