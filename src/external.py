"""
外部数据集

为什么需要外部数据集？
    04_leakage_audit 表明：ISOT 里真新闻全部来自路透社，模型可以靠"路透社文风"拿到高分。
    要知道模型学到的是不是文风，就必须在 *来源不同* 的数据上测试。

这里提供两个数据集
    1. WELFake 去掉 ISOT 后的部分（主要外部测试集）
       - 全文新闻，真新闻来自《纽约时报》、Breitbart 等，*不是* 路透社
       - 许可 CC-BY-4.0（需注明出处）
       - 注意：标签同样是按来源网站打的，不是逐篇核查
    2. LIAR（次要外部测试集
       - PolitiFact 逐条核查过的短陈述，标签直接反映真假
       - 只有一句话，和长文章格式差别大，所以只作补充
       - 许可：仅限研究用途

数据文件放在 data/external/（不提交到 git，运行时自动下载并校验 MD5）。
"""

import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.data import (MIN_BODY_WORDS, NEAR_DUP_LEAD_WORDS, NEAR_DUP_MIN_TITLE_WORDS,
                      OUTPUT_COLUMNS, PROCESSED_DIR, PROJECT_ROOT, SEED, _assign_splits,
                      _check_splits_locked, _group_near_duplicates, clean_text, clean_title,
                      load_dataset, to_model_text)

EXTERNAL_DIR = PROJECT_ROOT / 'data' / 'external'

# ─────────────────────────────────────────────────────────────────────────────
# 数据来源
# ─────────────────────────────────────────────────────────────────────────────

# WELFake：Verma, Agrawal & Prodan (2021)，Zenodo DOI 10.5281/zenodo.4561253，CC-BY-4.0
# MD5 来自 Zenodo 官方 API
WELFAKE_URL = 'https://zenodo.org/records/4561253/files/WELFake_Dataset.csv?download=1'
WELFAKE_FILE = 'WELFake_Dataset.csv'
WELFAKE_MD5 = '73c9675a4b3d09f86a6933d0b8d7d908'

# LIAR：Wang (2017), ACL。官方没有公布校验值，这里记录的是 2026-10-14 下载时的 MD5，
# 用来保证以后下载到的是同一份文件。
LIAR_URL = 'https://www.cs.ucsb.edu/~william/data/liar_dataset.zip'
LIAR_FILE = 'liar_dataset.zip'
LIAR_MD5 = '437541ca9957e993634f9c1e71a26748'

# 外部数据处理结果的缓存
WELFAKE_CACHE = EXTERNAL_DIR / 'welfake_external_clean.csv'
WELFAKE_CACHE_META = EXTERNAL_DIR / 'welfake_external_clean_meta.json'
# 划分文件和 ISOT 的 splits.csv 放在一起，并提交到 git（只有 doc_id 和 split，不含文章内容）
WELFAKE_SPLITS_PATH = PROCESSED_DIR / 'welfake_external_splits.csv'


# ─────────────────────────────────────────────────────────────────────────────
# 下载与校验
# ─────────────────────────────────────────────────────────────────────────────

def _md5(path: Path) -> str:
    """分块计算文件的 MD5，避免把 245MB 一次性读进内存。"""
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, filename: str, md5: str = None) -> Path:
    """下载文件到 data/external/；已存在且校验通过就跳过。

    urllib 会自动使用环境变量里的 HTTPS_PROXY，所以在需要代理的网络下也能用。

    Raises:
        ValueError: 下载的文件 MD5 和预期不一致（文件损坏或被替换）。
    """
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    dest = EXTERNAL_DIR / filename
    if dest.exists() and (md5 is None or _md5(dest) == md5):
        return dest

    print(f'Downloading {filename} ...')
    tmp = dest.with_suffix(dest.suffix + '.part')   # 先写临时文件，下载完整后再改名
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, 'wb') as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)

    actual = _md5(tmp)
    if md5 is not None and actual != md5:
        tmp.unlink()
        raise ValueError(f'MD5 mismatch for {filename}: expected {md5}, got {actual}')
    tmp.rename(dest)
    print(f'Saved {dest.name} (md5 {actual})')
    return dest


# ─────────────────────────────────────────────────────────────────────────────
# WELFake
# ─────────────────────────────────────────────────────────────────────────────

# 标题末尾的出版方后缀，例如 " - The New York Times"。在 WELFake 去掉 ISOT 后的部分里，
# 63% 的真新闻标题带这种后缀，假新闻只有 2.6%，和 ISOT 的 "[VIDEO]" 一样是来源标签。
# 这里只列出数据中实际出现 5 次以上的出版方名称，避免误删 "Boiler Room #62 - Fatal Illusions"
# 这类标题本身的副标题。
# 判断是否为英文：常见英文虚词在全部词中的占比。英文新闻的中位数约为 36%，
# 低于 10% 的基本都是其他语言，或者清洗后只剩标点的文本（例如俄语原文的字母被去掉了）。
ENGLISH_FUNCTION_WORDS = frozenset(
    'the of and to a in is that for it on was with as he said by at from his be have '
    'are this not but they we you i an or which their has had were been will would '
    'there who what all can more one about'.split())
MIN_ENGLISH_SHARE = 0.10

_RE_PUBLISHER_SUFFIX = re.compile(
    r'\s+-\s+(?:The New York Times|NYTimes\.com|Breitbart|Russia News Now|RT Arabic|'
    r'USAPoliticsNow|Morning News USA|New Earth Media)\s*$')


# 文章结尾的推广语和作者简介。只在 WELFake 中大量出现，在 ISOT 里各项都 ≤ 1.4%：
#   真新闻侧：Breitbart 作者简介（"Follow him on Twitter… email him at…"、
#            "is available from Regnery"）、电台节目时间、《纽约时报》简报页脚
#   假新闻侧："please like and share this story"、"Stay updated via email newsletter" 等
# 去重分析发现，146 种这样的固定结尾覆盖了 2,865 篇文章（12%）。
_RE_PROMO_SENTENCE = re.compile(
    r'(?i)\bfollow (?:him|her|them|us|me)\b|\bemail (?:him|her|the author)\b'
    r'|\breach (?:him|her) (?:directly )?at\b|\blike us on\b'
    r'|\bis (?:also )?(?:the |a |an )?(?:[\w-]+ ){0,4}(?:author|contributor|editor|reporter|'
    r'columnist|correspondent|writer|analyst|host)\b(?: of| for| at)?'
    r'|\bis available from\b|\bweekdays from\b|\blisten (?:to|live)\b|\bsirius ?xm\b'
    r'|\blet us know\b|\bbriefing\b|\bwant to look back\b|\bwhat did you like\b'
    r'|\bwhat do you want to see\b'
    r'|\blike and share\b|\bshare this\b|\bsharing our articles\b|\bspread the word\b'
    r'|\bnewsletter\b|\bsubscrib\w*\b|\bsign up\b|\bstay updated\b|\bin your (?:mail|in)box\b'
    r'|\bhelp (?:me|us) continue\b|\bsupport (?:our|my) work\b|\bdonat\w+\b'
    r'|\bthe deeper meanings\b|\bshow archives\b|\biframe\b')
_RE_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+')
# 来源名称，和 ISOT 里的 "Reuters" 一样：11.7% 的真新闻含 "Breitbart"，假新闻 1.4%
_RE_SOURCE_NAME = re.compile(r'\bBreitbart(?: News(?: Daily| Network)?| Texas| London| Jerusalem)?\b')

# 三道保护，防止误删正文
#   - 最多从结尾删 10 句（《纽约时报》简报页脚就有 7 句以上）
#   - 超过 80 个词的"句子"不删：作者简介和推广语都是短句；这么长的"句子"
#     通常是没有句号的正文（例如讽刺新闻的列表），被拆句当成了一句
#   - 每篇最多删 150 个词
MAX_PROMO_SENTENCES = 10
MAX_PROMO_SENTENCE_WORDS = 80
MAX_TAIL_WORDS_REMOVED = 150
# 同一句话一字不差地出现在至少这么多篇不同文章的结尾时，视为固定页脚（作者简介、节目介绍等）。
# 新闻正文几乎不可能在 10 篇不同文章里逐字重复同一句话。
BOILERPLATE_MIN_DOCS = 10
TAIL_SENTENCES_CHECKED = 8      # 统计重复时，每篇只看最后 8 句
MIN_SENTENCE_WORDS = 4          # 少于 4 个词的碎片并回前一句


def _split_sentences(text: str) -> list:
    """拆成句子，并把很短的碎片并回前一句。

    为什么要合并：原始数据里邮箱被切成 "awrhawkins@breitbart. com"，清洗后结尾变成
    "Reach him directly at . com."，拆句会得到一个只有 "com." 的"句子"。如果不合并，
    从结尾往前检查时第一句就是 "com."，它不是推广语，检查会立刻停止。
    """
    merged = []
    for s in _RE_SENTENCE_SPLIT.split(text.strip()):
        if merged and len(re.findall(r'[A-Za-z0-9]+', s)) < MIN_SENTENCE_WORDS:
            merged[-1] = merged[-1] + ' ' + s
        else:
            merged.append(s)
    return merged


def _sentence_key(sentence: str) -> str:
    """句子的规范化形式（小写，只保留字母数字），用来统计逐字重复。"""
    return re.sub(r'[^a-z0-9]+', ' ', sentence.lower()).strip()


def _trim_tail(sentences: list, repeated: frozenset = frozenset()) -> str:
    """从结尾开始逐句删除：命中推广语规则，或者属于"在很多文章结尾重复出现"的句子。
    遇到第一句正常的正文就停止，最多删 MAX_PROMO_SENTENCES 句。"""
    sentences = list(sentences)
    removed_sentences = removed_words = 0
    while sentences and removed_sentences < MAX_PROMO_SENTENCES:
        last = sentences[-1]
        n_words = len(last.split())
        is_boilerplate = (_RE_PROMO_SENTENCE.search(last)
                          or _sentence_key(last) in repeated)
        if (not is_boilerplate or n_words > MAX_PROMO_SENTENCE_WORDS
                or removed_words + n_words > MAX_TAIL_WORDS_REMOVED):
            break
        sentences.pop()
        removed_sentences += 1
        removed_words += n_words
    return ' '.join(sentences)


def strip_promo_tail(text: str) -> str:
    """只用规则删除单篇文章结尾的推广语和作者简介（不统计重复句）。

    只看结尾，所以正文中间提到 "Twitter" 的句子不受影响。
    """
    return _trim_tail(_split_sentences(text))


def strip_boilerplate_tails(texts: pd.Series) -> pd.Series:
    """对整个数据集删除结尾的推广语，以及"在至少 BOILERPLATE_MIN_DOCS 篇文章结尾逐字重复"的句子。

    重复句是在整个数据集上统计的，*不看标签*，所以对真假两类一视同仁。
    """
    from collections import Counter

    sentences = texts.map(_split_sentences)
    doc_count = Counter()
    for sents in sentences:
        # 每篇文章里同一句只算一次（set），这样统计的是"出现在多少篇文章里"
        doc_count.update({k for k in map(_sentence_key, sents[-TAIL_SENTENCES_CHECKED:])
                          if len(k.split()) >= MIN_SENTENCE_WORDS})
    repeated = frozenset(k for k, n in doc_count.items() if n >= BOILERPLATE_MIN_DOCS)
    return sentences.map(lambda s: _trim_tail(s, repeated))


def load_welfake_raw() -> pd.DataFrame:
    """读取原始 WELFake，并把标签改成本项目的约定（1 = 真，0 = 假）。

    ⚠️ 标签方向
        Zenodo 页面写的是 "0 = fake and 1 = real"，但实际数据 *正好相反*。
        验证方法：WELFake 包含 ISOT 的文章，其中 21,416 篇 ISOT 真新闻全部标为 0，
        22,641 篇 ISOT 假新闻标为 1（只有 1 篇例外）。论文中"37,106 篇假新闻"的数量
        也和 label == 1 的数量一致。所以这里用 1 - label 转换。
        verify_welfake_label_direction() 每次构建时都会重新检查这一点。
    """
    path = download(WELFAKE_URL, WELFAKE_FILE, WELFAKE_MD5)
    df = pd.read_csv(path, keep_default_na=False)
    df = df.rename(columns={'Unnamed: 0': 'row'})
    df['doc_id'] = [f'welfake_{i:05d}' for i in df['row']]
    df['label'] = 1 - df['label'].astype(int)
    return df[['doc_id', 'label', 'title', 'text']]


def verify_welfake_label_direction(welfake: pd.DataFrame, isot_raw: pd.DataFrame) -> pd.DataFrame:
    """用 WELFake 里包含的 ISOT 文章检查标签方向是否正确。

    对每篇能在 ISOT 里找到原文的 WELFake 文章，比较两边的标签。转换正确时，两边应该几乎完全一致。

    Returns:
        交叉表：行是 ISOT 标签，列是转换后的 WELFake 标签。

    Raises:
        AssertionError: 一致率低于 99.9%，说明标签方向可能又反了。
    """
    isot_key = _text_key(isot_raw['text'])
    isot_label = (isot_raw.assign(k=isot_key)
                          .loc[lambda d: d['k'].str.len() > 50]
                          .drop_duplicates('k').set_index('k')['label'])
    matched_isot_label = _text_key(welfake['text']).map(isot_label)
    both = welfake.assign(isot_label=matched_isot_label).dropna(subset=['isot_label'])

    agreement = (both['isot_label'] == both['label']).mean()
    assert agreement > 0.999, f'WELFake/ISOT label agreement only {agreement:.3%}'
    return pd.crosstab(both['isot_label'].astype(int).rename('ISOT label'),
                       both['label'].rename('WELFake label (converted)'))


def build_welfake_external(verbose: bool = True):
    """构建"WELFake 去掉 ISOT"的外部测试集，处理方式和 ISOT 完全一致。

    步骤
        1. 读取并转换标签方向，再用 ISOT 重叠部分验证一遍
        2. 用 src/data.py 的同一套规则清洗标题和正文；再处理 WELFake 特有的来源痕迹：
           标题的出版方后缀、结尾的推广语和作者简介、"Breitbart" 这个来源名称
        3. 和 ISOT 管线一样：删除正文少于 MIN_BODY_WORDS 的文章、规范化后完全重复的文章；
           另外删除非英文文章
        4. 删除所有和 ISOT 有关联的文章：先用原文比对删掉副本，再比较五种指纹
           （完全相同、标题、开头 25 词、结尾 25 词、中间 25 词）。
           比 ISOT 内部划分更严格：只要有一个指纹相同就删除，因为外部测试集里
           哪怕混入一篇 ISOT 文章，都会高估跨数据集表现。

        5. 和 ISOT 一样做近似重复分组和按组分层划分（64/16/20）

    Returns:
        (df, report)：列与 load_dataset() 完全一致。
    """
    from src.data import load_raw   # 只在构建时需要

    report = {}
    raw = load_welfake_raw()
    isot_raw = load_raw()
    report['raw_total'] = len(raw)
    report['label_check'] = verify_welfake_label_direction(raw, isot_raw).to_dict()

    # 先用原文比对，删掉明显是 ISOT 副本的文章（约 4.4 万篇）。这一步很便宜，
    # 可以避免对它们做耗时的清洗。
    isot_raw_keys = _key_set(_text_key(isot_raw['text']).where(lambda k: k.str.len() > 50))
    is_isot_copy = _text_key(raw['text']).isin(isot_raw_keys)
    report['removed_isot_copies_raw_match'] = _count_by_label(raw[is_isot_copy])
    df = raw[~is_isot_copy].copy()

    df['title'] = (df['title'].map(clean_title)
                              .str.replace(_RE_PUBLISHER_SUFFIX, '', regex=True)
                              .str.replace(_RE_SOURCE_NAME, '', regex=True)
                              .str.replace(r'\s+', ' ', regex=True).str.strip())
    # 先用和 ISOT 相同的规则清洗，再处理 WELFake 特有的结尾推广语和来源名称
    df['text'] = (strip_boilerplate_tails(df['text'].map(clean_text))
                  .str.replace(_RE_SOURCE_NAME, '', regex=True)
                  .str.replace(r'\s+', ' ', regex=True).str.strip())
    df['content'] = (df['title'] + ' ' + df['text']).str.strip()

    short = df['text'].str.split().str.len() < MIN_BODY_WORDS
    report['removed_short_body'] = _count_by_label(df[short])
    df = df[~short].copy()

    df['model_text'] = to_model_text(df['content'])

    # 非英文文章：几乎全是假新闻（俄语、西班牙语、德语等转载）。保留的话，
    # "不是英文"本身就成了假新闻信号，而 ISOT 模型从没见过非英文，测出来的结果没有意义。
    non_english = _english_share(df['model_text']) < MIN_ENGLISH_SHARE
    report['removed_non_english'] = _count_by_label(df[non_english])
    df = df[~non_english]

    conflicting = df.groupby('model_text')['label'].transform('nunique') > 1
    report['removed_conflicting_label_rows'] = int(conflicting.sum())
    df = df[~conflicting]
    dup = df.duplicated('model_text', keep='first')
    report['removed_exact_duplicates'] = _count_by_label(df[dup])
    df = df[~dup].copy()

    # 剩下的再和 *清洗后* 的 ISOT 比较五种指纹，任何一个相同就删除。
    # 能抓到原文略有差异、但清洗后相同的副本，以及换了开头或标题的近似重复。
    # 注意：清洗后的 ISOT 是 load_dataset() 的全部 37,982 篇（train + val + test），
    # 不只是 train。外部测试集必须和 ISOT 的 *任何* 部分都没有重叠。
    isot_clean = load_dataset(verbose=False)
    isot_keys = _fingerprints(isot_clean['title'], isot_clean['text'], isot_clean['model_text'])
    ext_keys = _fingerprints(df['title'], df['text'], df['model_text'])
    linked = pd.Series(False, index=df.index)
    for name in ext_keys:
        linked |= ext_keys[name].isin(_key_set(isot_keys[name]))
    report['removed_isot_overlap_fingerprint'] = _count_by_label(df[linked])
    df = df[~linked].reset_index(drop=True)

    report['final_total'] = len(df)
    report['final_by_label'] = _count_by_label(df)

    # 5. 划分：和 ISOT 完全相同的方法 —— 近似重复分组 + 按组分层的 64/16/20 划分。
    #    用于"WELFake → WELFake"参照实验。ISOT 训练的模型不需要这个划分，但它也会在同一个
    #    test 上评估，两个实验才能在 *同一批文章* 上比较。
    df['group_id'] = _group_near_duplicates(df)
    df['split'] = _assign_splits(df, SEED)
    report['final_by_split_and_label'] = {
        name: _count_by_label(part) for name, part in df.groupby('split')}

    if verbose:
        print(json.dumps(report, indent=2, default=str))
    return df[OUTPUT_COLUMNS], report


def load_welfake_external(use_cache: bool = True) -> pd.DataFrame:
    """读取"WELFake 去掉 ISOT"的外部测试集（第一次运行约需 3–4 分钟，之后读缓存）。

    缓存与 src/data.py、src/external.py 和原始 WELFake 文件绑定，任何一个变化都会自动重建。
    """
    fingerprint = _cache_fingerprint()
    if use_cache and WELFAKE_CACHE.exists() and WELFAKE_CACHE_META.exists():
        meta = json.loads(WELFAKE_CACHE_META.read_text())
        if meta.get('fingerprint') == fingerprint:
            df = pd.read_csv(WELFAKE_CACHE, keep_default_na=False)
            _check_splits_locked(df, WELFAKE_SPLITS_PATH)
            return df

    df, report = build_welfake_external()
    # 和 ISOT 一样锁定划分：以后重建时划分如果变了会直接报错
    _check_splits_locked(df, WELFAKE_SPLITS_PATH)
    df.to_csv(WELFAKE_CACHE, index=False)
    WELFAKE_CACHE_META.write_text(json.dumps(
        {'fingerprint': fingerprint, 'report': report}, indent=2, default=str))
    return df


def load_welfake_report() -> dict:
    """最近一次构建的统计信息"""
    return json.loads(WELFAKE_CACHE_META.read_text())['report']


# ─────────────────────────────────────────────────────────────────────────────
# LIAR
# ─────────────────────────────────────────────────────────────────────────────

LIAR_COLUMNS = ['id', 'label6', 'statement', 'subject', 'speaker', 'job_title', 'state',
                'party', 'barely_true_count', 'false_count', 'half_true_count',
                'mostly_true_count', 'pants_on_fire_count', 'context']

# LIAR 有 6 级标签，转成二分类。half-true 归为"真"是文献中最常见的做法（与 Wang 2017 之后
# 多数二分类研究一致），但它本身含糊，所以 load_liar() 默认保留 label6，方便以后改用其他划分。
LIAR_BINARY = {'true': 1, 'mostly-true': 1, 'half-true': 1,
               'barely-true': 0, 'false': 0, 'pants-fire': 0}


def load_liar() -> pd.DataFrame:
    """读取 LIAR 的 train / valid / test，返回和 ISOT 相同风格的列。

    LIAR 只有一句陈述，没有标题，所以 title 为空、text 就是 statement。
    split 沿用 LIAR 官方划分（valid 改名为 val）。
    """
    path = download(LIAR_URL, LIAR_FILE, LIAR_MD5)
    frames = []
    with zipfile.ZipFile(path) as z:
        for part, split in (('train', 'train'), ('valid', 'val'), ('test', 'test')):
            with z.open(f'{part}.tsv') as f:
                # quoting=3 (QUOTE_NONE)：陈述里有未配对的引号，按普通字符读取
                d = pd.read_csv(io.TextIOWrapper(f, encoding='utf-8'), sep='\t', header=None,
                                names=LIAR_COLUMNS, quoting=3, keep_default_na=False)
            frames.append(d.assign(split=split))
    df = pd.concat(frames, ignore_index=True)

    df['doc_id'] = 'liar_' + df['id'].str.replace('.json', '', regex=False)
    df['label'] = df['label6'].map(LIAR_BINARY)
    if df['label'].isna().any():
        raise ValueError(f"Unknown LIAR labels: {sorted(df.loc[df['label'].isna(), 'label6'].unique())}")
    df['label'] = df['label'].astype(int)
    df['title'] = ''
    df['text'] = df['statement'].map(clean_text)
    df['content'] = df['text']
    df['model_text'] = to_model_text(df['content'])
    return df[['doc_id', 'label', 'label6', 'title', 'text', 'content', 'model_text', 'split']]


def load_liar_metadata() -> pd.DataFrame:
    """LIAR 的说话人、职务、州、党派、话题和场合。

    notebook 09 只用它们给错误分组；5f 把说话人、职务、州和场合（不含党派）作为 *发言背景*
    交给 LLM，检验"缺少背景"是不是瓶颈（见 src/llm_factcheck.py）。

    不返回"历史核查次数"（barely_true_count 等）：按数据集说明，它们包含当前这条陈述的标签。
    """
    path = download(LIAR_URL, LIAR_FILE, LIAR_MD5)
    frames = []
    with zipfile.ZipFile(path) as z:
        for part, split in (('train', 'train'), ('valid', 'val'), ('test', 'test')):
            with z.open(f'{part}.tsv') as f:
                d = pd.read_csv(io.TextIOWrapper(f, encoding='utf-8'), sep='\t', header=None,
                                names=LIAR_COLUMNS, quoting=3, keep_default_na=False)
            frames.append(d.assign(split=split))
    df = pd.concat(frames, ignore_index=True)
    df['doc_id'] = 'liar_' + df['id'].str.replace('.json', '', regex=False)
    # job_title、state 用于 5f（告诉模型说话人的职务和所在州）
    return df[['doc_id', 'split', 'speaker', 'job_title', 'state', 'party', 'subject', 'context']]


# ─────────────────────────────────────────────────────────────────────────────
# 内部辅助函数
# ─────────────────────────────────────────────────────────────────────────────

def _text_key(text: pd.Series) -> pd.Series:
    """原始正文的规范化前 300 个字符，用来匹配同一篇文章的不同副本。"""
    return to_model_text(text).str[:300]


def _key_set(keys: pd.Series) -> set:
    """把一列指纹转成集合，并 *去掉 NaN*。

    为什么必须去掉 NaN：pandas 的 Series.isin() 会把 NaN 和 NaN 视为相等。
    "太短、不参与比较"的指纹记为 NaN；如果集合里留着 NaN，所有这类文章都会被误判为重叠。
    """
    return set(keys.dropna())


def _english_share(model_text: pd.Series) -> pd.Series:
    """每篇文章中常见英文虚词的占比"""
    return model_text.str.split().map(
        lambda words: sum(w in ENGLISH_FUNCTION_WORDS for w in words) / max(1, len(words)))


def _fingerprints(title: pd.Series, text: pd.Series, model_text: pd.Series) -> dict:
    """五种指纹：src/data.py 分组用的四种（全文、标题、开头、结尾），再加上正文中间
    25 词（第 50–75 个词，只用于至少 100 词的文章）。外部测试集要求零重叠，所以比 ISOT
    内部分组多用一种。"""
    n = NEAR_DUP_LEAD_WORDS
    title_norm = to_model_text(title)
    words = to_model_text(text).str.split()
    long_enough = words.str.len() >= n
    return {
        'exact': model_text,
        'title': title_norm.where(title_norm.str.split().str.len() >= NEAR_DUP_MIN_TITLE_WORDS),
        'lead': words.str[:n].str.join(' ').where(long_enough),
        'tail': words.str[-n:].str.join(' ').where(long_enough),
        'middle': words.str[50:50 + n].str.join(' ').where(words.str.len() >= 100),
    }


def _count_by_label(df: pd.DataFrame) -> dict:
    counts = df['label'].value_counts()
    return {'fake': int(counts.get(0, 0)), 'real': int(counts.get(1, 0))}


def _cache_fingerprint() -> str:
    """src/data.py + 本文件 + 原始 WELFake 的哈希"""
    h = hashlib.sha256()
    for path in (PROJECT_ROOT / 'src' / 'data.py', Path(__file__)):
        h.update(path.read_bytes())
    h.update(WELFAKE_MD5.encode())
    return h.hexdigest()
