-- 每条标准化陈述只存一次。即使核查失败也可以记录任务，但不能据此复用答案。
CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL UNIQUE
);

-- 相同来源和正文只保存一份。检索分数取决于查询，因此放在关联表里。
CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    UNIQUE(title, body)
);

-- 每次核查都保留一行，包含失败和重复查询。
CREATE TABLE IF NOT EXISTS verification_runs (
    id INTEGER PRIMARY KEY,
    claim_id INTEGER NOT NULL REFERENCES claims(id),
    checked_at INTEGER NOT NULL,
    verdict TEXT NOT NULL CHECK(verdict IN ('Supported','Refuted','Insufficient Evidence')),
    searches INTEGER NOT NULL,
    trace TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_by_claim ON verification_runs(claim_id, checked_at);

-- 每次决策单独记录，以便按任务顺序回放。stop 也属于决策。
CREATE TABLE IF NOT EXISTS decisions (
    run_id INTEGER NOT NULL REFERENCES verification_runs(id),
    step INTEGER NOT NULL,
    detail TEXT NOT NULL,
    PRIMARY KEY(run_id, step)
);

-- 只有核查通过才产生版本。联合唯一约束同时提供按陈述和时间查询的索引。
CREATE TABLE IF NOT EXISTS memory_versions (
    id INTEGER PRIMARY KEY,
    claim_id INTEGER NOT NULL REFERENCES claims(id),
    run_id INTEGER NOT NULL UNIQUE REFERENCES verification_runs(id),
    verified_at INTEGER NOT NULL,
    valid_until INTEGER NOT NULL CHECK(valid_until > verified_at),
    reason TEXT NOT NULL,
    UNIQUE(claim_id, verified_at)
);

-- 一个版本可以有多条证据，同一条证据也可以被多个版本引用。
CREATE TABLE IF NOT EXISTS memory_evidence (
    version_id INTEGER NOT NULL REFERENCES memory_versions(id),
    evidence_id INTEGER NOT NULL REFERENCES evidence(id),
    score REAL NOT NULL CHECK(score BETWEEN 0 AND 1),
    PRIMARY KEY(version_id, evidence_id)
);

-- 冲突材料单独关联到任务，不进入可复用的证据链。
CREATE TABLE IF NOT EXISTS conflicts (
    run_id INTEGER NOT NULL REFERENCES verification_runs(id),
    evidence_id INTEGER NOT NULL REFERENCES evidence(id),
    PRIMARY KEY(run_id, evidence_id)
);

-- 兼容旧版只读查询。视图只拼接数据，不会额外复制正文。
CREATE VIEW IF NOT EXISTS demo_memory AS
SELECT c.text AS claim, v.verified_at, v.valid_until, e.title, e.body, m.score
FROM claims c JOIN memory_versions v ON v.claim_id=c.id
JOIN memory_evidence m ON m.version_id=v.id
JOIN evidence e ON e.id=m.evidence_id;

-- 向量描述的是陈述的文字。同一句话重新核查时，不需要为新证据复制向量。
-- 模型版本和文本、向量的联合摘要用于防止混用不同模型或损坏的缓存。
CREATE TABLE IF NOT EXISTS claim_vectors (
    claim_id INTEGER PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
    model_key TEXT NOT NULL,
    digest TEXT NOT NULL,
    vector BLOB NOT NULL
);

-- 只有实际通过复核的复用才计数。改写提问也指向被复用的原版本。
CREATE TABLE IF NOT EXISTS memory_hits (
    run_id INTEGER PRIMARY KEY REFERENCES verification_runs(id),
    version_id INTEGER NOT NULL REFERENCES memory_versions(id)
);
CREATE INDEX IF NOT EXISTS hits_by_version ON memory_hits(version_id);

-- 归档是一个带时间的事件，保留证据和历史版本，支持回看归档前的状态。
CREATE TABLE IF NOT EXISTS memory_archives (
    version_id INTEGER PRIMARY KEY REFERENCES memory_versions(id),
    archived_at INTEGER NOT NULL,
    reason TEXT NOT NULL,
    hits INTEGER NOT NULL,
    last_used INTEGER NOT NULL,
    sources INTEGER NOT NULL
);

-- 保留更正前后的证据 ID。原始冲突仍由 conflicts 表关联到同一次运行。
CREATE TABLE IF NOT EXISTS corrections (
    run_id INTEGER PRIMARY KEY REFERENCES verification_runs(id),
    previous_id INTEGER NOT NULL REFERENCES evidence(id),
    replacement_id INTEGER NOT NULL REFERENCES evidence(id),
    published_at INTEGER NOT NULL,
    CHECK(previous_id != replacement_id)
);
