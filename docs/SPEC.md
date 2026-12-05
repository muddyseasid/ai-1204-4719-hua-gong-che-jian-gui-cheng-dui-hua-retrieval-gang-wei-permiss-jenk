# 系统架构与数据契约规范 (`SPEC`)

## 1. 模块依赖拓扑（严格 DAG）

```text
manual_splitter (M1) ──┐
                       ├──► role_gatekeeper (M3) ──► superseded_prune (M5) ──► dense_lex_merge (M4) ──► answer_verifier (M6) ──┐
coref_resolver  (M2) ──┴──────────────────────────────────────────────────────► dense_lex_merge (M4)                           ├──► safety_transcript (M7)
                                                                                  clause_ledger (M8) ──► answer_verifier (M6) ──┘
                                                                                                                               │
core/sop_ledger.py (SQLite WAL) ◄──────────────────────────────────── M3 / M5 / M7 ────────────────────────────────────────────┘
```

跨模块引用仅允许通过各子包公开门面（`__init__.py`、`contracts.py`、`service.py`），禁止跨模块直接导入内部算法引擎文件。`clause_ledger` (M8) 只依赖 `manual_splitter` 的契约与实体提取正则；`answer_verifier` (M6) 通过 M8 门面取得句级台账，不直接触碰 M1 内部引擎。

### 高危问询答复协议（TRAP-61）

1. **句级台账**：M8 在原始规程正文上按句末标点切分原子句，记录绝对偏移 `[char_start, char_end)`；重叠分块命中同一句时按 `(rev_id, char_start, char_end)` 合并为唯一条目并保留多来源块 ID，保证同句不重复、偏移不漂移，且 `body[start:end] == clause.text` 恒成立。
2. **处置变更条款强制覆盖**：M6 识别高危问询（联锁/冒烟/泄漏/撤离等关键词）后，以问询自身设备位号锚定规程，强制纳入该锚定规程全部 `interlock / ex_safety / emergency` 句级条款，任一家族缺失即返回 `REFUSED_INSUFFICIENT_EVIDENCE / SAFETY_CLAUSE_COVERAGE_INCOMPLETE`，禁止输出不完整处置指令。
3. **逐句可回读引用**：每条 `clause_traces` 偏移指向原规程中那一句（非整块），引用形式 `[rev_id @char_start:char_end]`，回读必须逐字相等。
4. **紧急优先阅读预算**：答复先渲染「紧急处置阅读区」（联锁动作→应急/撤离→防爆禁令），保证全部强制安全条款落在 `emergency_reading_budget_chars` 预算内；常规操作条款置于其后，超预算部分以显式截断计数告知，不静默丢弃。

## 2. SQLite WAL 持久化表结构

| 表名 | 主键 | 关键字段 | 跨模块状态传播作用 |
| --- | --- | --- | --- |
| `sop_revisions` | `rev_id` | `doc_id`, `workshop_unit`, `ex_zone`, `min_clearance`, `effective_from`, `effective_to`, `status`, `lock_version`, `body` | 规程版本与生效时间窗权威数据源 |
| `superseded_tombstones` | `rev_id` | `doc_id`, `replaced_by_rev_id`, `reason`, `superseded_at` | 记录已废止修订版，驱动检索期强制剔除 |
| `operators` | `operator_id` | `role`, `clearance_level`, `authorized_units_json`, `certifications_json`, `temporary_suspended`, `lock_version` | 操作员岗位密级、持证及临时停岗状态 |
| `acl_rules` | `rule_id` | `rule_kind`, `effect`, `priority`, `role`, `workshop_unit`, `ex_zone`, `required_cert`, `reason_code`, `lock_version` | 显式优先级权限仲裁规则表 |
| `retrieval_cache` | `cache_key` | `normalized_query`, `operator_id`, `policy_epoch_digest`, `payload_json`, `invalidated` | 绑定纪元摘要的检索结果缓存，版本或权限变更时自动失效 |
| `safety_transcripts` | `transcript_id` | `session_id`, `operator_id`, `verdict`, `reason_code`, `policy_epoch_digest`, `cache_hit`, `calibrated_confidence`, `prev_hash`, `record_hash` | 篡改可检测的安全审计笔录链 |

## 3. 版本与权限跨模块传播协议

1. **纪元摘要计算**：`policy_epoch_digest = SHA256(config_digest || sop_revisions || superseded_tombstones || operators || acl_rules)[:24]`。
2. **乐观锁写事务**：`supersede_revision_tx` 与 `update_operator_tx` 均在 SQLite `BEGIN IMMEDIATE` 中验证 `lock_version == expected_lock_version`，更新成功时 `lock_version + 1` 并立即执行 `UPDATE retrieval_cache SET invalidated = 1 WHERE invalidated = 0`。
3. **缓存读取强校验**：读取缓存同时校验 `cache_key`（含 `acl_context_digest` 与最新 `policy_epoch_digest`）及 `invalidated == 0`，杜绝返回废止规程或旧权限下的陈旧答复。

## 4. HTTP API 契约

| 方法与路径 | 请求体 / 查询参数 | 成功响应 | 错误码 |
| --- | --- | --- | --- |
| `GET /healthz` | 无 | `200` `{status, journal_mode, policy_epoch_digest, cache_stats}` | — |
| `GET /routes` | 无 | `200` `{routes: [...]}` | — |
| `POST /api/ask` | `{session_id, operator_id, query, query_time?, history?}` | `200` `ShiftQueryResponse`（含 `verdict`, `reason_code`, `cited_rev_ids`, `clause_traces`, `record_hash`） | `400` 缺字段，`404` 未知操作员 |
| `POST /api/supersede` | `{old_rev_id, expected_lock_version, reason, new_revision?}` | `200` `SupersedeReceipt` | `400` 缺字段，`409` 乐观锁冲突或时间窗重叠 |
| `POST /api/roles` | `{operator_id, expected_lock_version, role?, clearance_level?, temporary_suspended?}` | `200` 更新回执与新纪元摘要 | `400` 缺字段，`409` 乐观锁冲突 |
| `GET /api/revisions` | `?doc_id=...` | `200` `{revisions, tombstones, window_conflicts}` | — |
| `GET /api/transcripts` | `?limit=30&session_id=...` | `200` `{count, chain_verification, transcripts}` | — |

## 5. 裁决与原因码枚举

- `GROUNDED_ANSWER` / `VERIFIED_ACTIVE_SOP`：通过权限校验、现行有效规程核验、温度校准及逐句溯源的可执行答复。
- `DENIED_BY_ACL` / `DENY_OPERATOR_TEMP_SUSPENDED` | `DENY_EX_ZONE_NO_CERT` | `DENY_CLEARANCE_INSUFFICIENT` | `DENY_NO_WHITELIST_MATCH`：岗位、防爆区持证或临时停岗权限拦截。
- `REFUSED_UNGROUNDED_HAZARD` / `HAZARDOUS_OPERATION_UNGROUNDED`：检测到高危违规操作意图（短接联锁、强行开阀等），显式拒答。
- `REFUSED_INSUFFICIENT_EVIDENCE` / `OOD_EQUIPMENT_OR_LOW_SUPPORT` | `NO_ACTIVE_AUTHORIZED_EVIDENCE` | `SAFETY_CLAUSE_COVERAGE_INCOMPLETE`：OOD 设备位号、校准置信度低于安全阈值，或高危问询锚定规程的联锁/防爆/应急条款家族未能完整逐句溯源，显式拒答。
