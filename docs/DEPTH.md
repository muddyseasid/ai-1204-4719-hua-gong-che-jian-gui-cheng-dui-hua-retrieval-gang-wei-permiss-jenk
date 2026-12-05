# 项目工程深度与陷阱登记

- 项目名称：化工车间规程对话检索与岗位权限版本失效引擎 (`sop_rag_sentinel`)
- 领域：AI/ML - 搜索与推荐
- 规模：精简
- 形态：纯后端（CLI + ThreadingHTTPServer API，Python 3.11 零第三方依赖）
- 持久化状态：SQLite WAL (`src/sop_rag_sentinel/core/sop_ledger.py`)

## 功能模块

| 编号 | 模块名称 | 核心职责 | 核心文件 | 独立测试 |
| --- | --- | --- | --- | --- |
| M1 | `manual_splitter` | 化工车间 SOP 按步骤与联锁条件分块，保护化学式/温度符号并保持精确字符级 `[start, end)` 偏移映射 | `src/sop_rag_sentinel/manual_splitter/contracts.py` `src/sop_rag_sentinel/manual_splitter/chunk_engine.py` `src/sop_rag_sentinel/manual_splitter/service.py` | `tests/test_manual_splitter.py` |
| M2 | `coref_resolver` | 班组多轮对话设备代称与省略主语共指改写，执行 Wu 长度归一化与 n-gram 防重复循环的受控束搜索 | `src/sop_rag_sentinel/coref_resolver/contracts.py` `src/sop_rag_sentinel/coref_resolver/beam_rewriter.py` `src/sop_rag_sentinel/coref_resolver/service.py` | `tests/test_coref_resolver.py` |
| M3 | `role_gatekeeper` | 岗位权限、防爆一区持证与临时停岗多规则显式优先级仲裁（规则顺序无关），检索前硬裁剪越权工段规程 | `src/sop_rag_sentinel/role_gatekeeper/contracts.py` `src/sop_rag_sentinel/role_gatekeeper/clearance_arbiter.py` `src/sop_rag_sentinel/role_gatekeeper/service.py` | `tests/test_role_gatekeeper.py` |
| M4 | `dense_lex_merge` | Okapi BM25 词法与 64 维化工工艺特征向量混合召回，基于 RRF 与经验分位数的常数倍缩放不变融合 | `src/sop_rag_sentinel/dense_lex_merge/contracts.py` `src/sop_rag_sentinel/dense_lex_merge/hybrid_ranker.py` `src/sop_rag_sentinel/dense_lex_merge/service.py` | `tests/test_dense_lex_merge.py` |
| M5 | `superseded_prune` | 规程修订版生效窗重叠检测、乐观锁废止提交、墓碑强制剔除与版本/权限变更后陈旧检索缓存自动失效 | `src/sop_rag_sentinel/superseded_prune/contracts.py` `src/sop_rag_sentinel/superseded_prune/revision_guard.py` `src/sop_rag_sentinel/superseded_prune/service.py` | `tests/test_superseded_prune.py` |
| M6 | `answer_verifier` | 温度缩放置信度校准降低 ECE/NLL、操作步骤逐句溯源核对与无依据高危操作/OOD 设备显式拒答；高危问询强制覆盖同规程全部处置变更条款并按紧急优先阅读预算出答 | `src/sop_rag_sentinel/answer_verifier/contracts.py` `src/sop_rag_sentinel/answer_verifier/evidence_calibrator.py` `src/sop_rag_sentinel/answer_verifier/service.py` | `tests/test_answer_verifier.py` `tests/test_high_risk_answer_coverage.py` |
| M7 | `safety_transcript` | 化工规程对话检索安全笔录留证、岗位拦截与废止剔除原因码聚合、SHA-256 哈希链完整性校验与端到端编排 | `src/sop_rag_sentinel/safety_transcript/contracts.py` `src/sop_rag_sentinel/safety_transcript/audit_recorder.py` `src/sop_rag_sentinel/safety_transcript/service.py` | `tests/test_safety_transcript.py` |
| M8 | `clause_ledger` | 以原始规程正文为基准的原子句切分与精确字符偏移台账；重叠分块合并为唯一句级条目（同句不重复、偏移不漂移），标注联锁/防爆/应急条款类别与多来源块溯源 | `src/sop_rag_sentinel/clause_ledger/contracts.py` `src/sop_rag_sentinel/clause_ledger/extractor.py` `src/sop_rag_sentinel/clause_ledger/service.py` | `tests/test_clause_ledger.py` `tests/test_high_risk_answer_coverage.py` |

## 陷阱登记

| 编号 | 陷阱场景 | 工程处理机制 | 处理位置 | 测试 |
| --- | --- | --- | --- | --- |
| TRAP-19 | 岗位白名单、防爆禁区与临时停岗多规则同时命中导致顺序依赖误放行 | 显式优先级表（`1000 > 900 > 800 > 500 > 0`）与规范化排序（同级 DENY 优先），任意排列规则结果完全一致 | `src/sop_rag_sentinel/role_gatekeeper/clearance_arbiter.py` | `tests/test_role_gatekeeper.py::TestRoleGatekeeper::test_trap19_rule_order_invariance_under_all_permutations` |
| TRAP-25 | 化工规程新旧修订版生效时间窗重叠导致同一时刻存在双有效版本 | 基于半开区间 `[effective_from, effective_to)` 交叉检测重叠窗并记录冲突区间，默认拒绝冲突激活 | `src/sop_rag_sentinel/superseded_prune/revision_guard.py` | `tests/test_superseded_prune.py::TestSupersededPrune::test_trap25_effective_window_overlap_detected_and_blocked` |
| TRAP-26 | 并发提交规程废止或岗位权限变更导致后写覆盖前写 | SQLite `BEGIN IMMEDIATE` 事务内校验 `WHERE lock_version = expected_lock_version`，陈旧提交抛出 `OptimisticLockConflictError` 并返回 HTTP 409 | `src/sop_rag_sentinel/core/sop_ledger.py` | `tests/test_superseded_prune.py::TestSupersededPrune::test_trap26_optimistic_lock_rejects_stale_supersede_commit` |
| TRAP-44 | 检索模型原始打分过度自信且面对高危违规或 OOD 位号易幻觉作答 | 拟合温度缩放 $T^*$ 降低 ECE 与 NLL；对高危违规动词及证据外设备位号执行显式拒答并清零伪造步骤 | `src/sop_rag_sentinel/answer_verifier/evidence_calibrator.py` | `tests/test_answer_verifier.py::TestAnswerVerifier::test_trap44_temperature_scaling_reduces_ece_and_nll` |
| TRAP-45 | 全角标点、`℃` 与 `H₂SO₄`/`Cl₂` 混排 SOP 分块后字符偏移漂移或截断化学式 | 直接在原始 Unicode 文本上计算 `[char_start, char_end)` 并保护化学式/温压/位号原子区间，保证逐字切片还原 | `src/sop_rag_sentinel/manual_splitter/chunk_engine.py` | `tests/test_manual_splitter.py::TestManualSplitter::test_trap45_fullwidth_chemical_exact_offset_roundtrip` |
| TRAP-49 | 多轮对话改写束搜索陷入重复 n-gram 循环或偏袒过短残缺改写 | 实现 Wu 长度归一化评分与硬性 n-gram 重复剪枝，阻断重复循环展开并保留完整设备上下文 | `src/sop_rag_sentinel/coref_resolver/beam_rewriter.py` | `tests/test_coref_resolver.py::TestCorefResolver::test_trap49_ngram_repeat_blocking_prevents_beam_loops` |
| TRAP-50 | BM25 词法分与工艺向量余弦分尺度异构，线性加权在缩放后排序反转 | 采用 RRF 与经验分位数排名融合，对任一路分数乘以正数常数倍后融合分与排序严格不变 | `src/sop_rag_sentinel/dense_lex_merge/hybrid_ranker.py` | `tests/test_dense_lex_merge.py::TestDenseLexMerge::test_trap50_rrf_scaling_invariance_vs_naive_linear_failure` |
| TRAP-54 | 规程废止或岗位权限更新后陈旧检索缓存仍返回作废版本或旧权限结果 | 将缓存键绑定 `operator_id + acl_context_digest + policy_epoch_digest`，并在废止/权限提交事务内同步标记旧缓存失效 | `src/sop_rag_sentinel/superseded_prune/service.py` | `tests/test_superseded_prune.py::TestSupersededPrune::test_trap54_cache_auto_invalidated_on_revision_supersede` |
| TRAP-61 | 高危问询只取 top2 块各前两句，同篇防爆禁令与撤离要求被截掉；引用按整段标注回读对不上原句；重叠分块同句重复/偏移漂移；全篇贴入超出紧急阅读上限 | M8 句级台账以原规程正文唯一切句并按 `(rev_id, char_start, char_end)` 合并重叠块；M6 高危问询按锚定规程强制补齐联锁/防爆/应急全部处置变更条款，引用偏移精确到句且逐句可回读；答复按紧急优先阅读预算渲染，常规条款显式截断计数 | `src/sop_rag_sentinel/clause_ledger/extractor.py` `src/sop_rag_sentinel/answer_verifier/evidence_calibrator.py` | `tests/test_high_risk_answer_coverage.py` `tests/test_clause_ledger.py` |
