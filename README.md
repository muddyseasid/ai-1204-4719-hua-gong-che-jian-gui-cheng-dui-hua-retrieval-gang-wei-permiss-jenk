> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 化工车间规程对话检索与岗位权限版本失效引擎 (`sop_rag_sentinel`)

面向化工车间班组操作规程（SOP）多轮问询的纯 Python 3.11 标准库对话检索与权限-版本失效引擎。系统围绕「班组多轮问询 → 岗位与防爆区权限预裁剪 → 废止规程与陈旧缓存失效 → 异构尺度混合召回 → 温度校准与高危无依据拒答 → 篡改可检测安全笔录」构建端到端可审计流水线。

## 核心能力

- **步骤/联锁分块与精确字符偏移 (`manual_splitter`)**：按化工规程步骤、`【联锁条件】`、`【防爆要求】`、`【应急处置】`切分，保护 `H₂SO₄`、`Cl₂`、`65.0℃`、`R-201` 等工艺词元不被截断，严格保持原始文本字符级 `[char_start, char_end)` 切片还原。
- **班组多轮共指与受控束搜索改写 (`coref_resolver`)**：解析“这台釜”“那个切断阀”“那台泵”及省略主语问询，采用 Wu 长度归一化与 n-gram 重复阻断的受控束搜索，防止重复循环与短句偏置。
- **岗位密级与防爆禁区权限仲裁 (`role_gatekeeper`)**：显式优先级表（`TEMP_SUSPEND_DENY > EX_ZONE_DENY > CLEARANCE_DENY > UNIT_ALLOW > DEFAULT_DENY`），规则顺序无关，在检索打分前硬裁剪越权工段规程。
- **BM25 与工艺向量异构融合 (`dense_lex_merge`)**：融合 Okapi BM25 词法召回与 64 维化工工艺语义向量余弦召回，通过 RRF 与经验分位数排名实现常数倍缩放不变性。
- **规程生效窗重叠检测与废止缓存失效 (`superseded_prune`)**：检测同规程多修订版生效时间窗重叠冲突，通过 SQLite WAL 事务与乐观锁版本号提交废止并写入墓碑表，同步作废陈旧检索缓存。
- **温度缩放校准与高危操作拒答 (`answer_verifier`)**：在验证集上拟合温度参数 $T^*$ 降低 ECE 与 NLL，逐句溯源核对引用偏移，对短接联锁、强行开阀等无依据高危问询及 OOD 设备位号显式拒答；高危问询强制覆盖锚定规程的联锁动作、防爆禁令与应急撤离全部处置变更条款，按紧急优先阅读预算出答，常规条款超预算显式截断。
- **句级原子条款台账与重叠块去重 (`clause_ledger`)**：直接在原始规程正文上按句切分并记录绝对字符偏移，重叠分块命中同一句时合并为唯一条目（同句不重复、偏移不漂移），每条引用均可在原规程中逐字回读到那一句。
- **安全笔录与哈希链留证 (`safety_transcript`)**：记录每轮问询的改写结果、岗位拦截原因码、废止剔除明细与引用偏移，使用 SHA-256 哈希链防篡改留证。

## 快速运行（纯 Python 3.11 标准库，零第三方依赖）

```bash
# 1. 运行全部单元测试与端到端测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 运行基线 + 规程修订废止 + 缓存失效重算演示
PYTHONPATH=src python3 -m sop_rag_sentinel.cli demo

# 3. 运行脏数据与安全退化演示（越权、停岗、高危拒答、时间窗重叠、陈旧锁冲突）
PYTHONPATH=src python3 -m sop_rag_sentinel.cli degraded

# 4. 单轮问询 / 修订废止 / 岗位状态变更 / 笔录校验
PYTHONPATH=src python3 -m sop_rag_sentinel.cli ask \
  --operator OP-204 \
  --query "这台釜超温触发联锁时，紧急切断阀怎么动作？" \
  --history-json '[{"role":"operator","text":"正在巡检氯化反应釜 R-201"}]'

PYTHONPATH=src python3 -m sop_rag_sentinel.cli transcript --verify-chain

# 5. 启动 HTTP API 服务（默认端口 8000；Compose 映射 18219:8000）
PYTHONPATH=src python3 -m sop_rag_sentinel.server --host 127.0.0.1 --port 8000
```

## Docker Compose 部署

```bash
docker compose up --build -d
curl http://127.0.0.1:18219/healthz
curl http://127.0.0.1:18219/routes
```

## 目录结构

- `configs/sop_policy.json`：分块、束搜索、BM25/RRF 融合、温度校准、高危词表与 ACL 优先级配置。
- `sample_data/`：化工车间基线规程与权限包、修订废止通知包、脏数据与越权退化场景包。
- `src/sop_rag_sentinel/core/sop_ledger.py`：SQLite WAL 持久化账本（规程版本、墓碑、操作员、ACL 规则、缓存、安全笔录）。
- `src/sop_rag_sentinel/{manual_splitter,coref_resolver,role_gatekeeper,dense_lex_merge,superseded_prune,answer_verifier,clause_ledger,safety_transcript}/`：8 个物理隔离的业务子包。
- `docs/DEPTH.md` 与 `docs/SPEC.md`：模块边界、陷阱登记与接口数据契约规范。
