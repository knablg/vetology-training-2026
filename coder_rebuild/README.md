# label_reports.py — 兽医影像报告的 LLM 打标与混淆矩阵

一条命令完成：读取 xlsx 报告 → 让 OpenAI 兼容接口的大模型对每个疾病判 positive/negative → 输出两张混淆矩阵。

## 1. 两张矩阵的语义

| 输出文件                             | y_true                        | y_pred                        | 用途                         |
| ------------------------------------ | ----------------------------- | ----------------------------- | ---------------------------- |
| `confusion_matrix_1_<输入名>.xlsx` | 人类报告（B–D 列）的标注结果 | AI 报告（F–H 列）的标注结果  | 比较两种 report 的差异       |
| `confusion_matrix_2_<输入名>.xlsx` | 输入表 I 列起的 gold label    | 人类报告（B–D 列）的标注结果 | 评估 prompt engineering 效果 |

每张矩阵一个疾病一行，**列布局以 `confusion_matrix_2` 为唯一基准**，两张矩阵都用它的 11 列：`condition` / `True Positive` / `False Negative` / `True Negative` / `False Positive` / `Sensitivity` / `Specificity` / `Check` / `Positive Ground` / `Negative Ground` / `Ground Truth`。其中 `Check` 与 `Ground Truth` 都等于四格之和，`Positive Ground = TP + FN`，`Negative Ground = TN + FP`。示例 `confusion_matrix_1` 末尾多出的 `Dropped (NaN)` 列不采用（该口径见第 6 节）。

另外还会导出 `labels_human_<输入名>.xlsx`、`labels_ai_<输入名>.xlsx`（逐 case 的标注明细，便于人工抽查）和 `label_cache.jsonl`（原始回复缓存）。

## 2. 输入文件约定

按**列位置**读取（源码顶部常量 `CASE_ID_COL` / `REPORT_SOURCES` / `CONDITIONS_START`）：

- A：`CaseID`
- B–D：人类报告的 Findings / Conclusions / Recommendations
- E：忽略（`Original Radiologist`）
- F–H：AI 报告的同名三段
- I 及之后：列名即疾病名，单元格值即 gold label（示例文件为 `Positive` / `Negative`）

真实数据与示例的列序完全一致，因此按位置读取是刻意设计：列名可以随意改，列位置不能改（E 列固定留空位、疾病列必须从 I 开始）。疾病清单不需要另行配置，直接取 I 列起的表头。B–D（或 F–H）三段全空的 case 不会调用接口，该 case 的所有疾病记为缺失。

## 3. 环境

只在 `vetology` conda 环境里安装和运行，不要动 base。已验证：Python 3.11.17 / pandas 3.0.6 / openai 2.53.0 / openpyxl 3.1.5 / tqdm 4.70.1。

```bash
conda activate vetology
pip install "pandas>=2.1" openpyxl openai tqdm   # python-dotenv 可选，用于读 .env
```

## 4. 使用

密钥走环境变量（`--api-key-env` 可换名，默认 `OPENAI_API_KEY`），base_url 用 `--base-url` 或 `OPENAI_BASE_URL`；也可 `--env-file .env`。

```bash
# 先干跑：只打印第一条渲染后的 prompt，不连接口、不落文件
python label_reports.py -i canine_thorax_example.xlsx -p prompt.txt -m <model> --dry-run

# 正式跑（默认输出到输入文件同目录，-o 可改）
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://...
python label_reports.py -i canine_thorax_example.xlsx -p prompt.txt -m <model> -o out/

# 只跑人类报告（只产矩阵 2）、先取前 20 例试 prompt
python label_reports.py -i big.xlsx -p prompt.txt -m <model> --sources human --limit 20
```

常用参数：

| 参数                                                                | 默认             | 说明                                                       |
| ------------------------------------------------------------------- | ---------------- | ---------------------------------------------------------- |
| `-i/--input`                                                      | 必填             | 输入 xlsx                                                  |
| `-p/--prompt`                                                     | `prompt.txt`   | 含 `{CaseID}` `{report}` `{conditions}` 占位符的模板 |
| `-m/--model`                                                      | 必填             | 模型名，也是缓存 key 的一部分                              |
| `--base-url` / `--api-key` / `--api-key-env` / `--env-file` | 读环境变量       | 接口地址与密钥                                             |
| `-o/--outdir`                                                     | 输入文件所在目录 | 输出目录                                                   |
| `--sources`                                                       | `human,ai`     | 参与打标的报告来源，逗号分隔                               |
| `--sheet`                                                         | `0`            | 工作表名或序号                                             |
| `-c/--concurrency`                                                | `4`            | 并发请求数                                                 |
| `--limit`                                                         | `0`（全部）    | 只打标前 N 个 case                                         |
| `--temperature`                                                   | `0.0`          | 打标任务建议保持 0                                         |
| `--timeout` / `--max-retries`                                   | `180` / `3`  | 单请求秒数、SDK 重试次数                                   |
| `--json-mode`                                                     | 关               | 请求 `response_format=json_object`                       |
| `--no-cache`                                                      | 关               | 忽略并跳过缓存                                             |
| `--dry-run`                                                       | 关               | 打印首条 prompt 后退出                                     |

## 5. 设计思路

- **prompt 渲染**：优先用 `str.format`，因此模板里 JSON 示例的花括号要写成 `{{ }}`（`prompt.txt` 已如此）。若模板花括号不合法导致 `KeyError`/`ValueError`，退化为逐个替换 `{CaseID}` / `{report}` / `{conditions}`，不会因为示例 JSON 就崩掉。
- **报告组装**：把该来源下非空的段落拼成 `段落名:\n正文`，段落名取表头并去掉括号补充说明（`Findings (original radiologist report)` → `Findings`）。这样人类报告和 AI 报告用同一套段落标签，矩阵 1 的对比才不会被措辞差异污染。
- **回复解析**：剥掉 ``` 代码围栏，取第一个 `{` 到最后一个 `}` 再 `json.loads`，容忍模型前后啰嗦。返回的 key 先做归一化（转小写、删空格与标点）再匹配疾病名，`"Peri-hilar Infiltrate"` 仍能落到 `perihilar_infiltrate`；值支持 `positive/pos/yes/y/true/1/present` 与对应否定形式。
- **缺失标签的处理**（最关键的一点）：只有 y_true 和 y_pred 同时有值的 case 才进入统计，因此某疾病有模型没答上的 case 会让 `Check`/`Ground Truth` 变小，而不是被当成 negative 虚增 specificity。缺多少格在 stdout 打印 `dropped N cells`。
- **行对齐**：标注结果与 gold label 都以 `CaseID` 为索引，比对前 `reindex`，不依赖行顺序。
- **缓存**：`label_cache.jsonl` 追加写（带线程锁），key = `sha256(model + source + case_id + prompt)`。同时保存 `raw` 原文，改解析规则后可以直接离线重放，不必再花 token。
- **并发与容错**：`ThreadPoolExecutor` 按来源并发；单个 case 抛异常只打印 warning 并把该 case 记为缺失，不会中断整轮打标。

## 6. 使用须知

1. **改了 prompt 或模型名，缓存 key 随之变化**，会自动重新请求；同 prompt 重复跑不花钱。要 A/B 两版 prompt，建议各用独立 `-o` 目录，否则 `labels_*.xlsx` 与矩阵文件会互相覆盖。
2. `--json-mode` 并非所有兼容网关都支持，报 4xx 就去掉该开关（脚本本身能解析带围栏/带解释文字的回复）。
3. `Sensitivity`/`Specificity` 分母为 0 时记 `0.0`。示例输入里多数疾病 gold 阳性数为 0，对应 `Sensitivity=0` 属正常，不是 bug。
4. 输出列严格按 `confusion_matrix_2` 的 11 列，**不写 `Dropped (NaN)`**：示例 `confusion_matrix_1` 里那一列只是原产文件的记录方式，被丢弃的格数改由 stdout 的 `dropped N cells` 承担。另注意示例矩阵 1 的 `Check=50`（来自 50 例的数据集），而 `canine_thorax_example.xlsx` 只有 5 例，所以矩阵 1 的绝对数字无法用示例输入复现，只能核对列结构与公式。
5. 输出文件一律覆盖写，不做增量合并；需要保留历史结果请换 `-o` 目录。
6. gold label 出现无法识别的写法时按缺失处理（会缩小 `Check`），跑完看一眼 stdout 的 missing 计数。

## 7. 自测

```bash
conda run -n vetology python -m unittest test_label_reports -v
```

18 项测试全部用桩客户端，不访问真实接口；其中包含一项一致性检查——用两个参考矩阵自身的 TP/FN/TN/FP 反推 `Check` / `Positive Ground` / `Negative Ground` / `Sensitivity` / `Specificity`，确认本脚本的公式与示例输出一致。
