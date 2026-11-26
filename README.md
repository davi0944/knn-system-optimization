# 精确近邻检索的跨层次性能优化

《系统优化》课程项目：从直接距离计算出发，通过 Gram 矩阵、部分排序、内存分块与 BLAS 线程调优，完成测量、分析、优化、验证闭环。

## 快速复现

Python 3.12，推荐独立虚拟环境，至少 2 GiB 可用内存。无需管理员权限、GPU 或外部数据集。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\run.ps1
# 快速冒烟运行（独立小规模结果，不替代完整实验）
.\run.ps1 -Quick
```

Linux/macOS：创建并激活虚拟环境后安装依赖，执行 `bash run.sh`；可用 `bash run.sh --quick`。PowerShell 如限制脚本运行，可逐步执行下面三条命令，无需修改系统策略。

```text
python verify.py
python benchmark.py --out runs/my_run
python report.py --results runs/my_run
```

每次使用新的输出目录；已有原始数据不会被追加覆盖。完整实验包含 36 次调优和 70 次独立验证，每次均有新子进程、一次预热、一次计时、全量查询正确性校验。耗时视 CPU 而定，通常数分钟。

## 交付内容

- `knn.py`：四种精确检索实现，稳定处理完全相等距离，检查输入范围。
- `benchmark.py`：固定种子数据生成、随机顺序调优、独立验证、原始数据与统计。
- `verify.py`：独立标量参考、边界条件、平移/缩放性质、非法输入测试。
- `report.py`：从原始实验结果生成中文 PDF/HTML 研究报告和图表。
- `results/`：本机完整实测的原始 JSONL、中间选参结果、汇总 CSV、环境清单、报告。
- `docs/`：方法、复现约束和课程要求对应说明。

耗时包含输入验证、范数准备、距离计算和输出已排序的 top-k；不包含 Python 启动、数据生成、参考结果校验。这里的 QPS 是批量查询数/批次耗时，并非在线服务 QPS。数据为模拟有界特征向量，检索任务真实，不能视为真实业务数据上的收益。

作者账号：davi0944。AI 辅助实现、实验分析与文档编写；未使用形式化求解器，测试不等同形式化证明。浮点近似相等距离存在排序敏感性，详见报告。

原始课程 PDF 不随仓库上传；文档中的提交邮箱和日期仅作为课程说明，不触发自动邮件发送。

