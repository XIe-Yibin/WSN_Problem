# WSN_Problem

Water Supply Network（供水管网）两阶段随机调度的 Benders 分解求解代码。

网络模型取自 WSN_tank 拓扑（前 10 个节点）：1 个水库、6 个汇流节点、4 个水箱；
15 条管段由 6 台水泵（U）、5 条管道（P）和 4 个阀门（V）组成。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `WSN_Problem.ipynb` | 问题定义：网络参数、需求参数、成本系数，以及基类 `WSN_Problem`（含 LaTeX 表格输出） |
| `WSN_BB_prime_solver.ipynb` | Benders 分解主程序：主问题 + 子问题 + `WSN_BB` 迭代框架（确定性需求，`problem_category="DP"`） |
| `WSN_BB_dual_solver.ipynb` | 对偶子问题版本：子问题取对偶、主问题用 lazy callback 动态加割（`problem_category="Dual"`） |
| `WSN_BB_dual_Parameter.ipynb` | 参数敏感性实验：切换成本系数 `f_M`、缺水惩罚系数 `c_3` 对结果的影响，以及有效割（feasibility cut）对比 |
| `network_plot.ipynb` | 网络拓扑绘图与线性化误差收敛曲线、误差统计表 |
| `G_Gun.py` | 分段二次费用函数的线性化（`B`、`b` 系数计算） |
| `display.py` | 矩阵打印与结果展示工具 |

## 模型要点

- 两阶段随机规划：第一阶段决策（水箱初始水位、管段开关状态、水库取水量等）
  在需求不确定下先定，第二阶段（流量 `q`、水头 `h`、缺水量 `zeta`）按实现的需求再优化。
- 需求场景由均值 `mu` 与偏差 `eta` 构成区间 `[d_min, d_max]`，调度周期 `T = 12`。
- 目标函数包含：水库取水成本 `f_R`、水箱蓄水成本 `f_T`、水泵切换成本 `f_M`、
  水泵能耗 `c_1`、节点损耗 `c_2`、缺水惩罚 `c_3`。
- 水泵/管道的二次费用通过割平面线性化，随参考流量 `q_reference` 迭代更新。

## 运行环境

```text
Python 3.x
numpy, pandas
matplotlib, networkx
gurobipy（需要有 Gurobi 许可证）
tqdm
```

## 运行顺序

1. `WSN_Problem.ipynb` —— 定义网络与问题参数（其他 notebook 通过 `%run WSN_Problem.ipynb` 引用）。
2. `WSN_BB_prime_solver.ipynb` 或 `WSN_BB_dual_solver.ipynb` —— 运行 Benders 分解求解。
3. `WSN_BB_dual_Parameter.ipynb` —— 参数敏感性分析。
4. `network_plot.ipynb` —— 绘制拓扑图与收敛曲线。

## 运行前需要自行补充的文件

本仓库只包含源码（notebook 与 `.py`），**不包含**运行所需的数据文件和生成脚本，需要使用者自行补齐后才能跑通：

| 需补充 | 用途 | 代码中的引用 |
| --- | --- | --- |
| `WSN.xlsx` | 网络关联矩阵 `G`（节点 × 管段） | `WSN_Problem.ipynb`：`pd.read_excel("WSN.xlsx", header=0, index_col=0)` |
| `demand_Generator.py` | 需求场景生成函数 `demand_Gen(T, N, num_N, N_T, num_T)`，返回形状 `(days, num_N, T)` 的需水量数组 | `WSN_Problem.ipynb`：`from demand_Generator import demand_Gen` |
| `instance/WSN.png` | 拓扑示意图，仅用于 notebook 中的 Markdown 显示 | `WSN_Problem.ipynb`：`<img src="./instance/WSN.png">` |
| `results/` 目录 | 输出目录，`demand_Generator.py` 与各 solver 会写入 `.npz` / `.csv` / 图件 | `np.savez('results/...')`、`to_excel("./results/...")` |

补充方式（把文件放到仓库根目录）：

```text
WSN_Problem/
├── WSN.xlsx                 ← 自行补充
├── demand_Generator.py      ← 自行补充
├── instance/
│   └── WSN.png              ← 自行补充
├── results/                 ← 自行创建（空目录即可）
└── ... 其余本仓库已含文件
```

说明：

- `demand_Generator.py` 会用 `np.random.seed(1)` 生成 360 天的需求场景，并把 `mu`、`eta` 写入 `results/mu_eta_T{T}.xlsx`；缺失该文件时 `WSN_Problem.ipynb` 无法执行。
- `results/` 已在 `.gitignore` 中忽略，因此不会入库，需本地自行创建。
- 若表格文件名或路径不同，请相应修改 notebook 中的 `file_path`。
