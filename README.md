# WSN_Problem

Reproduction code for the water supply network (WSN) scheduling experiments.

## Run

```
E:\anaconda3\envs\gurobi10_11\python.exe run.py
```

## Files

- `run.py`: entry point
- `run_benchmark_experiments.py`: Benders decomposition benchmark (classic / multicut / accelerated)
- `data/*.csv`: sample demand data

## Dependencies

Python 3.11, gurobipy 10.0.1, numpy 1.26, pandas, matplotlib, openpyxl.
