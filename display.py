def printM(matrix, name="Matrix",precision=3):
    """打印矩阵，保留小数"""
    rows, cols = matrix.shape
    # 计算每列宽度（依据格式化后字符串长度）
    formatted = [[f"{item:.{precision}f}" for item in row] for row in matrix]
    col_widths = [max(len(formatted[r][c]) for r in range(rows)) for c in range(cols)]
    
    print(name+":")
    for row in formatted:
        row_str = "[ " + ", ".join(f"{val:>{col_widths[i]}}" for i, val in enumerate(row)) + " ]"
        print(row_str)

def show_results(WSN, obj_value_master, x_sol, y_sol):
    print(f"调度周期: {WSN.T}")
    print(f"目标函数值: {obj_value_master:.2f}")
    print(f"迭代次数: {WSN.iter}")
    print("总需求:", WSN.mu.sum(axis=0))
    if x_sol is not None:
        print("第一阶段决策变量:")
        for var_name, var_value in y_sol.items():
                printM(var_value, var_name)
        print("第二阶段决策变量:")
        for var_name, var_value in x_sol.items():
            if var_name in ['q', 'h', 'zeta']:
                printM(var_value, var_name)
    else:
        print("\nThe algorithm did not find the optimal solution. Please try a different initial feasible guess for y_init!")
