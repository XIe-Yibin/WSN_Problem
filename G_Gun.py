import numpy as np
import matplotlib.pyplot as plt

class G_Fun():
    def __init__(self, L:set[int], L_U:set[int], L_P:set[int], L_V:set[int],
                 coeff_kappa_U, coeff_r_P, coeff_r_V, q_dict):
        self.L = L
        self.L_U = L_U
        self.L_P = L_P
        self.L_V = L_V
        self.coeff_kappa_U = coeff_kappa_U
        self.coeff_r_P = coeff_r_P
        self.coeff_r_V = coeff_r_V

        self.q_dict = q_dict
        self.B_dict = {}
        self.b_dict = {}
        self.calcu_B_b()

    # 定义f_ij的函数
    def f_ij(self, ij, q_ij):
        if ij in self.L_U: # U类型链路公式
            kappa_U2, kappa_U1, kappa_U0 = self.coeff_kappa_U[ij]
            return kappa_U2 * (q_ij)**2 + kappa_U1 * q_ij + kappa_U0
        if ij in self.L_P: # P类型链路公式
            r_P = self.coeff_r_P[ij]
            return r_P * (q_ij)**2
        if ij in self.L_V: # V类型链路公式
            r_V = self.coeff_r_V[ij]
            return r_V * (q_ij)**2
        
    # 线性化f_ij的函数
    def calcu_B_b(self):
        for ij in self.L:
            q_ij = self.q_dict[ij]
            if q_ij != 0:
                self.B_dict[ij] = (self.f_ij(ij, q_ij)-self.f_ij(ij, 0))/q_ij
            else:
                self.B_dict[ij] = (self.f_ij(ij, 1000)-self.f_ij(ij, 0))/1000 # 对于q=0的情况，用q=1000代替
            self.b_dict[ij] = self.f_ij(ij, 0)

    # 线性化f_ij的函数
    def linf_ij(self, ij, q_ij):
        B_ij = self.B_dict[ij]
        b_ij = self.b_dict[ij]
        return B_ij * q_ij + b_ij

    # 绘制f_ij和线性化f_ij的函数，分为多个子图
    def plot_f_and_linf(self, q_values, nrow=3, ncol=5):
        # 创建一个子图，6行7列的布局
        fig, axes = plt.subplots(nrow, ncol, figsize=(20, 10))  # 创建多个子图
        axes:list[plt.Axes] = axes.flatten()  # 展平axes数组，方便迭代
        
        # 绘制泵的子图
        for ij in self.L_U:
            f_values = np.array([self.f_ij(ij, q_ij) for q_ij in q_values])
            linf_values = np.array([self.linf_ij(ij, q_t) for q_t in q_values])
            ax = axes[ij]
            ax.plot(q_values, f_values, label=f'Pump Link {ij} - Nonlinear', linestyle='-', color='r')  # 红色，泵
            ax.plot(q_values, linf_values, label=f'Pump Link {ij} - Linearized', linestyle='--', color='r')  # 红色点线，泵
            ax.set_title(f'Pump Link {ij}')
            ax.set_xlabel('Flow ($q$)')
            ax.set_ylabel('$f_{ij}$')
            ax.grid(True)
            ax.legend(loc='upper left')

        # 绘制管道的子图
        for ij in self.L_P:
            f_values = np.array([self.f_ij(ij, q_ij) for q_ij in q_values])
            linf_values = np.array([self.linf_ij(ij, q_t) for q_t in q_values])
            ax = axes[ij]
            ax.plot(q_values, f_values, label=f'Pipe Link {ij} - Nonlinear', linestyle='-', color='b')  # 蓝色，管道
            ax.plot(q_values, linf_values, label=f'Pipe Link {ij} - Linearized', linestyle='--', color='b')  # 蓝色虚线，管道
            ax.set_title(f'Pipe Link {ij}')
            ax.set_xlabel('Flow ($q$)')
            ax.set_ylabel('$f_{ij}$')
            ax.grid(True)
            ax.legend(loc='upper left')
 
        # 绘制阀门的子图
        for ij in self.L_V:
            f_values = np.array([self.f_ij(ij, q_ij) for q_ij in q_values])
            linf_values = np.array([self.linf_ij(ij, q_t) for q_t in q_values])
            ax = axes[ij]
            ax.plot(q_values, f_values, label=f'Valve Link {ij} - Nonlinear', linestyle='-', color='g')  # 绿色，阀门
            ax.plot(q_values, linf_values, label=f'Valve Link {ij} - Linearized', linestyle='--', color='g')  # 绿色虚线，阀门
            ax.set_title(f'Valve Link {ij}')
            ax.set_xlabel('Flow ($q$)')
            ax.set_ylabel('$f_{ij}$')
            ax.grid(True)
            ax.legend(loc='upper left')

        # 调整子图布局，避免重叠
        plt.tight_layout()
        plt.show()

   
if __name__ == '__main__':
    # 边集合
    L = list(range(8))      # {0,1,2,...,7}
    L_U = [0,1,2]           # Pump集合
    L_P = [3,4]             # Pipe集合
    L_V = [5,6,7]           # Valve集合

    # 水泵特性曲线 y = -g(x)  #! 注意这里刻画的是负泵特性曲线 y = -f(x)
    coeff_kappa_U = {ij: (7e-07, 6e-07, -60) for ij in L_U} 
    # 管道特性曲线 y = phi(x)
    coeff_r_P = {ij: 3e-8 for ij in L_P}
    # 阀门特性曲线 y = 0
    coeff_r_V = {ij: 0.00 for ij in L_V}

    # 绘制f_ij和线性化f_ij的函数，分为多个子图
    q_nominal_dict = {ij: 3000 for ij in L} # 流量基准值
    g_function = G_Fun(L, L_U, L_P, L_V, coeff_kappa_U, coeff_r_P, coeff_r_V, q_nominal_dict) # 初始化G_Fun类
    q_values = np.linspace(0, 6500, 100) # 设置流量变化范围
    g_function.plot_f_and_linf(q_values,2,4) # 调用绘图函数


