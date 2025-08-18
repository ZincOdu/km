import numpy as np

class KMAlg:

    def __init__(self):

        # 小数权值转整数的系数
        self.xfactor = 10000
        # 无穷大值
        self.inf = self.xfactor + 1

        # b的原始长度 即权值矩阵原始列数
        self.b_len_raw = 0
        
        # 整型的权值矩阵
        self.wei_mat = None

        # a的长度 即权值矩阵行数
        self.a_len = 0
        # b的长度 即权值矩阵列数
        self.b_len = 0

        # a的期望值 即a的顶标
        self.ex_a = None
        # b的期望值 即b的顶标
        self.ex_b = None
        # 记录每一轮匹配过的a
        self.vis_a = None
        # 记录每一轮匹配过的b
        self.vis_b = None
        # 记录每个b匹配到的a的idx 如果没有则为-1
        self.match_a_in_b = None
        # 记录每个b如果能被a匹配到最少还需多少期望值
        self.slack = None

    def _set_var(self, wei_mat: np.array):
        
        # 入参检查
        if len(wei_mat.shape) != 2:
            raise ValueError("权值矩阵必须是二维数组")

        wei_max_abs = np.max(np.abs(wei_mat))
        if wei_max_abs == 0:
            raise ValueError("权值矩阵必须有非零元素")

        # b的原始长度赋值
        a_len, b_len = wei_mat.shape
        self.b_len_raw = b_len

        # 权值矩阵赋值
        # 如果遇到b_len < a_len 补0 因为所有a一定需要匹配上一个b否则会死循环
        if b_len < a_len:
            self.wei_mat = np.concatenate((wei_mat, np.zeros((a_len, a_len - b_len))), axis=1)
        else:
            self.wei_mat = wei_mat
        # 权值矩阵归一化再乘以一个factor
        # 因为顶标运算使用加减法 故将权值矩阵转为整数以避免精度问题
        self.wei_mat = self.wei_mat / wei_max_abs * self.xfactor
        self.wei_mat = self.wei_mat.astype(int)

        # a的长度 b的长度赋值
        self.a_len, self.b_len = self.wei_mat.shape

        # 匹配上的结果赋初值
        self.match_a_in_b = np.full(self.b_len, -1, dtype=int)

        # a的期望值赋初值 每个a的初始期望值是与它有匹配关系的b的最大权值
        self.ex_a = np.max(self.wei_mat, axis=1)
        # b的期望值赋初值 每个b的初始期望值是0
        self.ex_b = np.zeros(self.b_len, dtype=int)


    # 迭代函数
    def _dfs(self, a):
        self.vis_a[a] = True

        for b in range(0, self.b_len):
            
            # 每一轮匹配 每个b只尝试匹配一次
            if self.vis_b[b]:
                continue
            
            gap = self.ex_a[a] + self.ex_b[b] - self.wei_mat[a,b]

            # 如果符合要求
            if gap == 0:
                self.vis_b[b] = True
                # 找到一个没有匹配的b 或者该b的a可以找到其他a
                if self.match_a_in_b[b] == -1 or self._dfs(self.match_a_in_b[b]):
                    self.match_a_in_b[b] = a
                    return True
            else:
                # slack 该b要得到一个a的匹配 还需多少期望值
                self.slack[b] = min(self.slack[b], gap)

        return False


    def run(self, wei_mat: np.array):
        
        # 参数初始化
        self._set_var(wei_mat)
        
        # 尝试为每一个a做匹配
        for i in range(0, self.a_len):
            # 因为要取最小值 初始化为无穷大
            self.slack = np.full(self.b_len, self.inf, dtype=int)

            # 为每个a解决匹配的方法是
            # 如果找不到就降低期望值 直到找到一个可以匹配的b
            while True:
                # 记录每轮匹配中a和b是否被尝试匹配过
                self.vis_a = np.zeros(self.a_len, dtype=bool)
                self.vis_b = np.zeros(self.b_len, dtype=bool)

                # 找到匹配退出
                if self._dfs(i):
                    break

                # 如果不能找到 a降期望值 b升期望值
                # 先计算要降或升的期望值
                d = self.inf
                for j in range(0, self.b_len):
                    if not self.vis_b[j]:
                        d = min(d, self.slack[j])

                # 所有访问过的a降低期望值
                for j in range(0, self.a_len):
                    if self.vis_a[j]:
                        self.ex_a[j] -= d
                
                for j in range(0, self.b_len):
                    # 所有访问过的b增加期望值 
                    if self.vis_b[j]:
                        self.ex_b[j] += d
                    # 没有访问过的b 降低a的期望值
                    else:
                        self.slack[j] -= d

        # 整理匹配结果 输出
        dct = {}
        for j in range(0, self.b_len_raw):
            idx_a = self.match_a_in_b[j]
            idx_b = j
            if self.match_a_in_b[j] != -1 and self.wei_mat[idx_a, idx_b] > 0:
                dct.update({int(idx_a): int(idx_b)})
        return dct


if __name__ == '__main__':

    km = KMAlg()

    wei = np.array([[0.1, 0.3, 0.3],
                    [0.2, 0.0, 0.0]])
    match_dct = km.run(wei)
    print(match_dct)

    wei = np.array([[0.1, 0.3],
                    [0.2, 0.6],
                    [0.5, 0.2]])
    match_dct = km.run(wei)
    print(match_dct)

    wei = np.array([[0.1, 0.3, 0.2],
                    [0.2, 0.6, 0.9],
                    [0.5, 0.2, 0.2]])
    match_dct = km.run(wei)
    print(match_dct)