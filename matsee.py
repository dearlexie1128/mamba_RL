from scipy import io
import numpy as np

# 加载.mat文件
mat_data = io.loadmat('ssmodel_vv_discont.mat')

# 1. 查看文件中所有变量名（keys）
print("文件中的变量名：")
for key in mat_data.keys():
    # 过滤掉mat文件自带的元数据（如__header__、__version__、__globals__）
    if not key.startswith('__'):
        print(f"- {key}")

# 2. 查看每个变量的维度和类型
print("\n各变量的详细信息：")
for key in mat_data.keys():
    if not key.startswith('__'):
        var = mat_data[key]
        print(f"\n变量 {key}：")
        print(f"  类型：{type(var)}")
        print(f"  维度：{var.shape}")
        print(f"  数据类型：{var.dtype}")
        # 可选：打印前几个元素（避免数据量过大）
        print(f"  前5个元素：{var.flatten()[:5]}")