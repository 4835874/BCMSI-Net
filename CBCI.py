# 跨视图双线性通道注意力模块
class CrossViewInteractionAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(CrossViewInteractionAttention, self).__init__()
        self.in_channels = in_channels
        self.reduction = reduction

        # 为交互权重设置可学习的参数
        self.alpha = nn.Parameter(torch.ones(1))  # 黄斑的加权系数
        self.beta = nn.Parameter(torch.ones(1))   # 视盘的加权系数

        # 创建双线性映射的矩阵，用于交叉视图加权
        self.bilinear_map = nn.Parameter(torch.randn(in_channels, in_channels))

        # 通道注意力中的压缩和扩展部分
        self.fc1 = nn.Linear(in_channels, in_channels // reduction)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2):
        b, c, h, w = x1.size()

        # 计算黄斑和视盘的全局池化特征
        avg_pool_1 = torch.mean(x1, dim=(2, 3), keepdim=True)  # 黄斑的全局平均池化
        avg_pool_2 = torch.mean(x2, dim=(2, 3), keepdim=True)  # 视盘的全局平均池化

        # 全局最大池化 - 分步执行
        max_pool_1 = torch.max(x1, dim=2, keepdim=True)[0]  # 先对H维度求最大值
        max_pool_1 = torch.max(max_pool_1, dim=3, keepdim=True)[0]  # 再对W维度求最大值
        max_pool_2 = torch.max(x2, dim=2, keepdim=True)[0]  # 先对H维度求最大值
        max_pool_2 = torch.max(max_pool_2, dim=3, keepdim=True)[0]  # 再对W维度求最大值

        avg_pool_1 = avg_pool_1.view(b, c)  # (B, C)
        avg_pool_2 = avg_pool_2.view(b, c)  # (B, C)

        max_pool_1 = max_pool_1.view(b, c)  # (B, C)
        max_pool_2 = max_pool_2.view(b, c)  # (B, C)

        # 通过双线性映射捕捉黄斑和视盘通道间的交互
        attention_avg_1 = torch.matmul(avg_pool_1, self.bilinear_map)  # 黄斑的通道加权
        attention_avg_2 = torch.matmul(avg_pool_2, self.bilinear_map)  # 视盘的通道加权

        attention_max_1 = torch.matmul(max_pool_1, self.bilinear_map)  # 黄斑的通道加权
        attention_max_2 = torch.matmul(max_pool_2, self.bilinear_map)  # 视盘的通道加权

        # 通过两个全连接层生成最终的通道注意力权重
        attention_avg_1 = self.fc2(self.relu(self.fc1(attention_avg_1)))
        attention_avg_2 = self.fc2(self.relu(self.fc1(attention_avg_2)))

        attention_max_1 = self.fc2(self.relu(self.fc1(attention_max_1)))
        attention_max_2 = self.fc2(self.relu(self.fc1(attention_max_2)))

        # 使用sigmoid激活来生成最终的通道注意力
        attention_1 = self.sigmoid(attention_avg_1 + attention_max_1).view(b, c, 1, 1)
        attention_2 = self.sigmoid(attention_avg_2 + attention_max_2).view(b, c, 1, 1)

        # 加权融合特征：自适应加权
        out1 = (x1 + self.alpha * x2) * attention_1  # 融合后的黄斑特征
        out2 = (x2 + self.beta * x1) * attention_2  # 融合后的视盘特征

        return out1, out2