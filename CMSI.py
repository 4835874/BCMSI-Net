class CoordAttMeanMaxWithDiagonalAsymmetric(nn.Module):
    def __init__(self, channels, oup=None, groups=32, auxiliary_ratio=0.25):
        super(CoordAttMeanMaxWithDiagonalAsymmetric, self).__init__()
        oup = channels if oup is None else oup
        self.channels = channels
        self.oup = oup
        self.auxiliary_ratio = auxiliary_ratio
        mip = max(8, channels // groups)

        # ======================== Shared Components ========================
        self.channel_attention = CrossViewInteractionAttention(channels)
        self.relu = nn.ReLU(inplace=True)

        # 池化层
        self.pool_h_mean = nn.AdaptiveAvgPool2d((None, 1))  # 水平池化 (高度方向)
        self.pool_w_mean = nn.AdaptiveAvgPool2d((1, None))  # 垂直池化 (宽度方向)
        self.pool_h_max = nn.AdaptiveMaxPool2d((None, 1))
        self.pool_w_max = nn.AdaptiveMaxPool2d((1, None))
        self.pool_diag1_mean = DiagAvgPool2d()  # 对角线方向
        self.pool_diag2_mean = DiagAvgPool2d(anti_diag=True)
        self.pool_diag1_max = DiagMaxPool2d()
        self.pool_diag2_max = DiagMaxPool2d(anti_diag=True)

        # 特征交互层
        self.interact_conv = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.interact_bn = nn.BatchNorm2d(channels)

        # 权重生成器
        self.alpha_conv = nn.Conv2d(channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

        # 水平/垂直处理分支
        self.horver_conv1_mean = nn.Conv2d(channels, mip, kernel_size=1)
        self.horver_bn1_mean = nn.BatchNorm2d(mip)
        self.horver_conv2_mean = nn.Conv2d(mip, oup, kernel_size=1)

        self.horver_conv1_max = nn.Conv2d(channels, mip, kernel_size=1)
        self.horver_bn1_max = nn.BatchNorm2d(mip)
        self.horver_conv2_max = nn.Conv2d(mip, oup, kernel_size=1)

        # 对角线处理分支
        self.diag_conv1_mean = nn.Conv2d(channels, mip, kernel_size=1)
        self.diag_bn1_mean = nn.BatchNorm2d(mip)
        self.diag_conv2_mean = nn.Conv2d(mip, oup, kernel_size=1)

        self.diag_conv1_max = nn.Conv2d(channels, mip, kernel_size=1)
        self.diag_bn1_max = nn.BatchNorm2d(mip)
        self.diag_conv2_max = nn.Conv2d(mip, oup, kernel_size=1)

        # 融合层
        self.fusion_conv = nn.Conv2d(oup * 2, oup, kernel_size=1)
        self.fusion_bn = nn.BatchNorm2d(oup)