# =====================================================================================
# File / 文件: semantic_yolo.py
# EN: Purpose of this file: the network parts taken from the two reference papers.
#       CFA, CoordAtt, PBottleneck: from Wan et al., Sci Rep 2024 (polyp detection, semantic-feature YOLOv5).
#         CFA follows the text exactly. P-BottleNeck's exact layout is shown only in a figure of the paper,
#         so PBottleneck is our reading of its text.
#       ListenHead: from Kalahasty et al., Sensors 2025 ("You Only Listen Once"): Conv1D with 64 filters and
#         layer norm, 4 transformer blocks (8 heads, size 128, feed-forward 256, dropout 0.1), global average
#         pooling, dense 64. Image locations replace the time steps of the original audio model.
#       enhance_detection_model: adds these parts to a YOLOv5 detector; YoloBackboneClassifier: uses a YOLOv5
#         backbone to grade UC images.
# 中文：本文件的作用：取自两篇参考论文的网络部件。
#       CFA、CoordAtt、PBottleneck：来自 Wan 等，Sci Rep 2024（息肉检测，语义特征增强的 YOLOv5）。
#         CFA 完全依照论文文字实现。P-BottleNeck 的确切结构只在论文的图中给出，因此 PBottleneck 是我们根据文字所作的理解。
#       ListenHead：来自 Kalahasty 等，Sensors 2025（"You Only Listen Once"）：64 个滤波器的一维卷积加层归一化、
#         4 个 Transformer 模块（8 个注意力头、维度 128、前馈 256、dropout 0.1）、全局平均池化、64 单元全连接层。
#         这里用图像位置代替原音频模型的时间步。
#       enhance_detection_model：把这些部件加入 YOLOv5 检测器；YoloBackboneClassifier：用 YOLOv5 主干对 UC 图像分级。
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: PyTorch and the building blocks of the Ultralytics YOLO package.
# 中文：PyTorch 以及 Ultralytics YOLO 软件包的基础模块。
import torch
from torch import nn
from ultralytics.nn.modules import C3, SPPF, Conv


# --- Block: context feature augmentation / 代码块：上下文特征增强 ---
# EN: Four parallel branches of 3x3 dilated convolutions see different amounts of surrounding tissue;
#     each branch is reduced by a 1x1 convolution, then all are joined and fused by another 1x1 convolution.
# 中文：四个并行的 3×3 空洞卷积分支看到不同范围的周围组织；每个分支用 1×1 卷积压缩通道，然后拼接并用另一个 1×1 卷积融合。
class CFA(nn.Module):
    def __init__(self, c):
        super().__init__()
        r = c // 4
        self.b1 = nn.Sequential(Conv(c, c, 3, d=1), Conv(c, r, 1))
        self.b2 = nn.Sequential(Conv(c, c, 3, d=2), Conv(c, r, 1))
        self.b3 = nn.Sequential(Conv(c, c, 3, d=2), Conv(c, c, 3, d=4), Conv(c, r, 1))
        self.b4 = nn.Sequential(Conv(c, c, 3, d=3), Conv(c, c, 3, d=6), Conv(c, r, 1))
        self.fuse = Conv(4 * r, c, 1)

    def forward(self, x):
        return self.fuse(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], 1))


# --- Block: coordinate attention / 代码块：坐标注意力 ---
# EN: Pools along height and width separately, so the attention knows where in the image a feature lies
#     (Hou et al., 2021). The paper does not give the reduction ratio; 16 is our choice.
# 中文：分别沿高度和宽度池化，使注意力知道特征位于图像何处（Hou 等，2021）。论文没有给出压缩比；16 是我们的选择。
class CoordAtt(nn.Module):
    def __init__(self, c, reduction=16):
        super().__init__()
        mid = max(8, c // reduction)
        self.shared = nn.Sequential(nn.Conv2d(c, mid, 1), nn.BatchNorm2d(mid), nn.Hardswish())
        self.to_h = nn.Conv2d(mid, c, 1)
        self.to_w = nn.Conv2d(mid, c, 1)

    def forward(self, x):
        h, w = x.shape[2:]
        pooled_h = x.mean(3, keepdim=True)
        pooled_w = x.mean(2, keepdim=True).permute(0, 1, 3, 2)
        y_h, y_w = torch.split(self.shared(torch.cat([pooled_h, pooled_w], 2)), [h, w], 2)
        return x * self.to_h(y_h).sigmoid() * self.to_w(y_w.permute(0, 1, 3, 2)).sigmoid()


# --- Block: P-BottleNeck / 代码块：P-BottleNeck ---
# EN: The paper's text: two convolutions in parallel with an extra shortcut, then a 3x3 convolution with a
#     selectable residual link. Used to replace the Bottleneck inside C3 blocks, which gives the P-C3 module.
# 中文：论文文字：两个并行卷积加一条额外捷径，然后是带可选残差连接的 3×3 卷积。用来替换 C3 模块内部的 Bottleneck，即 P-C3 模块。
class PBottleneck(nn.Module):
    def __init__(self, c, shortcut=True):
        super().__init__()
        self.a = Conv(c, c, 1)
        self.b = Conv(c, c, 3)
        self.out = Conv(c, c, 3)
        self.shortcut = shortcut

    def forward(self, x):
        y = self.out(self.a(x) + self.b(x) + x)
        return x + y if self.shortcut else y


# --- Block: adding the parts to a YOLO detector / 代码块：把部件加入 YOLO 检测器 ---
# EN: CFA and coordinate attention go after the last backbone layer (SPPF), before the PAN neck, as in the paper.
#     Replacing a layer must keep the bookkeeping attributes that the YOLO forward loop reads.
# 中文：与论文一样，CFA 和坐标注意力放在主干最后一层（SPPF）之后、PAN 颈部之前。
#     替换层时必须保留 YOLO 前向循环要读取的记录属性。
class SemanticBlock(nn.Module):
    def __init__(self, inner, c, use_cfa, use_ca):
        super().__init__()
        self.inner = inner
        self.cfa = CFA(c) if use_cfa else nn.Identity()
        self.ca = CoordAtt(c) if use_ca else nn.Identity()
        for key in ["f", "i", "type", "np"]:
            setattr(self, key, getattr(inner, key))

    def forward(self, x):
        return self.ca(self.cfa(self.inner(x)))


def enhance_detection_model(model, variant):
    layers = model.model
    idx = next(i for i, layer in enumerate(layers) if isinstance(layer, SPPF))
    channels = layers[idx].cv2.conv.out_channels
    if "cfa" in variant or "ca" in variant:
        layers[idx] = SemanticBlock(layers[idx], channels, "cfa" in variant, "ca" in variant.replace("cfa", ""))
    if "pc3" in variant:
        for module in model.modules():
            if isinstance(module, C3):
                module.m = nn.Sequential(*[PBottleneck(module.cv1.conv.out_channels) for _ in module.m])
    return model


# --- Block: the head inspired by the bowel-sound paper / 代码块：受肠鸣音论文启发的网络头 ---
# EN: The audio model reads a sequence of time steps. Here the sequence is the grid of image locations of
#     the YOLO feature map, and a learned position embedding (our addition) tells locations apart.
# 中文：音频模型读取时间步序列。这里的序列是 YOLO 特征图上的图像位置网格，并用学习得到的位置嵌入（我们新增的）区分不同位置。
class ListenHead(nn.Module):
    def __init__(self, c, n_classes, tokens=49):
        super().__init__()
        self.conv = nn.Conv1d(c, 64, 3, padding=1)
        self.norm = nn.LayerNorm(64)
        self.proj = nn.Linear(64, 128)
        self.pos = nn.Parameter(torch.zeros(1, tokens, 128))
        block = nn.TransformerEncoderLayer(128, 8, 256, 0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(block, 4)
        self.out = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x):
        t = self.norm(self.conv(x.flatten(2)).relu().transpose(1, 2))
        t = self.proj(t) + self.pos[:, :t.size(1)]
        return self.out(self.encoder(t).mean(1))


# --- Block: YOLOv5 backbone as a UC grader / 代码块：用 YOLOv5 主干做 UC 分级 ---
# EN: HyperKvasir has image-level grades and no lesion boxes, so the most direct use of YOLO is its backbone
#     with a grading head; the optional parts from the two papers can be switched on.
# 中文：HyperKvasir 只有图像级等级，没有病灶框，因此使用 YOLO 最直接的方式是其主干加一个分级头；两篇论文的可选部件可以打开。
class YoloBackboneClassifier(nn.Module):
    def __init__(self, detection_model, n_classes, semantic=False, listen=False):
        super().__init__()
        layers = list(detection_model.model)
        end = next(i for i, layer in enumerate(layers) if isinstance(layer, SPPF))
        self.backbone = nn.Sequential(*layers[:end + 1])
        c = layers[end].cv2.conv.out_channels
        self.enhance = nn.Sequential(CFA(c), CoordAtt(c)) if semantic else nn.Identity()
        plain = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.1), nn.Linear(c, n_classes))
        self.head = ListenHead(c, n_classes) if listen else plain
        for p in self.backbone.parameters():
            p.requires_grad = True

    def parts(self):
        return list(self.backbone.parameters()), list(self.enhance.parameters()) + list(self.head.parameters())

    def forward(self, x):
        return self.head(self.enhance(self.backbone(x)))
