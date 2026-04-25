import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# 可选：用于计算FLOPs和参数量
try:
    from thop import profile
except ImportError:
    print("thop not installed, skip profiling.")
    profile = None

from scipy.io import loadmat
import h5py
import spectral
from scipy.ndimage import uniform_filter, sobel, gaussian_filter
import warnings
warnings.filterwarnings('ignore')

# 新增：用于t-SNE
try:
    from sklearn.manifold import TSNE
except ImportError:
    print("sklearn not installed, t-SNE will be skipped.")
    TSNE = None

# ----------------------------- 数据加载函数（不变） -----------------------------
def load_image(data_path):
    """加载高光谱图像，返回 (H,W,B) float32，并进行min-max归一化到[0,1]"""
    if data_path.endswith('.hdr'):
        img = spectral.open_image(data_path)
        data = np.array(img.load(), dtype=np.float32)
    elif data_path.endswith('.mat'):
        try:
            mat = loadmat(data_path)
            for key in mat.keys():
                if not key.startswith('__'):
                    data = mat[key]
                    if data.ndim == 3:
                        # 自动判断维度顺序
                        h, w, b = data.shape
                        if h > w and h > b:
                            data = np.transpose(data, (1, 2, 0))
                        elif w > h and w > b:
                            data = np.transpose(data, (0, 2, 1))
                    break
        except NotImplementedError:
            with h5py.File(data_path, 'r') as f:
                keys = [k for k in f.keys() if not k.startswith('#')]
                key = keys[0]
                data = np.array(f[key])
                if data.ndim == 3:
                    if data.shape[0] < data.shape[2]:
                        data = np.transpose(data, (1, 2, 0))
                    elif data.shape[2] < data.shape[0]:
                        data = np.transpose(data, (1, 0, 2))
    else:
        if os.path.exists(data_path + '.hdr'):
            return load_image(data_path + '.hdr')
        elif os.path.exists(data_path + '.mat'):
            return load_image(data_path + '.mat')
        else:
            raise FileNotFoundError(f'找不到图像文件: {data_path}')

    data = np.nan_to_num(data).astype(np.float32)
    min_val = data.min()
    max_val = data.max()
    if max_val - min_val > 1e-8:
        data = (data - min_val) / (max_val - min_val)
    else:
        data = np.zeros_like(data)
    return data

def load_label(label_path):
    """加载标签图，返回 (H,W) int32，背景0，类别从1开始"""
    if label_path.endswith('.hdr'):
        img = spectral.open_image(label_path)
        gt = np.array(img.load(), dtype=np.int32)
        return gt.squeeze()
    elif label_path.endswith('.mat'):
        try:
            mat = loadmat(label_path)
            for key in mat.keys():
                if not key.startswith('__') and ('gt' in key.lower() or 'GT' in key):
                    gt = mat[key]
                    return gt.astype(np.int32).squeeze()
        except NotImplementedError:
            pass
        with h5py.File(label_path, 'r') as f:
            keys = [k for k in f.keys() if not k.startswith('#') and ('gt' in k.lower() or 'GT' in k)]
            if not keys:
                keys = [k for k in f.keys() if not k.startswith('#')]
            key = keys[0]
            gt = np.array(f[key])
            if gt.ndim == 2:
                gt = gt.T
            elif gt.ndim == 3:
                gt = gt.squeeze()
                if gt.ndim == 2:
                    gt = gt.T
            return gt.astype(np.int32)
    else:
        if os.path.exists(label_path + '.mat'):
            return load_label(label_path + '.mat')
        elif os.path.exists(label_path + '.hdr'):
            return load_label(label_path + '.hdr')
        else:
            raise FileNotFoundError(f'找不到标签文件: {label_path}')

# ----------------------------- 特征计算函数（不变） -----------------------------
def normalize_map(arr):
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    minv, maxv = arr.min(), arr.max()
    if maxv - minv < 1e-8:
        return np.zeros_like(arr)
    return (arr - minv) / (maxv - minv)

def gradient_magnitude(map2d):
    gx = sobel(map2d, axis=0, mode='reflect')
    gy = sobel(map2d, axis=1, mode='reflect')
    mag = np.hypot(gx, gy)
    return normalize_map(mag)

def local_spectral_variance_vectorized(data, win=3):
    mean_x = uniform_filter(data, size=win, mode='reflect')
    mean_x2 = uniform_filter(data**2, size=win, mode='reflect')
    var_per_band = mean_x2 - mean_x**2
    var_map = np.mean(var_per_band, axis=-1)
    return var_map

def spectral_angle_map_vectorized(data, win=3):
    mean_data = uniform_filter(data, size=win, mode='reflect')
    dot = np.einsum('ijk,ijk->ij', data, mean_data)
    norm_data = np.linalg.norm(data, axis=-1)
    norm_mean = np.linalg.norm(mean_data, axis=-1)
    mask = (norm_data > 0) & (norm_mean > 0)
    cos = np.zeros_like(dot)
    cos[mask] = dot[mask] / (norm_data[mask] * norm_mean[mask])
    cos = np.clip(cos, -1, 1)
    return 1 - cos

def absorption_depth_vectorized(data, center_band=None, shoulder=5):
    H, W, B = data.shape
    if center_band is None:
        center_band = B // 2
    l = max(0, center_band - shoulder)
    r = min(B-1, center_band + shoulder)
    left_mean = np.mean(data[..., l:center_band], axis=-1) if l < center_band else data[..., center_band]
    right_mean = np.mean(data[..., center_band+1:r+1], axis=-1) if center_band < r else data[..., center_band]
    shoulder_mean = (left_mean + right_mean) / 2
    center_val = data[..., center_band]
    depth = (shoulder_mean - center_val) / (shoulder_mean + 1e-12)
    return np.clip(depth, 0, 1)

def compute_features(img, chunk_size=256):
    """
    计算复杂度图cpx (H,W,4) 和梯度图grad (H,W,1)
    采用分块策略避免内存溢出
    chunk_size: 每个分块的尺寸（正方形）
    """
    H, W, B = img.shape

    # 将图像填充至 chunk_size 的倍数，便于均匀分块
    pad_h = (chunk_size - H % chunk_size) % chunk_size
    pad_w = (chunk_size - W % chunk_size) % chunk_size
    if pad_h > 0 or pad_w > 0:
        img_pad = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
    else:
        img_pad = img
    Hp, Wp = img_pad.shape[:2]

    # 初始化输出数组（在CPU内存中）
    cpx = np.zeros((Hp, Wp, 4), dtype=np.float32)
    grad = np.zeros((Hp, Wp, 1), dtype=np.float32)

    # 分块处理
    for i in range(0, Hp, chunk_size):
        i_end = min(i + chunk_size, Hp)
        for j in range(0, Wp, chunk_size):
            j_end = min(j + chunk_size, Wp)

            # 提取当前块
            img_chunk = img_pad[i:i_end, j:j_end, :]

            # --- 计算该块的复杂度特征 ---
            data_min = img_chunk.min(axis=-1, keepdims=True)
            p = img_chunk - data_min
            p_sum = p.sum(axis=-1, keepdims=True)
            p_sum[p_sum == 0] = 1
            p = p / p_sum
            entropy = -np.sum(p * np.log2(p + 1e-12), axis=-1)
            entropy_norm = normalize_map(entropy)

            variance = local_spectral_variance_vectorized(img_chunk, win=3)
            variance_norm = normalize_map(variance)

            sam = spectral_angle_map_vectorized(img_chunk, win=3)
            sam_norm = normalize_map(sam)

            depth = absorption_depth_vectorized(img_chunk)
            depth_norm = normalize_map(depth)

            cpx_chunk = np.stack([entropy_norm, variance_norm, sam_norm, depth_norm], axis=-1)

            # --- 计算该块的梯度图 ---
            grad_maps_chunk = []
            for k in range(4):
                grad_maps_chunk.append(gradient_magnitude(cpx_chunk[:, :, k]))
            grad_chunk = np.max(grad_maps_chunk, axis=0)
            grad_chunk = grad_chunk[..., np.newaxis]

            # 存入输出数组
            cpx[i:i_end, j:j_end, :] = cpx_chunk
            grad[i:i_end, j:j_end, :] = grad_chunk

    # 裁剪回原始尺寸
    if pad_h > 0 or pad_w > 0:
        cpx = cpx[:H, :W, :]
        grad = grad[:H, :W, :]

    return cpx, grad

# ----------------------------- 硬边界标签生成（不变） -----------------------------
def generate_hard_boundary(gt_original):
    H, W = gt_original.shape
    boundary = np.zeros((H, W), dtype=np.uint8)
    padded = np.pad(gt_original, 1, mode='constant', constant_values=0)
    for i in range(H):
        for j in range(W):
            if gt_original[i,j] == 0:
                continue
            patch = padded[i:i+3, j:j+3]
            center = gt_original[i,j]
            if np.any((patch != center) & (patch > 0)):
                boundary[i,j] = 1
    return boundary

def smooth_boundary(boundary_np, sigma=1.0):
    boundary_float = boundary_np.astype(np.float32)
    smoothed = gaussian_filter(boundary_float, sigma=sigma, mode='reflect')
    smoothed = np.clip(smoothed, 0, 1)
    return smoothed

# ----------------------------- 数据集类（修正标签映射） -----------------------------
class M3PDataset(Dataset):
    def __init__(self, img, gt_original, gt_mapped, cpx, grad, samples, patch_size=64, augment=False, noise_std=0.0):
        H, W, B = img.shape
        assert gt_original.shape == (H, W)
        assert gt_mapped.shape == (H, W)
        assert cpx.shape[:2] == (H, W)
        assert grad.shape[:2] == (H, W)
        for (x, y) in samples:
            assert 0 <= x < H and 0 <= y < W

        self.img = img
        self.gt_original = gt_original   # 原始标签（用于边界生成）
        self.gt_mapped = gt_mapped       # 映射后标签（0~n_classes-1，用于分类损失）
        self.cpx = cpx
        self.grad = grad
        self.samples = samples
        self.patch_size = patch_size
        self.augment = augment
        self.noise_std = noise_std

        print(f"数据集初始化完成，共 {len(samples)} 个样本，图像尺寸 {H}x{W}，波段数 {B}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        half = self.patch_size // 2
        H, W, B = self.img.shape

        x_start = max(0, x - half)
        x_end = min(H, x + half + (self.patch_size % 2))
        y_start = max(0, y - half)
        y_end = min(W, y + half + (self.patch_size % 2))

        if x_end <= x_start or y_end <= y_start:
            raise RuntimeError(f"无效窗口 at ({x},{y})")

        h_actual = x_end - x_start
        w_actual = y_end - y_start

        img_patch = np.zeros((self.patch_size, self.patch_size, B), dtype=np.float32)
        gt_orig_patch = np.zeros((self.patch_size, self.patch_size), dtype=np.int64)
        gt_map_patch = np.zeros((self.patch_size, self.patch_size), dtype=np.int64)
        cpx_patch = np.zeros((self.patch_size, self.patch_size, 4), dtype=np.float32)
        grad_patch = np.zeros((self.patch_size, self.patch_size, 1), dtype=np.float32)

        x_offset = (self.patch_size - h_actual) // 2
        y_offset = (self.patch_size - w_actual) // 2

        img_patch[x_offset:x_offset + h_actual, y_offset:y_offset + w_actual] = self.img[x_start:x_end, y_start:y_end]
        gt_orig_patch[x_offset:x_offset + h_actual, y_offset:y_offset + w_actual] = self.gt_original[x_start:x_end, y_start:y_end]
        gt_map_patch[x_offset:x_offset + h_actual, y_offset:y_offset + w_actual] = self.gt_mapped[x_start:x_end, y_start:y_end]
        cpx_patch[x_offset:x_offset + h_actual, y_offset:y_offset + w_actual] = self.cpx[x_start:x_end, y_start:y_end]
        grad_patch[x_offset:x_offset + h_actual, y_offset:y_offset + w_actual] = self.grad[x_start:x_end, y_start:y_end]

        # 数据增强（默认关闭）
        img_patch = np.ascontiguousarray(img_patch)
        gt_orig_patch = np.ascontiguousarray(gt_orig_patch)
        gt_map_patch = np.ascontiguousarray(gt_map_patch)
        cpx_patch = np.ascontiguousarray(cpx_patch)
        grad_patch = np.ascontiguousarray(grad_patch)

        img_t = torch.from_numpy(img_patch).permute(2, 0, 1).float()
        gt_orig_t = torch.from_numpy(gt_orig_patch).long()
        gt_map_t = torch.from_numpy(gt_map_patch).long()
        cpx_t = torch.from_numpy(cpx_patch).permute(2, 0, 1).float()
        grad_t = torch.from_numpy(grad_patch).permute(2, 0, 1).float()
        return {'img': img_t, 'gt_orig': gt_orig_t, 'gt_map': gt_map_t,
                'cpx': cpx_t, 'grad': grad_t}

# ----------------------------- 深度可分离卷积块（不变） -----------------------------
class DSConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch),
            nn.Conv2d(in_ch, out_ch, 1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch),
            nn.Conv2d(out_ch, out_ch, 1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

# ----------------------------- 通道注意力模块（SE）（不变） -----------------------------
class SEModule(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.fc(x)

# ----------------------------- 共享编码器（不变） -----------------------------
class SharedEncoder(nn.Module):
    def __init__(self, in_ch, base_ch=32):
        super().__init__()
        self.enc1 = DSConvBlock(in_ch, base_ch)
        self.se1 = SEModule(base_ch, reduction=4)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DSConvBlock(base_ch, base_ch * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DSConvBlock(base_ch * 2, base_ch * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 4, 3, padding=1, groups=base_ch * 4),
            nn.Conv2d(base_ch * 4, base_ch * 8, 1),
            nn.BatchNorm2d(base_ch * 8),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.3)
        )
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = DSConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = DSConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = DSConvBlock(base_ch * 2, base_ch)
        self.final_conv = nn.Conv2d(base_ch, 128, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e1 = self.se1(e1) + e1
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        b = self.bottleneck(p3)

        d3 = self.up3(b)
        if d3.shape[2:] != e3.shape[2:]:
            d3 = F.interpolate(d3, size=e3.shape[2:], mode='bilinear', align_corners=False)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        if d2.shape[2:] != e2.shape[2:]:
            d2 = F.interpolate(d2, size=e2.shape[2:], mode='bilinear', align_corners=False)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        if d1.shape[2:] != e1.shape[2:]:
            d1 = F.interpolate(d1, size=e1.shape[2:], mode='bilinear', align_corners=False)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        out = self.final_conv(d1)
        return out

# ----------------------------- M3P-Net主模型（修正：使用映射后标签） -----------------------------
class M3PNet(nn.Module):
    def __init__(self, in_bands, n_classes, class_counts, n_proto_per_class=3, proto_dim=128, temp=0.1, base_margin=1.5):
        super().__init__()
        self.n_classes = n_classes
        self.n_proto_per_class = n_proto_per_class
        self.proto_dim = proto_dim
        self.temp = temp
        self.base_margin = base_margin

        # 注册类别样本数（用于自适应 margin）
        self.register_buffer('class_counts', torch.tensor(class_counts, dtype=torch.float))
        # 计算自适应 margin 的基础值
        max_count = self.class_counts.max()
        adaptive_factor = 1 + torch.log(max_count / (self.class_counts + 1e-8))
        self.register_buffer('adaptive_margins', self.base_margin * adaptive_factor)

        # 可学习模态权重
        self.w_img = nn.Parameter(torch.tensor(1.0))
        self.w_cpx = nn.Parameter(torch.tensor(1.0))
        self.w_grad = nn.Parameter(torch.tensor(1.0))

        # 可学习边界注意力门控参数 α
        self.alpha = nn.Parameter(torch.tensor(0.0))

        # 共享编码器
        self.encoder = SharedEncoder(in_ch=in_bands+5, base_ch=32)

        # 分类头（基于原始特征）
        self.classifier = nn.Sequential(
            nn.Conv2d(proto_dim, 64, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, n_classes, 1)
        )

        # 边界头
        self.boundary_head = nn.Sequential(
            nn.Conv2d(proto_dim, 1, 1),
            nn.Sigmoid()
        )

        # 可学习原型（形状：[n_classes, n_proto_per_class, proto_dim]）
        self.prototypes = nn.Parameter(torch.randn(n_classes, n_proto_per_class, proto_dim) * 0.1)
        nn.init.xavier_uniform_(self.prototypes)

    def forward(self, img, cpx, grad, gt_map=None):
        """
        img: (B, C_hsi, H, W)
        cpx: (B, 4, H, W)
        grad: (B, 1, H, W)
        gt_map: (B, H, W) 映射后标签（0~n_classes-1），用于原型损失
        返回：
            cls_logits: (B, n_classes, H, W)
            bound_prob: (B, 1, H, W)
            proto_loss: 标量（若 gt_map 提供）或 None
            proto_similarity: 同质性分数（可选）
        """
        # 模态加权
        weights = torch.softmax(torch.stack([self.w_img, self.w_cpx, self.w_grad]), dim=0)
        w_img, w_cpx, w_grad = weights[0], weights[1], weights[2]

        img_weighted = img * w_img
        cpx_weighted = cpx * w_cpx
        grad_weighted = grad * w_grad

        x = torch.cat([img_weighted, cpx_weighted, grad_weighted], dim=1)
        feat = self.encoder(x)  # (B, 128, H, W)

        # 边界预测
        bound_prob = self.boundary_head(feat)

        # 分类头（基于原始特征）
        cls_logits = self.classifier(feat)

        # ---------- 原型损失 ----------
        B, C, H, W = feat.shape
        feat_flat = feat.permute(0,2,3,1).reshape(-1, self.proto_dim)
        feat_norm = F.normalize(feat_flat, p=2, dim=-1)
        proto_norm = F.normalize(self.prototypes, p=2, dim=-1)
        proto_flat = proto_norm.view(-1, self.proto_dim)

        cos_sim = torch.mm(feat_norm, proto_flat.t())
        dist = 1 - cos_sim
        dist = dist.view(-1, self.n_classes, self.n_proto_per_class)

        proto_loss = None
        proto_similarity = None
        if gt_map is not None:
            valid_mask = (gt_map >= 0).view(-1)   # 假设背景为-1
            valid_indices = torch.where(valid_mask)[0]
            if len(valid_indices) > 0:
                valid_feat_norm = feat_norm[valid_indices]
                valid_gt = gt_map.view(-1)[valid_indices]   # 已经是0-based类别
                valid_cls = valid_gt   # 直接使用

                dist_valid = dist[valid_indices, :, :]

                # 类内紧凑损失
                dist_intra_min = dist_valid.gather(1, valid_cls.view(-1,1,1).expand(-1,1,self.n_proto_per_class)).squeeze(1)
                min_dist = dist_intra_min.min(dim=1)[0]
                mean_dist = dist_intra_min.mean(dim=1)
                loss_intra = min_dist.pow(2).mean() + 0.5 * mean_dist.pow(2).mean()

                # 类间分离损失（基于所有类别原型中心，margin 自适应）
                proto_centers = proto_norm.mean(dim=1)  # (n_classes, 128)
                center_cos = torch.mm(proto_centers, proto_centers.t())
                center_dist = 1 - center_cos
                mask = 1 - torch.eye(self.n_classes, device=center_dist.device)
                center_dist_masked = center_dist * mask

                # 为每一对类别计算 margin（取两个类别 margin 的平均值）
                margins = self.adaptive_margins.unsqueeze(0) + self.adaptive_margins.unsqueeze(1)  # (n_classes, n_classes)
                margins = margins / 2.0
                margins = margins * mask  # 去掉自身

                loss_inter_center = F.relu(margins - center_dist_masked).sum() / (self.n_classes * (self.n_classes - 1) + 1e-8)

                # 总原型损失（类间损失权重保持 0.5）
                proto_loss = loss_intra + 0.5 * loss_inter_center

                # 同质性分数（可选）
                sim = torch.exp(-min_dist / self.temp)
                proto_similarity = torch.zeros((B*H*W), device=feat.device)
                proto_similarity[valid_indices] = sim
                proto_similarity = proto_similarity.view(B, H, W)

        return cls_logits, bound_prob, proto_loss, proto_similarity

# ----------------------------- 类平衡 Focal Loss（调整 beta 和 gamma） -----------------------------
def class_balanced_focal_loss(logits, targets, samples_per_cls, beta=0.99, gamma=3.0):
    """
    logits: (N, n_classes)
    targets: (N,) 类别索引（0~n_classes-1）
    samples_per_cls: list or tensor of length n_classes, 每个类别的训练样本数
    beta: 超参数，控制有效样本数（从 0.999 调整为 0.99）
    gamma: 聚焦参数（从 2.0 调整为 3.0）
    """
    device = logits.device
    if not isinstance(samples_per_cls, torch.Tensor):
        samples_per_cls = torch.tensor(samples_per_cls, dtype=torch.float, device=device)
    else:
        samples_per_cls = samples_per_cls.to(device)

    effective_num = 1.0 - torch.pow(beta, samples_per_cls)
    weights = (1.0 - beta) / (effective_num + 1e-8)
    weights = weights / weights.sum() * len(samples_per_cls)

    ce_loss = F.cross_entropy(logits, targets, reduction='none')
    pt = torch.exp(-ce_loss)
    focal_loss = weights[targets] * (1 - pt) ** gamma * ce_loss
    return focal_loss

# ----------------------------- Focal Loss 用于边界（不变） -----------------------------
def focal_loss_bound(pred, target, alpha=0.25, gamma=2.0):
    pt = torch.where(target > 0.5, pred, 1 - pred)
    loss = -alpha * (1 - pt) ** gamma * torch.log(pt + 1e-8)
    return loss.mean()

# ----------------------------- 训练函数（修改 lambda_b, lambda_p，添加日志文件） -----------------------------
def train_m3pnet(model, train_loader, val_loader, device, class_counts,
                 epochs=150, lr=5e-4, weight_decay=1e-4, patience=10,
                 lambda_b=0.1, lambda_p=0.1, warmup_epochs=5,
                 save_dir='./checkpoints', dataset_name='dataset',
                 log_file=None):
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_oa = 0.0
    wait = 0

    for epoch in range(epochs):
        # ==================== 训练 ====================
        model.train()
        train_loss_cls = 0.0
        train_loss_bound = 0.0
        train_loss_proto = 0.0
        train_total = 0.0

        current_lambda_p = 0.0 if epoch < warmup_epochs else lambda_p

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
        for batch in pbar:
            img = batch['img'].to(device)
            cpx = batch['cpx'].to(device)
            grad = batch['grad'].to(device)
            gt_orig = batch['gt_orig'].to(device)   # 原始标签（用于边界生成）
            gt_map = batch['gt_map'].to(device)     # 映射后标签（用于分类和原型损失）

            cls_logits, bound_prob, proto_loss, _ = model(img, cpx, grad, gt_map)

            # 生成平滑边界标签（使用原始标签）
            bound_target = []
            for b in range(img.size(0)):
                gt_np = gt_orig[b].cpu().numpy()
                bound_np = generate_hard_boundary(gt_np)
                bound_smooth = smooth_boundary(bound_np, sigma=1.0)
                bound_target.append(bound_smooth)
            bound_target = torch.from_numpy(np.stack(bound_target)).float().to(device).unsqueeze(1)

            # ========== 分类损失：类平衡 Focal Loss ==========
            logits_flat = cls_logits.permute(0,2,3,1).reshape(-1, model.n_classes)
            targets_flat = gt_map.view(-1)
            # 注意：gt_map中背景应为-1，需要过滤。假设背景为-1
            mask_flat = (targets_flat >= 0).float()
            if mask_flat.sum() > 0:
                valid_logits = logits_flat[mask_flat.bool()]
                valid_targets = targets_flat[mask_flat.bool()]
                per_pixel_loss = class_balanced_focal_loss(valid_logits, valid_targets, class_counts, beta=0.99, gamma=3.0)
                cls_loss = per_pixel_loss.mean()
            else:
                cls_loss = torch.tensor(0.0, device=device)

            bound_loss = focal_loss_bound(bound_prob, bound_target, alpha=0.25, gamma=2.0)

            proto_loss_val = proto_loss if proto_loss is not None else torch.tensor(0.0, device=device)
            total_loss = cls_loss + lambda_b * bound_loss + current_lambda_p * proto_loss_val

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss_cls += cls_loss.item()
            train_loss_bound += bound_loss.item()
            train_loss_proto += proto_loss_val.item()
            train_total += total_loss.item()

            pbar.set_postfix({
                'cls': f'{cls_loss.item():.4f}',
                'bnd': f'{bound_loss.item():.4f}',
                'pro': f'{proto_loss_val.item():.4f}',
                'total': f'{total_loss.item():.4f}'
            })

        pbar.close()
        avg_train_cls = train_loss_cls / len(train_loader)
        avg_train_bound = train_loss_bound / len(train_loader)
        avg_train_proto = train_loss_proto / len(train_loader)
        avg_train_total = train_total / len(train_loader)

        # ==================== 验证 ====================
        model.eval()
        val_loss_cls = 0.0
        val_loss_bound = 0.0
        val_loss_proto = 0.0
        val_total = 0.0

        n_classes = model.n_classes
        cm = np.zeros((n_classes, n_classes), dtype=np.int64)

        val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} [Val]')
        with torch.no_grad():
            for batch in val_pbar:
                img = batch['img'].to(device)
                cpx = batch['cpx'].to(device)
                grad = batch['grad'].to(device)
                gt_orig = batch['gt_orig'].to(device)
                gt_map = batch['gt_map'].to(device)

                cls_logits, bound_prob, proto_loss, _ = model(img, cpx, grad, gt_map)

                # 生成平滑边界标签
                bound_target = []
                for b in range(img.size(0)):
                    gt_np = gt_orig[b].cpu().numpy()
                    bound_np = generate_hard_boundary(gt_np)
                    bound_smooth = smooth_boundary(bound_np, sigma=1.0)
                    bound_target.append(bound_smooth)
                bound_target = torch.from_numpy(np.stack(bound_target)).float().to(device).unsqueeze(1)

                # 验证时也使用类平衡损失
                logits_flat = cls_logits.permute(0,2,3,1).reshape(-1, n_classes)
                targets_flat = gt_map.view(-1)
                mask_flat = (targets_flat >= 0).float()
                if mask_flat.sum() > 0:
                    valid_logits = logits_flat[mask_flat.bool()]
                    valid_targets = targets_flat[mask_flat.bool()]
                    per_pixel_loss = class_balanced_focal_loss(valid_logits, valid_targets, class_counts, beta=0.99, gamma=3.0)
                    cls_loss = per_pixel_loss.mean()
                else:
                    cls_loss = torch.tensor(0.0, device=device)

                bound_loss = focal_loss_bound(bound_prob, bound_target, alpha=0.25, gamma=2.0)

                proto_loss_val = proto_loss if proto_loss is not None else torch.tensor(0.0, device=device)
                total_loss = cls_loss + lambda_b * bound_loss + current_lambda_p * proto_loss_val

                val_loss_cls += cls_loss.item()
                val_loss_bound += bound_loss.item()
                val_loss_proto += proto_loss_val.item()
                val_total += total_loss.item()

                # 混淆矩阵（取中心像素）
                B, _, H, W = cls_logits.shape
                center_h, center_w = H // 2, W // 2
                pred_center = cls_logits.argmax(dim=1)[:, center_h, center_w]  # (B,)
                gt_center = gt_map[:, center_h, center_w]  # (B,)
                # 过滤背景（gt_center >= 0）
                valid = gt_center >= 0
                pred_np = pred_center[valid].cpu().numpy()
                gt_np = gt_center[valid].cpu().numpy()
                for t, p in zip(gt_np, pred_np):
                    cm[t, p] += 1

                val_pbar.set_postfix({
                    'cls': f'{cls_loss.item():.4f}',
                    'bnd': f'{bound_loss.item():.4f}',
                    'pro': f'{proto_loss_val.item():.4f}',
                    'total': f'{total_loss.item():.4f}'
                })

        val_pbar.close()
        avg_val_cls = val_loss_cls / len(val_loader)
        avg_val_bound = val_loss_bound / len(val_loader)
        avg_val_proto = val_loss_proto / len(val_loader)
        avg_val_total = val_total / len(val_loader)

        # 计算指标
        total_samples = cm.sum()
        oa = np.trace(cm) / total_samples if total_samples > 0 else 0
        per_class_f1 = []
        per_class_recall = []
        per_class_precision = []
        for i in range(n_classes):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            per_class_recall.append(recall)
            per_class_precision.append(precision)
            per_class_f1.append(f1)

        valid_classes = [i for i in range(n_classes) if cm[i, :].sum() > 0]
        aa = np.mean([per_class_recall[i] for i in valid_classes]) if valid_classes else 0
        macro_f1 = np.mean([per_class_f1[i] for i in valid_classes]) if valid_classes else 0.0

        row_sums = cm.sum(axis=1)
        col_sums = cm.sum(axis=0)
        p_e = np.sum(row_sums * col_sums) / (total_samples ** 2) if total_samples > 0 else 0
        kappa = (oa - p_e) / (1 - p_e) if (1 - p_e) > 0 else 0

        print(f'Epoch {epoch+1}/{epochs}')
        print(f'  Train: cls={avg_train_cls:.4f}, bound={avg_train_bound:.4f}, proto={avg_train_proto:.4f}, total={avg_train_total:.4f}')
        print(f'  Val:   cls={avg_val_cls:.4f}, bound={avg_val_bound:.4f}, proto={avg_val_proto:.4f}, total={avg_val_total:.4f}')
        print(f'  Val Metrics: OA={oa*100:.2f}%, AA={aa*100:.2f}%, Macro-F1={macro_f1*100:.2f}%, Kappa={kappa:.4f}')
        print('  Per-class F1:', ' '.join([f'{f1*100:.1f}' for f1 in per_class_f1]))

        # ========== 写入日志文件 ==========
        if log_file is not None:
            with open(log_file, 'a') as f:
                log_line = (f"Epoch {epoch+1}/{epochs} "
                            f"Train: cls={avg_train_cls:.4f} bound={avg_train_bound:.4f} proto={avg_train_proto:.4f} total={avg_train_total:.4f} "
                            f"Val: cls={avg_val_cls:.4f} bound={avg_val_bound:.4f} proto={avg_val_proto:.4f} total={avg_val_total:.4f} "
                            f"Val Metrics: OA={oa*100:.2f}% AA={aa*100:.2f}% Macro-F1={macro_f1*100:.2f}% Kappa={kappa:.4f}\n")
                f.write(log_line)

        if oa > best_val_oa:
            best_val_oa = oa
            torch.save(model.state_dict(), os.path.join(save_dir, f'{dataset_name}_m3p_best.pth'))
            wait = 0
            print(f'--> 保存最佳模型，验证OA: {best_val_oa*100:.2f}%')
        else:
            wait += 1
            if wait >= patience:
                print(f'Early stopping at epoch {epoch+1}')
                break

        scheduler.step()

    # 加载最佳模型
    model.load_state_dict(torch.load(os.path.join(save_dir, f'{dataset_name}_m3p_best.pth')))
    return model

# ----------------------------- 测试函数（修正：取中心像素，背景过滤） -----------------------------
def test_m3pnet(model, test_loader, device):
    model.eval()
    n_classes = model.n_classes
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Testing'):
            img = batch['img'].to(device)
            cpx = batch['cpx'].to(device)
            grad = batch['grad'].to(device)
            gt_map = batch['gt_map'].to(device)

            cls_logits, _, _, _ = model(img, cpx, grad)

            # 取中心像素
            B, _, H, W = cls_logits.shape
            center_h, center_w = H // 2, W // 2
            pred_center = cls_logits.argmax(dim=1)[:, center_h, center_w]  # (B,)
            gt_center = gt_map[:, center_h, center_w]  # (B,)

            valid = gt_center >= 0
            pred_np = pred_center[valid].cpu().numpy()
            gt_np = gt_center[valid].cpu().numpy()
            for t, p in zip(gt_np, pred_np):
                cm[t, p] += 1

    total_samples = cm.sum()
    oa = np.trace(cm) / total_samples if total_samples > 0 else 0

    # 计算每个类别的真实样本数、召回率、F1等
    per_class_recall = []
    per_class_f1 = []
    per_class_samples = []  # 新增：每个类别的真实样本数
    for i in range(n_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        per_class_recall.append(recall)
        per_class_f1.append(f1)
        per_class_samples.append(tp + fn)  # 真实样本数

    valid_classes = [i for i in range(n_classes) if per_class_samples[i] > 0]
    aa = np.mean([per_class_recall[i] for i in valid_classes]) if valid_classes else 0
    macro_f1 = np.mean([per_class_f1[i] for i in valid_classes]) if valid_classes else 0.0

    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    p_e = np.sum(row_sums * col_sums) / (total_samples ** 2) if total_samples > 0 else 0
    kappa = (oa - p_e) / (1 - p_e) if (1 - p_e) > 0 else 0

    print(f"测试集结果:")
    print(f"  OA (Overall Accuracy): {oa*100:.2f}%")
    print(f"  AA (Average Accuracy): {aa*100:.2f}%")
    print(f"  Macro-F1: {macro_f1*100:.2f}%")
    print(f"  Kappa: {kappa:.4f}")
    print("各类别真实样本数:", per_class_samples)
    print("Per-class F1:", ' '.join([f'{f1*100:.1f}' for f1 in per_class_f1]))
    print("混淆矩阵:")
    print(cm)
    return oa, aa, macro_f1, kappa, cm, per_class_recall, per_class_samples  # 返回样本数

# ----------------------------- 绘制 t-SNE 图（不加标题，修正版） -----------------------------
def plot_tsne(model, data_loader, device, output_dir, max_samples=5000):
    """
    从测试集提取特征，用 t-SNE 降维并绘制散点图，保存为 png，不加标题。
    同时保存降维后的坐标和标签到 tsne_data.npz，方便后续重新绘图。
    """
    if TSNE is None:
        print("sklearn not available, skipping t-SNE.")
        return

    model.eval()
    all_features = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Extracting features for t-SNE'):
            img = batch['img'].to(device)
            cpx = batch['cpx'].to(device)
            grad = batch['grad'].to(device)
            gt_map = batch['gt_map'].to(device)

            # 与 forward 中相同的方式获取特征
            weights = torch.softmax(torch.stack([model.w_img, model.w_cpx, model.w_grad]), dim=0)
            w_img, w_cpx, w_grad = weights[0], weights[1], weights[2]

            img_weighted = img * w_img
            cpx_weighted = cpx * w_cpx
            grad_weighted = grad * w_grad

            x = torch.cat([img_weighted, cpx_weighted, grad_weighted], dim=1)
            feat = model.encoder(x)  # (B, 128, H, W)

            # 取每个 patch 中心像素的特征
            B, C, H, W = feat.shape
            center_h, center_w = H // 2, W // 2
            feat_center = feat[:, :, center_h, center_w]  # (B, 128)
            label_center = gt_map[:, center_h, center_w]  # (B,)

            # 过滤背景 (>=0)
            valid = label_center >= 0
            feat_valid = feat_center[valid].cpu().numpy()
            label_valid = label_center[valid].cpu().numpy()

            if len(feat_valid) > 0:
                all_features.append(feat_valid)
                all_labels.append(label_valid)

    if not all_features:
        print("No valid features extracted for t-SNE.")
        return

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    print(f"t-SNE 提取特征总数: {len(features)}")

    # 如果样本太多，随机下采样
    if len(features) > max_samples:
        indices = np.random.choice(len(features), max_samples, replace=False)
        features = features[indices]
        labels = labels[indices]
        print(f"下采样至 {max_samples} 个样本")

    # t-SNE 降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    features_2d = tsne.fit_transform(features)

    # 保存数据，便于后续重新绘图
    np.savez(os.path.join(output_dir, 'tsne_data.npz'), coords=features_2d, labels=labels)

    # 绘图，不加标题
    plt.figure(figsize=(10, 8))
    unique_labels = np.unique(labels)
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
    for i, lbl in enumerate(unique_labels):
        idx = labels == lbl
        plt.scatter(features_2d[idx, 0], features_2d[idx, 1], s=10, color=colors[i], label=f'Class {int(lbl)}')
    plt.legend(loc='best', markerscale=2)
    plt.axis('off')
    plt.tight_layout(pad=0)
    save_path = os.path.join(output_dir, 'tsne.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()
    print(f"t-SNE 图已保存至: {save_path}")
    print(f"t-SNE 数据已保存至: {os.path.join(output_dir, 'tsne_data.npz')}")

# ----------------------------- 全图预测函数（修正版：分块预测避免OOM） -----------------------------
def predict_full_image_chunked(model, img, cpx, grad, device, chunk_size=1024):
    """
    分块预测整幅图像，避免显存溢出。
    img, cpx, grad: numpy数组 (H,W,B) 或 (H,W,4)/(H,W,1)
    chunk_size: 每个图块的尺寸（正方形）
    返回预测标签图 (H,W)，值为映射后的类别索引。
    """
    model.eval()
    H, W, B = img.shape

    # 将图像填充至8的倍数（模型下采样3次，输入尺寸应为8的倍数，保证预测图尺寸不变）
    pad_h = (8 - H % 8) % 8
    pad_w = (8 - W % 8) % 8
    if pad_h > 0 or pad_w > 0:
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
        cpx = np.pad(cpx, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
        grad = np.pad(grad, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
    Hp, Wp = img.shape[:2]

    # 初始化输出数组（在CPU上）
    pred_full = np.zeros((Hp, Wp), dtype=np.int64)

    # 分块预测
    for i in range(0, Hp, chunk_size):
        i_end = min(i + chunk_size, Hp)
        for j in range(0, Wp, chunk_size):
            j_end = min(j + chunk_size, Wp)

            # 提取子块
            img_chunk = img[i:i_end, j:j_end, :]
            cpx_chunk = cpx[i:i_end, j:j_end, :]
            grad_chunk = grad[i:i_end, j:j_end, :]

            # 转换为tensor并送入GPU
            img_t = torch.from_numpy(img_chunk).permute(2,0,1).unsqueeze(0).float().to(device)
            cpx_t = torch.from_numpy(cpx_chunk).permute(2,0,1).unsqueeze(0).float().to(device)
            grad_t = torch.from_numpy(grad_chunk).permute(2,0,1).unsqueeze(0).float().to(device)

            with torch.no_grad():
                cls_logits, _, _, _ = model(img_t, cpx_t, grad_t)
                # 输出尺寸应与输入块相同
                pred_chunk = cls_logits.argmax(dim=1).squeeze(0).cpu().numpy()

            # 存入输出数组
            pred_full[i:i_end, j:j_end] = pred_chunk

    # 裁剪回原始尺寸
    if pad_h > 0 or pad_w > 0:
        pred_full = pred_full[:H, :W]
    return pred_full

# ----------------------------- 运行单个数据集的函数（封装） -----------------------------
def run_single_dataset(dataset_name, data_root, output_base_dir, seed):
    """
    对单个数据集执行一次完整的训练、测试和可视化流程。
    参数：
        dataset_name: 数据集名称（如 'HoustonU'）
        data_root: 数据根目录，其下应有 images/ 和 labels/ 子文件夹
        output_base_dir: 输出根目录，本次运行的结果将保存在 output_base_dir/dataset_name/seed_{seed}/
        seed: 随机种子
    返回：
        一个字典，包含测试集的主要指标：OA, AA, Kappa, Macro-F1
    """
    # 设置随机种子
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # 构建本次运行的输出目录
    output_dir = os.path.join(output_base_dir, dataset_name, f'seed_{seed}')
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n========== 开始处理数据集 {dataset_name}，随机种子 {seed} ==========")
    print(f"结果将保存至: {output_dir}")

    # ==================== 配置参数（可在此调整，也可作为函数参数传入） ====================
    patch_size = 64
    batch_size = 8
    epochs = 150
    lr = 5e-4
    weight_decay = 1e-4
    patience = 50
    lambda_b = 0.1
    lambda_p = 0.1
    warmup_epochs = 5
    n_proto_per_class = 3
    base_margin = 1.5
    temp = 0.1

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_save_dir = os.path.join(output_dir, 'checkpoints')  # 模型保存到本次运行的子目录
    os.makedirs(model_save_dir, exist_ok=True)

    # ==================== 构建数据路径 ====================
    img_path = os.path.join(data_root, 'images', dataset_name)
    gt_path = os.path.join(data_root, 'labels', dataset_name + '_gt')

    # ==================== 加载数据 ====================
    print(f"加载数据集: {dataset_name}")
    img = load_image(img_path)
    gt_original = load_label(gt_path)

    # 自动对齐图像和标签的空间维度
    if img.shape[:2] != gt_original.shape:
        print(f"图像尺寸 {img.shape[:2]} 与标签尺寸 {gt_original.shape} 不匹配，尝试自动对齐...")
        possible_orders = [
            (0, 1, 2), (1, 0, 2), (0, 2, 1),
            (1, 2, 0), (2, 0, 1), (2, 1, 0),
        ]
        aligned = False
        for order in possible_orders:
            transposed = img.transpose(order)
            if transposed.shape[:2] == gt_original.shape:
                img = transposed
                H, W, B = img.shape
                aligned = True
                print(f"图像已通过轴顺序 {order} 调整为尺寸 {H}x{W}x{B}")
                break
        if not aligned:
            raise ValueError(f"无法自动对齐图像尺寸 {img.shape} 与标签尺寸 {gt_original.shape}")
    else:
        H, W, B = img.shape

    print(f"图像尺寸: {H}x{W}, 波段数: {B}")
    print(f"原始标签尺寸: {gt_original.shape}")
    print(f"原始标签唯一值: {np.unique(gt_original)}")

    # 获取所有非背景类别，并建立映射
    classes = np.unique(gt_original[gt_original > 0])
    n_classes = len(classes)
    print(f"自动识别类别数: {n_classes}")

    # 创建原始标签到连续索引的映射
    label_to_idx = {orig: i for i, orig in enumerate(classes)}
    idx_to_label = {i: orig for i, orig in enumerate(classes)}
    # 生成映射后标签，背景设为 -1
    gt_mapped = np.full_like(gt_original, -1, dtype=np.int64)
    for orig_val, idx in label_to_idx.items():
        gt_mapped[gt_original == orig_val] = idx

    # 计算特征
    print("计算复杂度图和梯度图...")
    cpx, grad = compute_features(img)

    # 获取所有有标注的像素坐标（使用原始标签非0区域）
    all_coords = np.argwhere(gt_original > 0)

    # ==================== 划分训练/验证/测试集 ====================
    train_samples = []
    val_samples = []
    test_samples = []

    for c in classes:
        class_coords = all_coords[gt_original[all_coords[:,0], all_coords[:,1]] == c]
        total = len(class_coords)
        np.random.shuffle(class_coords)

        if total >= 100:
            n_train = 50
            n_val = 50
        elif total >= 50:
            n_train = 15
            n_val = 15
        else:
            n_train = 5
            n_val = 5

        n_train = min(n_train, total)
        n_val = min(n_val, total - n_train)

        train_samples.extend(class_coords[:n_train])
        val_samples.extend(class_coords[n_train:n_train+n_val])
        test_samples.extend(class_coords[n_train+n_val:])

    print(f"训练样本数: {len(train_samples)}, 验证样本数: {len(val_samples)}, 测试样本数: {len(test_samples)}")

    # ==================== 构建数据集 ====================
    train_dataset = M3PDataset(img, gt_original, gt_mapped, cpx, grad, train_samples, patch_size, augment=False, noise_std=0.0)
    val_dataset = M3PDataset(img, gt_original, gt_mapped, cpx, grad, val_samples, patch_size, augment=False, noise_std=0.0)
    test_dataset = M3PDataset(img, gt_original, gt_mapped, cpx, grad, test_samples, patch_size, augment=False, noise_std=0.0)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # ==================== 计算每个类别的训练样本数（使用映射后标签） ====================
    class_counts = np.zeros(n_classes, dtype=np.int64)
    for (x, y) in train_samples:
        cls = gt_mapped[x, y]
        if cls >= 0:
            class_counts[cls] += 1
    print("各类训练样本数:", class_counts)

    # ==================== 创建模型 ====================
    print("创建 M3P-Net 模型...")
    model = M3PNet(in_bands=B, n_classes=n_classes, class_counts=class_counts,
                   n_proto_per_class=n_proto_per_class, proto_dim=128,
                   temp=temp, base_margin=base_margin).to(device)

    # 可选：打印模型复杂度
    if profile is not None:
        print("\n========== 模型复杂度统计 ==========")
        dummy_img = torch.randn(1, B, patch_size, patch_size).to(device)
        dummy_cpx = torch.randn(1, 4, patch_size, patch_size).to(device)
        dummy_grad = torch.randn(1, 1, patch_size, patch_size).to(device)
        flops, params = profile(model, inputs=(dummy_img, dummy_cpx, dummy_grad), verbose=False)
        print(f"模型参数量: {params/1e6:.2f} M, FLOPs: {flops/1e9:.2f} G")
        print("=====================================\n")

    # ==================== 训练 ====================
    print("\n========== 开始训练 M3P-Net ==========")
    log_file = os.path.join(output_dir, 'training_log.txt')
    model = train_m3pnet(
        model,
        train_loader,
        val_loader,
        device,
        class_counts=class_counts,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        lambda_b=lambda_b,
        lambda_p=lambda_p,
        warmup_epochs=warmup_epochs,
        save_dir=model_save_dir,
        dataset_name=dataset_name,
        log_file=log_file
    )

    # ==================== 测试集评估 ====================
    print("\n========== 在测试集上评估 ==========")
    oa, aa, macro_f1, kappa, cm, per_class_recall, per_class_samples = test_m3pnet(model, test_loader, device)

    # ==================== 保存每类正确率 ====================
    acc_file = os.path.join(output_dir, 'per_class_accuracy.txt')
    with open(acc_file, 'w') as f:
        for i, (acc, samples) in enumerate(zip(per_class_recall, per_class_samples)):
            orig_label = idx_to_label[i]
            if samples > 0:
                f.write(f"Class {orig_label}: {acc:.4f} (samples: {samples})\n")
            else:
                f.write(f"Class {orig_label}: no test samples\n")
    print(f"每类正确率已保存至: {acc_file}")

    # ==================== 生成 t-SNE 图 ====================
    print("\n========== 生成 t-SNE 特征图 ==========")
    plot_tsne(model, test_loader, device, output_dir, max_samples=5000)

    # ==================== 全图预测与可视化 ====================
    print("\n========== 生成全图预测和叠加图 ==========")
    model.eval()
    # 使用分块预测避免OOM
    pred_full_mapped = predict_full_image_chunked(model, img, cpx, grad, device, chunk_size=1024)

    # 将映射后标签转换回原始标签以便可视化
    pred_full_original = np.zeros_like(pred_full_mapped, dtype=np.int32)
    for i in range(n_classes):
        pred_full_original[pred_full_mapped == i] = idx_to_label[i]

    # 保存预测结果（原始标签）
    np.save(os.path.join(output_dir, f'{dataset_name}_pred_full.npy'), pred_full_original)
    # 同时保存映射后标签，便于后续分析
    np.save(os.path.join(output_dir, f'{dataset_name}_pred_labels.npy'), pred_full_mapped)

    # 生成叠加图（取RGB三个波段）
    band_r = img[:, :, 0]
    band_g = img[:, :, B//2]
    band_b = img[:, :, B-1]
    def norm_to_255(arr):
        arr = np.nan_to_num(arr)
        minv, maxv = arr.min(), arr.max()
        if maxv - minv > 1e-8:
            arr = (arr - minv) / (maxv - minv) * 255
        else:
            arr = np.zeros_like(arr)
        return arr.astype(np.uint8)

    r = norm_to_255(band_r)
    g = norm_to_255(band_g)
    b = norm_to_255(band_b)
    rgb = np.stack([r, g, b], axis=2)

    grad_norm = norm_to_255(grad.squeeze())
    cpx_entropy = cpx[:, :, 0]
    cpx_norm = norm_to_255(cpx_entropy)

    overlay = np.stack([r, grad_norm, cpx_norm], axis=2)
    # 保存叠加图为图片
    plt.imsave(os.path.join(output_dir, f'{dataset_name}_overlay.png'), overlay)
    # 保存叠加图的数据（numpy数组），便于后续重新绘图
    np.save(os.path.join(output_dir, f'{dataset_name}_overlay_data.npy'), overlay)

    # 预测彩色图（使用映射后标签）
    colors = plt.cm.tab20(np.linspace(0, 1, n_classes))
    cmap = ListedColormap(colors)
    plt.imsave(os.path.join(output_dir, f'{dataset_name}_prediction.png'),
               pred_full_mapped, cmap=cmap, vmin=0, vmax=n_classes-1)
    # 预测标签数据已在上方保存为 pred_labels.npy，此处无需重复

    print(f"全图预测已保存至: {os.path.join(output_dir, f'{dataset_name}_pred_full.npy')}")
    print(f"映射后标签已保存至: {os.path.join(output_dir, f'{dataset_name}_pred_labels.npy')}")
    print(f"叠加图已保存至: {os.path.join(output_dir, f'{dataset_name}_overlay.png')}")
    print(f"叠加图数据已保存至: {os.path.join(output_dir, f'{dataset_name}_overlay_data.npy')}")
    print(f"预测彩色图已保存至: {os.path.join(output_dir, f'{dataset_name}_prediction.png')}")

    # ==================== 返回本次运行的主要指标 ====================
    return {
        'OA': oa,
        'AA': aa,
        'Kappa': kappa,
        'Macro-F1': macro_f1,
        'per_class_recall': per_class_recall,
        'per_class_samples': per_class_samples
    }

# ----------------------------- 主程序：直接指定配置 -----------------------------
if __name__ == '__main__':
    # ==================== 在这里直接修改配置 ====================
    data_root = './data'                     # 数据根目录（下含 images/ 和 labels/ 子文件夹）
    output_base_dir = 'patch/results_64'  # 输出根目录
    # 指定要处理的数据集名称列表，例如 ['HoustonU', 'Xiongan']。若为空列表 []，则自动扫描所有数据集
    datasets_to_process = ['WHU-Hi-HongHu','HoustonU','paviaU','indian_pines','salinas','WHU-Hi-HanChuan']          # 修改这里为您要训练的数据集名称
    seeds = [42,123,456,789,101112]                    # 随机种子列表（可改为单个种子如 [42]）
    # =========================================================

    # 如果 datasets_to_process 为空，则自动扫描 images 目录获取所有数据集
    if not datasets_to_process:
        images_dir = os.path.join(data_root, 'images')
        if not os.path.exists(images_dir):
            raise FileNotFoundError(f"图像目录不存在: {images_dir}")

        dataset_names = []
        for f in os.listdir(images_dir):
            name, ext = os.path.splitext(f)
            if name.startswith('.'):
                continue
            labels_dir = os.path.join(data_root, 'labels')
            possible_gt_names = [
                name + '_gt' + ext,
                name + '_gt' + '.mat',
                name + '_gt' + '.hdr',
                name + '_gt'
            ]
            found = False
            for gt_name in possible_gt_names:
                if os.path.exists(os.path.join(labels_dir, gt_name)):
                    found = True
                    break
            if found:
                dataset_names.append(name)
            else:
                print(f"警告: 数据集 {name} 的标签文件未找到，跳过。")
        dataset_names = sorted(set(dataset_names))
        print("自动识别到的数据集:", dataset_names)
    else:
        dataset_names = datasets_to_process
        print("指定处理的数据集:", dataset_names)

    # 用于存储每个数据集的多次运行结果
    all_results = {}

    for ds_name in dataset_names:
        print(f"\n{'='*60}")
        print(f"开始处理数据集: {ds_name}")
        print(f"{'='*60}")

        run_metrics = []  # 保存每次运行的指标

        for seed in seeds:
            metrics = run_single_dataset(ds_name, data_root, output_base_dir, seed)
            run_metrics.append(metrics)

        # 计算多次运行的平均值和标准差
        oa_list = [m['OA'] for m in run_metrics]
        aa_list = [m['AA'] for m in run_metrics]
        kappa_list = [m['Kappa'] for m in run_metrics]
        macro_f1_list = [m['Macro-F1'] for m in run_metrics]

        avg_oa = np.mean(oa_list)
        std_oa = np.std(oa_list)
        avg_aa = np.mean(aa_list)
        std_aa = np.std(aa_list)
        avg_kappa = np.mean(kappa_list)
        std_kappa = np.std(kappa_list)
        avg_f1 = np.mean(macro_f1_list)
        std_f1 = np.std(macro_f1_list)

        # 保存每个数据集的汇总结果
        ds_summary_dir = os.path.join(output_base_dir, ds_name)
        os.makedirs(ds_summary_dir, exist_ok=True)
        summary_file = os.path.join(ds_summary_dir, 'summary.txt')
        with open(summary_file, 'w') as f:
            f.write(f"数据集: {ds_name}\n")
            f.write(f"运行种子: {seeds}\n\n")
            f.write("各次运行结果:\n")
            for i, (seed, m) in enumerate(zip(seeds, run_metrics), 1):
                f.write(f"  Seed {seed}: OA={m['OA']*100:.2f}%, AA={m['AA']*100:.2f}%, Kappa={m['Kappa']:.4f}, Macro-F1={m['Macro-F1']*100:.2f}%\n")
            f.write("\n统计结果 (平均值 ± 标准差):\n")
            f.write(f"  OA: {avg_oa*100:.2f}% ± {std_oa*100:.2f}%\n")
            f.write(f"  AA: {avg_aa*100:.2f}% ± {std_aa*100:.2f}%\n")
            f.write(f"  Kappa: {avg_kappa:.4f} ± {std_kappa:.4f}\n")
            f.write(f"  Macro-F1: {avg_f1*100:.2f}% ± {std_f1*100:.2f}%\n")
        print(f"\n数据集 {ds_name} 的多次运行结果汇总已保存至: {summary_file}")

        all_results[ds_name] = {
            'avg_oa': avg_oa, 'std_oa': std_oa,
            'avg_aa': avg_aa, 'std_aa': std_aa,
            'avg_kappa': avg_kappa, 'std_kappa': std_kappa,
            'avg_f1': avg_f1, 'std_f1': std_f1
        }

    # 输出所有数据集的整体汇总
    global_summary_file = os.path.join(output_base_dir, 'overall_summary.txt')
    with open(global_summary_file, 'w') as f:
        f.write("所有数据集多次运行的平均结果（均值 ± 标准差）:\n\n")
        for ds_name, res in all_results.items():
            f.write(f"{ds_name}:\n")
            f.write(f"  OA: {res['avg_oa']*100:.2f}% ± {res['std_oa']*100:.2f}%\n")
            f.write(f"  AA: {res['avg_aa']*100:.2f}% ± {res['std_aa']*100:.2f}%\n")
            f.write(f"  Kappa: {res['avg_kappa']:.4f} ± {res['std_kappa']:.4f}\n")
            f.write(f"  Macro-F1: {res['avg_f1']*100:.2f}% ± {res['std_f1']*100:.2f}%\n\n")
    print(f"\n所有数据集总体汇总已保存至: {global_summary_file}")