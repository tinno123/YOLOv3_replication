import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalSelfEnhance(nn.Module):
    """
    层内自增强模块（跨格版 + 任意尺寸兼容）
    """

    def __init__(self, dim, window_size=4, num_heads=4):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.k2_smooth = nn.Conv2d(dim, dim, kernel_size=2, padding=1, bias=False)
        self.k4_smooth = nn.Conv2d(dim, dim, kernel_size=2, padding=1, bias=False)
        self.v_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def _pad_to_window(self, x):
        """
        Padding 到能被 window_size 整除的尺寸。
        返回 padded 张量和原始尺寸，用于后续裁切。
        """
        B, C, H, W = x.shape
        ws = self.window_size

        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws

        if pad_h > 0 or pad_w > 0:
            # 用 0 填充右侧和下侧
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='constant', value=0)

        return x, (H, W)

    def _unpad(self, x, original_size):
        """裁切回原始尺寸"""
        H, W = original_size
        return x[:, :, :H, :W]

    def _down_up(self, x, scale, smooth_conv):
        B, C, H, W = x.shape
        x_down = F.adaptive_avg_pool2d(x, (H // scale, W // scale))
        x_down = smooth_conv(x_down)
        x_up = F.interpolate(x_down, size=(H, W), mode='nearest')
        return x_up

    def _window_partition(self, x):
        B, C, H, W = x.shape
        ws = self.window_size
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(B, H // ws, ws, W // ws, ws, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.reshape(-1, ws, ws, C)

    def _window_reverse(self, windows, H, W):
        B = int(windows.shape[0] / (H // self.window_size) / (W // self.window_size))
        ws = self.window_size
        x = windows.reshape(B, H // ws, W // ws, ws, ws, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return x

    def _window_attention(self, q, k, v):
        Bw, N, C = q.shape
        q = q.reshape(Bw, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(Bw, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(Bw, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)

        out = attn @ v
        out = out.permute(0, 2, 1, 3).reshape(Bw, N, C)
        return out

    def forward(self, x):
        B, C, H_orig, W_orig = x.shape
        ws = self.window_size

        # === Padding 到整除尺寸 ===
        x_padded, original_size = self._pad_to_window(x)
        _, _, H, W = x_padded.shape

        # 获取粗 K
        k2 = self._down_up(x_padded, scale=2, smooth_conv=self.k2_smooth)
        k4 = self._down_up(x_padded, scale=4, smooth_conv=self.k4_smooth)
        k = torch.cat([k2, k4], dim=1)

        # Q 和 V
        q = x_padded
        v = self.v_proj(x_padded)

        # 切窗口
        q_w = self._window_partition(q)
        k_w = self._window_partition(k)
        v_w = self._window_partition(v)

        Bw, ws_, _, _ = q_w.shape
        q_w = q_w.reshape(Bw, ws * ws, C)
        k_w = k_w.reshape(Bw, ws * ws, 2 * C)
        v_w = v_w.reshape(Bw, ws * ws, C)

        # K 通道减半
        k_half = k_w.shape[-1] // 2
        k_w = (k_w[..., :k_half] + k_w[..., k_half:]) * 0.5

        # 窗口注意力
        out_w = self._window_attention(q_w, k_w, v_w)
        out_w = out_w.reshape(Bw, ws, ws, C)

        # 拼回
        out = self._window_reverse(out_w, H, W)

        # === 裁切回原始尺寸 ===
        out = self._unpad(out, original_size)
        x = self._unpad(x_padded, original_size)  # 残差也裁切

        # 输出投影 + 残差
        out = self.out_proj(out) + x
        return out


# ============ 测试各种尺寸 ============
if __name__ == "__main__":
    module = LocalSelfEnhance(dim=256, window_size=4, num_heads=2)

    for size in [(80, 80), (52, 52), (50, 50), (40, 40), (26, 26), (20, 20)]:
        x = torch.randn(16, 256, size[0], size[1])
        y = module(x)
        print(f"输入: {tuple(x.shape)} → 输出: {tuple(y.shape)} {'✅' if x.shape == y.shape else '❌'}")

    print(f"\n参数量: {sum(p.numel() for p in module.parameters()):,}")