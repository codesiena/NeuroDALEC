# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F


# class BoundedScalarParams(nn.Module):
#     """
#     Learnable parameters constrained to [low, high] via sigmoid.
#     p_i = low_i + (high_i - low_i) * sigmoid(z_i)
#     """
#     def __init__(self, lows, highs, init_values=None, dtype=torch.float32):
#         super().__init__()
#         lows = torch.tensor(lows, dtype=dtype)
#         highs = torch.tensor(highs, dtype=dtype)
#         assert lows.shape == highs.shape

#         self.register_buffer("lows", lows)
#         self.register_buffer("highs", highs)

#         if init_values is None:
#             init_values = (lows + highs) / 2.0
#         else:
#             init_values = torch.tensor(init_values, dtype=dtype)
#             assert init_values.shape == lows.shape

#         # inverse sigmoid init for z
#         eps = 1e-6
#         u = (init_values - lows) / (highs - lows + eps)
#         u = torch.clamp(u, eps, 1.0 - eps)
#         z0 = torch.log(u) - torch.log(1.0 - u)

#         self.z = nn.Parameter(z0)
        
#         # ✅ 新增：为每个参数命名，方便分组
#         self.param_names = [f'p{i}' for i in range(len(lows))]

#     def forward(self):
#         return self.lows + (self.highs - self.lows) * torch.sigmoid(self.z)
    
#     # ✅ 新增：获取单个参数（用于分组）
#     def get_param(self, idx):
#         """返回第idx个参数的Parameter对象（z[idx]）"""
#         return self.z[idx]

class BoundedScalarParams(nn.Module):
    def __init__(self, lows, highs, init_values=None, dtype=torch.float32):
        super().__init__()
        lows = torch.tensor(lows, dtype=dtype)
        highs = torch.tensor(highs, dtype=dtype)
        assert lows.shape == highs.shape
        self.register_buffer("lows", lows)
        self.register_buffer("highs", highs)

        if init_values is None:
            init_values = (lows + highs) / 2.0
        else:
            init_values = torch.tensor(init_values, dtype=dtype)
            assert init_values.shape == lows.shape

        eps = 1e-6
        u = (init_values - lows) / (highs - lows + eps)
        u = torch.clamp(u, eps, 1.0 - eps)
        z0 = torch.log(u) - torch.log(1.0 - u)  # shape [N]

        # ✅ 每个元素一个 Parameter（leaf）
        self.z_list = nn.ParameterList([nn.Parameter(z0[i].clone()) for i in range(z0.numel())])
        self.param_names = [f"p{i}" for i in range(len(lows))]

    def forward(self):
        z = torch.stack(list(self.z_list))  # shape [N]
        return self.lows + (self.highs - self.lows) * torch.sigmoid(z)

    def get_param(self, idx):
        return self.z_list[idx]

class DALEC_ACM_Physics(nn.Module):
    """
    Differentiable DALEC-ACM physics module aligned with DHF_Metropolis.py -> DALEC_ACM.

    Input:
      outputs: [B, T, 8]
        0: Ta   (degC)
        1: PAR  (same as driver_DHF.csv PAR)
        2: SWC
        3: Cf
        4: Cw
        5: Cr
        6: Clit
        7: Csom

      dayl: [B, T] or [T] or scalar hours. If None, uses 12.

    Returns dict:
      GPP, Ra, Rh, NPP, NEP: [B, T]
      violation: scalar(mean) or [B] (if reduction='none')
    """
    def __init__(self, dtype=torch.float32, reduction="mean"):
        super().__init__()
        assert reduction in ("mean", "none")
        self.reduction = reduction
        self.dtype = dtype

        # Bounds from DHF_Metropolis.py for p0..p10
        p_lowers = [0.000001, 0.2, 0.01, 0.01, 0.0001, 0.000001, 0.0001, 0.00001, 0.000001, 0.05, 0.001]
        p_uppers = [0.01,     0.7, 0.5,  0.5,  0.1,    0.01,     0.01,  0.1,    0.01,     0.2,  0.100]
        p_inits  = [0.0001,   0.5, 0.1,  0.1,  0.001,  0.0001,   0.001, 0.001,  0.0001,   0.1,  0.010]
        self.params = BoundedScalarParams(p_lowers, p_uppers, init_values=p_inits, dtype=dtype)

        # ACM constants (from DHF_Metropolis.py)
        self.Pmax = 18.054
        self.k = 0.5
        self.aifa = 0.02

        # ft temperature response constants
        self.topt = 26.0
        self.tmin = 0.0
        self.tmax = 42.0


    @staticmethod
    def _ensure_dayl_shape(dayl, B, T, device, dtype):
        if dayl is None:
            return torch.full((B, T), 12.0, device=device, dtype=dtype)
        if torch.is_tensor(dayl):
            if dayl.ndim == 0:
                return dayl.to(device=device, dtype=dtype).expand(B, T)
            if dayl.ndim == 1:
                assert dayl.shape[0] == T
                return dayl.to(device=device, dtype=dtype).unsqueeze(0).expand(B, T)
            if dayl.ndim == 2:
                assert dayl.shape == (B, T)
                return dayl.to(device=device, dtype=dtype)
        return torch.full((B, T), float(dayl), device=device, dtype=dtype)

    def compute_fw(self, SWC):
        # fw = 1 - exp(-50*abs(SWC - 0.14)); then clip min 0.25
        fw = 1.0 - torch.exp(-50.0 * torch.abs(SWC - 0.14))
        fw = torch.clamp(fw, min=0.25)
        return fw

    def compute_ft(self, Ta):
        topt, tmin, tmax = self.topt, self.tmin, self.tmax
        left = 1.0 - (Ta - topt) / (tmin - topt)    # Ta < topt
        right = 1.0 - (Ta - topt) / (tmax - topt)   # Ta >= topt
        ft = torch.where(Ta < topt, left, right)
        ft = torch.where((Ta < tmin) | (Ta > tmax), torch.zeros_like(ft), ft)
        ft = torch.clamp(ft, 0.0, 1.0)
        return ft

    def compute_Trate(self, Ta, p9):
        return 0.5 * torch.exp(p9 * Ta)

    def compute_GPP(self, Cf, PAR, dayl, ft, fw, p10):
        # LAI = Cf * p10 (LMA)
        LAI = Cf * p10
        Pmax, k, aifa = self.Pmax, self.k, self.aifa

        eps = 1e-12
        num = (Pmax + aifa * PAR)
        den = (Pmax + aifa * PAR * torch.exp(-k * LAI))
        ratio = (num + eps) / (den + eps)
        gppmax = (Pmax / k) * torch.log(ratio)

        gppm = gppmax * ft * fw * 12.0
        gppd = gppm * (3600.0 / 1_000_000.0) * dayl * 12.0
        return gppd


    # def compute_GPP(self, Cf, PAR, dayl, ft, fw, p10):
    #     """
    #     先算一遍 ACM 版 GPP，再让 NN 给一个 [-α, +α] 的相对修正因子
    #     """
    #     # ---------- 1) 先算 ACM 原版 ----------
    #     LAI = Cf * p10
    #     Pmax, k, aifa = self.Pmax, self.k, self.aifa

    #     eps = 1e-12
    #     num = (Pmax + aifa * PAR)
    #     den = (Pmax + aifa * PAR * torch.exp(-k * LAI))
    #     ratio = (num + eps) / (den + eps)
    #     gppmax = (Pmax / k) * torch.log(ratio)

    #     gppm = gppmax * ft * fw * 12.0
    #     gppd_acm = gppm * (3600.0 / 1_000_000.0) * dayl * 12.0   # [B,T]

    #     # ---------- 2) 构造 NN 的输入特征 ----------
    #     #   用物理上有意义的量，让 NN 只学“修正关系”
    #     LAI = Cf * p10
    #     # dayl 在 forward 里已经被 _ensure_dayl_shape 处理成 [B,T]
    #     feat_list = [LAI, PAR, ft, fw, dayl]    # 每个都是 [B,T]
    #     x = torch.stack(feat_list, dim=-1)      # [B,T,5]

    #     B, T, _ = x.shape
    #     x_flat = x.reshape(B * T, 5)

    #     # ---------- 3) NN 输出一个小的相对修正因子 ----------
    #     # tanh ∈ (-1,1)，再乘一个缩放系数 alpha 控制修正幅度
    #     alpha = 0.0   # 例如最多 ±30% 修正，后面可以调参
    #     corr = torch.tanh(self.gpp_corr_net(x_flat)).reshape(B, T)  # [B,T]

    #     # ---------- 4) 应用修正 ----------
    #     gppd = gppd_acm * (1.0 + alpha * corr)

    #     # 确保 GPP 不为负
    #     gppd = torch.clamp(gppd, min=0.0)

    #     return gppd

    def forward(self, outputs, dayl=None):

        assert outputs.ndim == 3 and outputs.shape[-1] == 8, "outputs must be [B,T,8]"
        B, T, _ = outputs.shape
        # print(outputs.shape)
        device, dtype = outputs.device, outputs.dtype

        dayl = self._ensure_dayl_shape(dayl, B, T, device, dtype)

        Ta  = outputs[..., 0]
        PAR = outputs[..., 1]
        SWC = outputs[..., 2]

        Cf   = outputs[..., 3]
        Cw   = outputs[..., 4]
        Cr   = outputs[..., 5]
        Clit = outputs[..., 6]
        Csom = outputs[..., 7]
        # # 打印前5个值
        # print("Cf after softplus (first 5 values):")
        # print(Cf[:5])
        # # Keep pools non-negative
        # Cf   = F.softplus(Cf)
        # Cw   = F.softplus(Cw)
        # Cr   = F.softplus(Cr)
        # Clit = F.softplus(Clit)
        # Csom = F.softplus(Csom)

        base_Csom = 8055
        base_LITTERFALL = 369.845
        base_CW = 8951
        base_CR = 354
        base_CF = 335

        # 从 outputs 中提取原始值，并加上对应的 base 值
        Cf = outputs[..., 3] + base_CF
        Cw = outputs[..., 4] + base_CW
        Cr = outputs[..., 5] + base_CR
        Clit = outputs[..., 6] + base_LITTERFALL
        Csom = outputs[..., 7] + base_Csom

        # p0..p10
        p = self.params().to(device=device, dtype=dtype)
        p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10 = p

        fw = self.compute_fw(SWC)
        ft = self.compute_ft(Ta)
        Trate = self.compute_Trate(Ta, p9)

        # Fluxes
        GPP = self.compute_GPP(Cf, PAR, dayl, ft, fw, p10)
        Ra  = p1 * GPP
        NPP = GPP - Ra

        Af = (GPP - Ra) * p2
        Ar = p3 * (GPP - Ra - Af)
        Aw = GPP - Ra - Af - Ar

        Lf = p4 * Cf
        Lw = p5 * Cw
        Lr = p6 * Cr

        Rh1 = Trate * p7 * Clit
        Rh2 = Trate * p8 * Csom
        Rh  = Rh1 + Rh2

        NEP = GPP - Ra - Rh

        # Physical constraint: next-step residuals
        if T < 2:
            violation = torch.zeros((), device=device, dtype=dtype)
            pools_next = (Cf[:, :0], Cw[:, :0], Cr[:, :0], Clit[:, :0], Csom[:, :0])
        else:
            Cf_t, Cw_t, Cr_t, Clit_t, Csom_t = Cf[:, :-1], Cw[:, :-1], Cr[:, :-1], Clit[:, :-1], Csom[:, :-1]
            Af_t, Aw_t, Ar_t, Tr_t = Af[:, :-1], Aw[:, :-1], Ar[:, :-1], Trate[:, :-1]

            # DALEC_ACM update equations
            Cf_next_dal = Cf_t + Af_t - p4 * Cf_t
            Cw_next_dal = Cw_t + Aw_t - p5 * Cw_t
            Cr_next_dal = Cr_t + Ar_t - p6 * Cr_t
            Clit_next_dal = Clit_t + p4 * Cf_t + p6 * Cr_t - Tr_t * p7 * Clit_t - Tr_t * p0 * Clit_t
            Csom_next_dal = Csom_t + p5 * Cw_t + Tr_t * p0 * Clit_t - Tr_t * p8 * Csom_t

            # # # compare with predicted t+1 pools
            Rf   = Cf[:, 1:]   - Cf_next_dal
            Rw   = Cw[:, 1:]   - Cw_next_dal
            Rr   = Cr[:, 1:]   - Cr_next_dal
            Rlit = Clit[:, 1:] - Clit_next_dal
            Rsom = Csom[:, 1:] - Csom_next_dal

            per_t = (Rf**2 + Rw**2 + Rr**2 + Rlit**2 + Rsom**2)
            # print("Rf", Rf)
            # print("Rw", Rw)
            # print("Rr", Rr)
            # print("Rlit", Rlit)
            # print("Rsom", Rsom)


            if self.reduction == "mean":
                violation = per_t.mean()
                # print("violation", violation)
            else:
                violation = per_t.mean(dim=1)  # [B]

            pools_next = (Cf_next_dal, Cw_next_dal, Cr_next_dal, Clit_next_dal, Csom_next_dal)

        return {
            "GPP": GPP,
            "Ra": Ra,
            "Rh": Rh,
            "NPP": NPP,
            "NEP": NEP,
            "violation": violation,
            "pools_next_dal": pools_next,
            "params_p": {
                "p0": p0, "p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5,
                "p6": p6, "p7": p7, "p8": p8, "p9": p9, "p10": p10
            }
        }


def calculate_metrics(outputs, dayl, physics_model):
    """
    outputs: [B,T,8] = [Ta, PAR, SWC, Cf, Cw, Cr, Clit, Csom]
    dayl: [B,T] or [T] or scalar
    """
    assert outputs.ndim == 3 and outputs.shape[-1] == 8, "outputs must be [B,T,8]"
    phys_out = physics_model(outputs=outputs, dayl=dayl)
    # print(outputs.shape)
    GPP = phys_out["GPP"]
    NPP = phys_out["NPP"]
    NEP = phys_out["NEP"]
    violation = phys_out["violation"]
    return GPP, NPP, NEP, violation, phys_out["params_p"]


# -------------------------
# Example usage (no training loop, just forward)
if __name__ == "__main__":
    B, T = 2, 10
    device = torch.device("cpu")

    # outputs[B,T,8] : [Ta, PAR, SWC, Cf, Cw, Cr, Clit, Csom]
    outputs = torch.randn(B, T, 8, device=device)

    # (debug only) fill drivers with plausible ranges
    outputs[..., 0] = 15 + 5 * torch.randn(B, T, device=device)        # Ta
    outputs[..., 1] = 400 + 50 * torch.randn(B, T, device=device)      # PAR
    outputs[..., 2] = 0.2 + 0.02 * torch.randn(B, T, device=device)    # SWC

    # day length
    dayl = torch.full((B, T), 12.0, device=device)

    physics = DALEC_ACM_Physics(reduction="mean").to(device)
    out = physics(outputs, dayl=dayl)

    print("NEP shape:", out["NEP"].shape)
    print("GPP shape:", out["GPP"].shape)
    print("Violation:", out["violation"].item() if out["violation"].ndim == 0 else out["violation"])
    print("Learned p9:", out["params_p"]["p9"].item())
