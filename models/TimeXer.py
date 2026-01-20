import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted, PositionalEmbedding
import numpy as np


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class EnEmbedding(nn.Module):
    def __init__(self, n_vars, d_model, patch_len, dropout):
        super(EnEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len

        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        self.position_embedding = PositionalEmbedding(d_model)
        

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # do patching
        # n_vars = x.shape[1]
        # glb = self.glb_token.repeat((x.shape[0], 1, 1, 1))
         # x: [B, n_vars, seq_len]
        B, n_vars, _ = x.shape
        # 1. 动态生成 glb，保证变量维与当前输入一致
        glb = self.glb_token[:, :n_vars, :, :]        # 若 glb_token 足够大
        # 如果 glb_token 只有 1 个变量，也可以直接 repeat
        # glb = self.glb_token.repeat(1, n_vars, 1, 1)
        glb = glb.repeat(B, 1, 1, 1)                  # [B, n_vars, 1, d_model]


        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # Input encoding
        x = self.value_embedding(x) + self.position_embedding(x)
        x = torch.reshape(x, (-1, n_vars, x.shape[-2], x.shape[-1]))
        x = torch.cat([x, glb], dim=2)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        return self.dropout(x), n_vars


class Encoder(nn.Module):
    def __init__(self, layers, norm_layer=None, projection=None):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask, tau=tau, delta=delta)

        if self.norm is not None:
            x = self.norm(x)

        if self.projection is not None:
            x = self.projection(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        B, L, D = cross.shape
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask,
            tau=tau, delta=None
        )[0])
        x = self.norm1(x)

        x_glb_ori = x[:, -1, :].unsqueeze(1)
        x_glb = torch.reshape(x_glb_ori, (B, -1, D))
        x_glb_attn = self.dropout(self.cross_attention(
            x_glb, cross, cross,
            attn_mask=cross_mask,
            tau=tau, delta=delta
        )[0])
        x_glb_attn = torch.reshape(x_glb_attn,
                                   (x_glb_attn.shape[0] * x_glb_attn.shape[1], x_glb_attn.shape[2])).unsqueeze(1)
        x_glb = x_glb_ori + x_glb_attn
        x_glb = self.norm2(x_glb)

        y = x = torch.cat([x[:, :-1, :], x_glb], dim=1)

        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.features = configs.features
        self.forcast_v = configs.forcast_v
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = configs.use_norm
        self.patch_len = configs.patch_len
        self.patch_num = int(configs.seq_len // configs.patch_len)
        self.n_vars = 1 if configs.features == 'MS' else configs.enc_in
        # Embedding
        self.en_embedding = EnEmbedding(self.n_vars, configs.d_model, self.patch_len, configs.dropout)

        self.ex_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                   configs.dropout)

        self.new_var_embed = EnEmbedding(6, configs.d_model, self.patch_len, configs.dropout)
        self.pool_res_head = nn.Sequential(
    nn.Linear(configs.d_model, 128),
    nn.GELU(),
    nn.Linear(128, 5 * self.pred_len)
)
        self.pool_res_scale = 0.2

        # Encoder-only architecture
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.head_nf = configs.d_model * (self.patch_num + 1)
        self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                head_dropout=configs.dropout)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            # Normalization from Non-stationary Transformer
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape

        en_embed, n_vars = self.en_embedding(x_enc[:, :, -1].unsqueeze(-1).permute(0, 2, 1))
        ex_embed = self.ex_embedding(x_enc[:, :, :-1], x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            # De-Normalization from Non-stationary Transformer
            dec_out = dec_out * (stdev[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out

    def forecast_dalec_v2(self,
                   x_enc,
                   x_mark_enc,
                   x_dec,
                   x_mark_dec,
                   target_indices=[0, 3]
                   ):
        """
        DALEC 特定预测逻辑：
        - encoder 端：使用全部“驱动变量” Ta, PAR, RH, SWC, nep（共 5 个）做时序建模
        - head 端：在通道维上扩展到 8 个目标：
            2 个已有：Ta, SWC（target_indices = [0,3]）
            6 个新增：cf, cw, cr, clit, csom, gpp
        最终输出形状 [bs, pred_len, 8]
        """

        # ---------- 1. 归一化（对所有输入变量） ----------
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()  # [bs, 1, n_in_vars]
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            )  # [bs, 1, n_in_vars]
            x_enc = (x_enc - means) / stdev

        bs, seq_len, n_in_vars = x_enc.shape

        # ---------- 2. 选出“驱动变量”做 patch+embedding ----------
        en_embed, n_vars = self.en_embedding(
            x_enc.permute(0, 2, 1)
        )                                                      # [bs*5, patch_num+1, d_model]
        # 这里 n_vars == len(driver_indices) == 5

        # ---------- 3. 辅助特征（仍然使用所有原始变量） ----------
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)        # [bs, seq_len, d_model]

        # ---------- 4. Encoder 编码 ----------
        enc_out = self.encoder(en_embed, ex_embed)             # [bs*5, Lp, d_model]
        enc_out = enc_out.view(bs, n_vars, enc_out.shape[1], enc_out.shape[2])
        # enc_out: [bs, 5, Lp, d_model]
        enc_out = enc_out.permute(0, 1, 3, 2)
        # enc_out: [bs, 5, d_model, Lp]  —— 5 个驱动变量的时序表征

        # ---------- 5. head 阶段在通道维扩展到 8 个目标 ----------
        n_target_orig = len(target_indices)    # 这里是 2（Ta, SWC）
        n_new = 6                              # 新增 6 个碳库相关变量
        n_total_target = n_target_orig + n_new # 最终 8 个输出通道

        pad_len = n_total_target - n_vars      # 从 5 维表征扩展到 8 通道
        if pad_len > 0:
            # F.pad 的 6 个参数对应 last_dim, 3rd_dim, channel_dim：
            # (pad_lastdim_left, pad_lastdim_right,
            #  pad_3rd_left, pad_3rd_right,
            #  pad_channel_left, pad_channel_right)
            enc_out = F.pad(enc_out, (0, 0, 0, 0, 0, pad_len))
            # enc_out: [bs, 8, d_model, Lp]
            # 前 5 个通道：Ta, PAR, RH, SWC, nep 的 encoder 表征
            # 后 3 个通道：零占位，由 head 学出对应的 3 个输出（与 6 个新增变量映射关系你可以在 loss / 解释时约定）

        # 用已有的 FlattenHead 直接做预测：
        dec_out = self.head(enc_out)           # [bs, 8, pred_len]
        dec_out = dec_out.permute(0, 2, 1)     # [bs, pred_len, 8]

        # ---------- 6. 反归一化 ----------
        if self.use_norm:
            # 只对“需要恢复到物理量尺度”的变量进行反归一化：
            # 这里 target_indices = [0, 3] 对应 Ta, SWC
            means_orig = means[:, 0, target_indices].unsqueeze(1)   # [bs, 1, 2]
            stdev_orig = stdev[:, 0, target_indices].unsqueeze(1)   # [bs, 1, 2]

            # 对 6 个新增变量，默认 mean=0, std=1（如果你有真实统计量可以在这里替换）
            means_new = torch.zeros(bs, 1, n_new, device=x_enc.device)  # [bs, 1, 6]
            stdev_new = torch.ones(bs, 1, n_new, device=x_enc.device)   # [bs, 1, 6]

            means_total = torch.cat([means_orig, means_new], dim=-1)    # [bs, 1, 8]
            stdev_total = torch.cat([stdev_orig, stdev_new], dim=-1)    # [bs, 1, 8]

            dec_out = dec_out * stdev_total + means_total               # [bs, pred_len, 8]

        return dec_out

    def forecast_multi(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            # Normalization from Non-stationary Transformer
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape

        en_embed, n_vars = self.en_embedding(x_enc.permute(0, 2, 1))
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # z: [bs x nvars x d_model x patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            # De-Normalization from Non-stationary Transformer
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out


    def forecast_dalec1(self, x_enc, x_mark_enc, x_dec, x_mark_dec, target_indices=[0,3]):
        """
        Args:
            x_enc: 输入序列，维度 [bs, seq_len, n_vars]
            x_mark_enc: 输入时间特征，维度 [bs, seq_len, n_mark]
            x_dec: 解码器输入（若需）
            x_mark_dec: 解码器时间特征（若需）
            target_indices: 原有变量中需预测的索引列表，如 [0,1] 表示预测第0、1个原有变量
        """
        n_target_orig = len(target_indices)  # 原有变量中需预测的数量
        n_total_target = 6 + n_target_orig   # 总预测变量数：6新变量 + 指定原有变量
        
        if self.use_norm:
            # 对输入变量归一化（保留原有逻辑，后续按需提取指定变量的统计量）
            means = x_enc.mean(1, keepdim=True).detach()  # [bs, 1, n_vars]
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)  # [bs, 1, n_vars]
            x_enc = x_enc - means
            x_enc = x_enc / stdev

        bs, seq_len, n_vars = x_enc.shape

        # 1. 构建目标嵌入：原有指定变量嵌入 + 6个新变量嵌入
        # - 提取原有指定变量的序列
        x_orig_target = x_enc[:, :, target_indices]  # [bs, seq_len, n_target_orig]
        # - 原有指定变量的嵌入（复用en_embedding逻辑）
        orig_embed, _ = self.en_embedding(x_orig_target.permute(0, 2, 1))  # [bs, n_target_orig, seq_len, d_model]
        # --------- 新变量嵌入 ---------
        dummy_new = torch.zeros(bs, 6, seq_len, device=x_enc.device)   # [bs,6,seq_len]
        new_embed, _ = self.new_var_embed(dummy_new)                   # [bs*6, patch_num+1, d_model]
        # 把 batch 和变量维拆回来
        new_embed = new_embed.view(bs, 6, -1, new_embed.shape[-1])     # [bs, 6, patch_num+1, d_model]
        # 与 orig_embed 保持一致：[bs, n_vars, seq_len, d_model]  
        # 这里 seq_len 维用 mean 压缩掉 patch 即可
        new_embed = new_embed.mean(dim=2)                              # [bs, 6, d_model]
        # 再扩一维冒充“seq_len”维，保持 4-D 格式与 orig_embed 相同
        new_embed = new_embed.unsqueeze(2).expand(-1, -1, orig_embed.shape[2], -1)
        # 现在 new_embed 形状 = [bs, 6, seq_len, d_model]，可直接 cat
        # - 拼接：原有指定变量嵌入 + 新变量嵌入
        en_embed = torch.cat([orig_embed, new_embed], dim=1)  # [bs, n_total_target, seq_len, d_model]

        # 2. 所有输入变量作为辅助特征输入ex_embedding
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)  # [bs, seq_len, n_vars, d_model]（假设输出维度适配）

        # 3. 编码器处理
        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = torch.reshape(enc_out, (-1, n_total_target, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)  # [bs, n_total_target, d_model, patch_num]

        # 4. 输出层：适配总预测变量数
        dec_out = self.head_dalec(enc_out)  # [bs, n_total_target, pred_len]
        dec_out = dec_out.permute(0, 2, 1)  # [bs, pred_len, n_total_target]

        if self.use_norm:
            # 反归一化：原有指定变量用对应统计量，新变量用预设或单独统计量
            # - 提取原有指定变量的means/stdev
            means_orig = means[:, 0, target_indices].unsqueeze(1)  # [bs, 1, n_target_orig]
            stdev_orig = stdev[:, 0, target_indices].unsqueeze(1)  # [bs, 1, n_target_orig]
            # - 新变量的统计量（若有，可替换为self.new_vars_means/stdev）
            means_new = torch.zeros(bs, 1, 6, device=x_enc.device)  # 示例：新变量均值初始为0，需根据实际调整
            stdev_new = torch.ones(bs, 1, 6, device=x_enc.device)   # 示例：新变量标准差初始为1
            # - 拼接统计量
            means_total = torch.cat([means_orig, means_new], dim=-1)  # [bs, 1, n_total_target]
            stdev_total = torch.cat([stdev_orig, stdev_new], dim=-1)  # [bs, 1, n_total_target]
            # - 反归一化
            dec_out = dec_out * stdev_total
            dec_out = dec_out + means_total

        return dec_out


    def forecast_dalec(self, x_enc, x_mark_enc, x_dec, x_mark_dec, target_indices=[0, 3]):
        """
        仅对原有指定变量做嵌入 & 编码；
        输出层一次性预测：指定原有变量 + 6 个新变量。
        """
        n_target_orig = len(target_indices)
        n_total_target = n_target_orig + 6          # 最终要预测的变量数

        # ---------- 1. 归一化 ----------
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()  # [bs, 1, n_vars]
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = (x_enc - means) / stdev

        bs, seq_len, _ = x_enc.shape

        # ---------- 2. 仅对指定原有变量做 patch+嵌入 ----------
        x_orig = x_enc[:, :, target_indices]                        # [bs, seq_len, n_target_orig]
        en_embed, n_vars = self.en_embedding(x_orig.permute(0, 2, 1))  # 输入: [bs, n_target_orig, seq_len]

        # ---------- 3. 辅助特征（全部变量） ----------
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)             # [bs, seq_len, d_model]

        # ---------- 4. 编码 ----------
        enc_out = self.encoder(en_embed, ex_embed)                  # [bs*n_target_orig, Lp, d_model]
        enc_out = enc_out.view(bs, n_target_orig, enc_out.shape[1], enc_out.shape[2])
        enc_out = enc_out.permute(0, 1, 3, 2)                       # [bs, n_target_orig, d_model, Lp]

        # ---------- 5. pad 通道维，为 6 个新变量预留位置 ----------
        pad_len = n_total_target - n_target_orig
        if pad_len > 0:
            enc_out = F.pad(enc_out, (0, 0, 0, 0, 0, pad_len))      # [bs, n_total_target, d_model, Lp]

        # ---------- 6. 直接复用已有 head ----------
        dec_out = self.head(enc_out)                                # [bs, n_total_target, pred_len]
        dec_out = dec_out.permute(0, 2, 1)                          # [bs, pred_len, n_total_target]

        # ---------- 7. 反归一化 ----------
        if self.use_norm:
            # 原有指定变量的统计量
            means_orig = means[:, 0, target_indices].unsqueeze(1)   # [bs, 1, n_target_orig]
            stdev_orig = stdev[:, 0, target_indices].unsqueeze(1)

            # 新变量的统计量（可按需要改成真实值）
            means_new = torch.zeros(bs, 1, 6, device=x_enc.device)
            stdev_new = torch.ones(bs, 1, 6, device=x_enc.device)

            means_total = torch.cat([means_orig, means_new], dim=-1)  # [bs, 1, n_total_target]
            stdev_total = torch.cat([stdev_orig, stdev_new], dim=-1)

            dec_out = dec_out * stdev_total + means_total

        return dec_out

    def forecast_dalec_v3(self, x_enc, x_mark_enc, x_dec, x_mark_dec, target_indices=[0,1,3]):
        """
        仅对原有指定变量做嵌入 & 编码；
        输出层一次性预测：指定原有变量 + 6 个新变量。
        """
        n_target_orig = len(target_indices)
        n_total_target = n_target_orig + 5          # 最终要预测的变量数

        # ---------- 1. 归一化 ----------
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()  # [bs, 1, n_vars]
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = (x_enc - means) / stdev

        bs, seq_len, _ = x_enc.shape

        # ---------- 2. 仅对指定原有变量做 patch+嵌入 ----------
        x_orig = x_enc[:, :, target_indices]                        # [bs, seq_len, n_target_orig]
        en_embed, n_vars = self.en_embedding(x_orig.permute(0, 2, 1))  # 输入: [bs, n_target_orig, seq_len]

        # ---------- 3. 辅助特征（全部变量） ----------
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)             # [bs, seq_len, d_model]

        # ---------- 4. 编码 ----------
        enc_out = self.encoder(en_embed, ex_embed)                  # [bs*n_target_orig, Lp, d_model]
        enc_out = enc_out.view(bs, n_target_orig, enc_out.shape[1], enc_out.shape[2])
        enc_out = enc_out.permute(0, 1, 3, 2)                       # [bs, n_target_orig, d_model, Lp]

        # ---------- 5. pad 通道维，为 6 个新变量预留位置 ----------
        pad_len = n_total_target - n_target_orig
        if pad_len > 0:
            enc_out = F.pad(enc_out, (0, 0, 0, 0, 0, pad_len))      # [bs, n_total_target, d_model, Lp]

        # ---------- 6. 直接复用已有 head ----------
        dec_out = self.head(enc_out)                                # [bs, n_total_target, pred_len]
        dec_out = dec_out.permute(0, 2, 1)                          # [bs, pred_len, n_total_target]

        return dec_out

    def forecast_dalec_v4(self, x_enc, x_mark_enc, x_dec, x_mark_dec, target_indices=[0,1,3]):
        """
        仅对原有指定变量做嵌入 & 编码；
        输出层一次性预测：指定原有变量 + 6 个新变量。
        """
        n_target_orig = len(target_indices)
        n_total_target = n_target_orig + 5          # 最终要预测的变量数

        # ---------- 1. 归一化 ----------
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()  # [bs, 1, n_vars]
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = (x_enc - means) / stdev

        bs, seq_len, _ = x_enc.shape

        # ---------- 2. 仅对指定原有变量做 patch+嵌入 ----------
        x_orig = x_enc[:, :, target_indices]                        # [bs, seq_len, n_target_orig]
        en_embed, n_vars = self.en_embedding(x_orig.permute(0, 2, 1))  # 输入: [bs, n_target_orig, seq_len]

        # ---------- 3. 辅助特征（全部变量） ----------
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)             # [bs, seq_len, d_model]

        # ---------- 4. 编码 ----------
        enc_out = self.encoder(en_embed, ex_embed)                  # [bs*n_target_orig, Lp, d_model]
        enc_out = enc_out.view(bs, n_target_orig, enc_out.shape[1], enc_out.shape[2])
        enc_out = enc_out.permute(0, 1, 3, 2)                       # [bs, n_target_orig, d_model, Lp]

        # ---------- 5. pad 通道维，为 6 个新变量预留位置 ----------
        pad_len = n_total_target - n_target_orig
        if pad_len > 0:
            enc_out = F.pad(enc_out, (0, 0, 0, 0, 0, pad_len))      # [bs, n_total_target, d_model, Lp]

        # ---------- 6. 直接复用已有 head ----------
        dec_out = self.head(enc_out)                                # [bs, n_total_target, pred_len]
        dec_out = dec_out.permute(0, 2, 1)                          # [bs, pred_len, n_total_target]

        # # ---------- 7. 反归一化 ----------
        # if self.use_norm:
        #     # 原有指定变量的统计量
        #     means_orig = means[:, 0, target_indices].unsqueeze(1)   # [bs, 1, n_target_orig]
        #     stdev_orig = stdev[:, 0, target_indices].unsqueeze(1)

        #     # 新变量的统计量（可按需要改成真实值）
        #     means_new = torch.zeros(bs, 1, 6, device=x_enc.device)
        #     stdev_new = torch.ones(bs, 1, 6, device=x_enc.device)

        #     means_total = torch.cat([means_orig, means_new], dim=-1)  # [bs, 1, n_total_target]
        #     stdev_total = torch.cat([stdev_orig, stdev_new], dim=-1)
        #     print("dec_out", dec_out.shape)
        #     print("stdev_total", stdev_total.shape)
        #     print("means_total", means_total.shape)
        #     dec_out = dec_out * stdev_total + means_total


        return dec_out
    
    def forecast_dalec_v5(self,  x_enc, x_mark_enc, x_dec, x_mark_dec, target_indices=[0,1,3]):
        """
        Returns:
            outputs: Tensor [B, pred_len, 8]
                    [:, :, 0:3]  -> predicted meteorological drivers
                    [:, :, 3:8]  -> predicted carbon pool residuals
        """
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            )
            x_enc = x_enc / stdev

        en_embed, n_vars = self.en_embedding(x_enc.permute(0, 2, 1))
        ex_embed = self.ex_embedding(x_enc[:, :, :-1], x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)

        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1])
        )
        enc_out = enc_out.permute(0, 1, 3, 2)
        # enc_out: [B, n_vars, d_model, patch_num]

        met_out = self.head(enc_out)       # [B, n_vars, pred_len]

        enc_feat = enc_out.mean(dim=1).mean(dim=-1)
        pool_res = self.pool_res_head(enc_feat) # [B, n_vars, pred_len]
        res = self.pool_res_head(enc_feat)      # [B, 5 * pred_len]
        res = res.view(met_out.shape[0], 5, self.pred_len)   
        
        met_out = met_out.permute(0, 2, 1)       # [B, pred_len, 3]
        pool_res = res.permute(0, 2, 1)     # [B, pred_len, 5]
        assert torch.isfinite(pool_res).all(), \
            f"pool_res has NaN or Inf: {pool_res.min()} {pool_res.max()}"

        if self.use_norm:
            # De-Normalization from Non-stationary Transformer
            met_out = met_out * (stdev[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1))
            met_out = met_out + (means[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1))

        met_out = met_out[:, :, target_indices]   
        # ------------------------------------------------------------
        # 5. Optional: constrain residual scale (强烈建议)
        # ------------------------------------------------------------
        # 碳库残差通常是“小幅调整”，建议限制在一个合理范围
        # ±20% baseline 或经验值
        # if hasattr(self, "pool_res_scale"):
            # pool_res = self.pool_res_scale * torch.tanh(pool_res)

        # ------------------------------------------------------------
        # 6. Concatenate outputs
        # ------------------------------------------------------------
        
        assert pool_res.dtype.is_floating_point, \
            f"pool_res dtype is {pool_res.dtype}"
        outputs = torch.cat([met_out, pool_res], dim=-1)
        # outputs: [B, pred_len, 8]

        return outputs

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast' or self.task_name == 'Dalec'or self.task_name =='Dalec_noR':
            if self.task_name =='Dalec' or self.task_name =='Dalec_noR':
                if self.forcast_v == 1:
                    print("1")
                    dec_out = self.forecast_dalec(x_enc, x_mark_enc, x_dec, x_mark_dec)
                    return dec_out[:, -self.pred_len:, :]  # [B, L, D]
                elif self.forcast_v == 2:
                    dec_out = self.forecast_dalec_v2(x_enc, x_mark_enc, x_dec, x_mark_dec)
                    return dec_out[:, -self.pred_len:, :]  # [B, L, D]
                elif self.forcast_v == 3:
                    dec_out = self.forecast_dalec_v3(x_enc, x_mark_enc, x_dec, x_mark_dec)
                    return dec_out[:, -self.pred_len:, :]  # [B, L, D]
                elif self.forcast_v == 4:
                    # print("4")
                    dec_out = self.forecast_dalec_v4(x_enc, x_mark_enc, x_dec, x_mark_dec)
                    return dec_out[:, -self.pred_len:, :]  # [B, L, D]
                elif self.forcast_v == 5:
                    dec_out = self.forecast_dalec_v5(x_enc, x_mark_enc, x_dec, x_mark_dec)
                    return dec_out[:, -self.pred_len:, :]  # [B, L, D]
            elif self.features == 'M':
                dec_out = self.forecast_multi(x_enc, x_mark_enc, x_dec, x_mark_dec)
                return dec_out[:, -self.pred_len:, :]  # [B, L, D]
            else:
                dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
                return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        else:
            return None