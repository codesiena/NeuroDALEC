import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
import numpy as np


class Model(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2310.06625
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.forcast_v = configs.forcast_v
        # Embedding
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        # Decoder
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast' or self.task_name=='Dalec' or self.task_name=='Dalec_noR':
            self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)
        if self.task_name == 'imputation':
            self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)
        if self.task_name == 'anomaly_detection':
            self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)
        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(configs.d_model * configs.enc_in, configs.num_class)

        if self.forcast_v == 3:
            # 从一个全局表征 [B, d_model] 直接预测
            self.forecast_v3_head = nn.Linear(
                configs.d_model,
                self.pred_len * 8,
                bias=True,
            )

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, _, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, L, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        return dec_out

    def anomaly_detection(self, x_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, L, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        return dec_out

    def classification(self, x_enc, x_mark_enc):
        # Embedding
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        # Output
        output = self.act(enc_out)  # the output transformer encoder/decoder embeddings don't include non-linearity
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)  # (batch_size, c_in * d_model)
        output = self.projection(output)  # (batch_size, num_classes)
        return output

    def forecast_dalec_v3(self, x_enc, x_mark_enc, x_dec, x_mark_dec, target_indices=[0,1,3]):
        """
        仅对原有指定变量做嵌入 & 编码；
        输出层一次性预测：指定原有变量 + 5 个新变量。
        """
        n_target_orig = len(target_indices)
        n_total_target = n_target_orig + 5          # 最终要预测的变量数

        means = x_enc.mean(1, keepdim=True).detach()  # [bs, 1, n_vars]
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = (x_enc - means) / stdev

        bs, seq_len, _ = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        enc_pool = enc_out.mean(dim=1)  # [B, d_model]

        # 线性层输出: [B, pred_len * n_total_target] -> reshape
        dec_out = self.forecast_v3_head(enc_pool)    # [B, pred_len * n_total_target]
        dec_out = dec_out.view(-1, self.pred_len, n_total_target)  # [B, pred_len, n_total_target]

        # ---- 5. 对前 n_target_orig 个原变量做反标准化，其余新变量保持网络原始尺度 ----
        dec_orig = dec_out[:, :, :n_target_orig]     # [B, pred_len, n_target_orig]
        dec_new  = dec_out[:, :, n_target_orig:]     # [B, pred_len, n_extra_vars]

        # # 反标准化：用 x_sub 的 mean/std
        # dec_orig = dec_orig * (stdev[:, 0, :].unsqueeze(1)) + (means[:, 0, :].unsqueeze(1))
        # dec_out  = torch.cat([dec_orig, dec_new], dim=-1)  # [B, pred_len, n_total_target]

        return dec_out
    

    def forecast_dalec_v4(self, x_enc, x_mark_enc, x_dec, x_mark_dec, target_indices=[0,1,3]):
        """
        仅对原有指定变量做嵌入 & 编码；
        输出层一次性预测：指定原有变量 + 6 个新变量。
        """
        n_target_orig = len(target_indices)
        n_total_target = n_target_orig + 5          # 最终要预测的变量数

        # ---------- 1. 归一化 ----------
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev
        bs, _, N = x_enc.shape


        enc_out = self.enc_embedding(x_enc, x_mark_enc) 
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        # print(f"encout{enc_out.shape}")
        # enc_out = enc_out.view(bs, n_target_orig, enc_out.shape[1], enc_out.shape[2])
        # enc_out = enc_out.permute(0, 1, 3, 2)                       # [bs, n_target_orig, d_model, Lp]

        # ---------- 5. pad 通道维，为 6 个新变量预留位置 ----------
        pad_len = n_total_target - n_target_orig
        if pad_len > 0:
            enc_out = F.pad(enc_out, (0, 0, 0, pad_len, 0, 0))

        # ---------- 6. 直接复用已有 head ----------
        dec_out= self.projection(enc_out).permute(0, 2, 1)[:, :, :n_total_target]                                                 

        return dec_out


    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
            if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
                dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
                return dec_out[:, -self.pred_len:, :]  # [B, L, D]
            if self.task_name =='Dalec' or self.task_name =='Dalec_noR':
                if self.forcast_v == 4:
                    # print("4")
                    dec_out = self.forecast_dalec_v4(x_enc, x_mark_enc, x_dec, x_mark_dec)
                    return dec_out[:, -self.pred_len:, :]  # [B, L, D]
            if self.task_name == 'imputation':
                dec_out = self.imputation(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
                return dec_out  # [B, L, D]
            if self.task_name == 'anomaly_detection':
                dec_out = self.anomaly_detection(x_enc)
                return dec_out  # [B, L, D]
            if self.task_name == 'classification':
                dec_out = self.classification(x_enc, x_mark_enc)
                return dec_out  # [B, N]
        
