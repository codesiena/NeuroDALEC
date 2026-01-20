from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual,metric_with_r2

from dalecnn.dalectonghuav2 import calculate_metrics,DALEC_ACM_Physics
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import copy
import csv
warnings.filterwarnings('ignore')



class ResidualHead(nn.Module):
    """
    Small-capacity NEP residual head that only consumes meteorological drivers.
    """
    def __init__(self, input_dim=3, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        # x: [B, T, input_dim]
        return self.net(x)


class Exp_Long_Term_Forecast_Dalec(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast_Dalec, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        # ✅ 新增：构建 DALEC 物理模块（只建一次）
        self.physics_model = DALEC_ACM_Physics(reduction="mean").float()
        self.residual_head = ResidualHead(input_dim=3, hidden_dim=self.args.residual_hidden).float()

        if self.args.use_gpu:
            model = model.to(self.device)
            self.physics_model = self.physics_model.to(self.device)
            self.residual_head = self.residual_head.to(self.device)

        # ⚠️ 注意：只对 TimeXer 做 DataParallel
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)

        return model


    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    # def _select_optimizer(self):
    #     model_optim = torch.optim.Adam(
    # [
    #     {"params": self.model.parameters(), "lr": self.args.learning_rate},
    #     {"params": self.physics_model.parameters(), "lr": self.args.p_learning_rate },
    # ]
    def _select_optimizer(self):
        """
        分层优化策略：根据DALEC参数的生态学特性分组优化
        
        参数分组依据：
        - fast_turnover: 叶/木/根凋落率 (p4, p5, p6) - 影响短期碳通量
        - slow_decomp: 分解率 (p0, p7, p8) - 影响长期碳积累
        - allocation: NPP分配比例 (p2, p3) - 决定碳分配模式
        - physiology: 自养呼吸 (p1) - 生理约束强
        - temperature: 温度敏感性 (p9) - 物理约束强
        - lai: 叶面积参数 (p10) - 影响光合作用
        """
        
        # 获取物理参数的原始Parameter (z)
        physics_params = self.physics_model.params
        
        # 定义参数分组及其学习率倍数
        param_groups_config = {
            'fast_turnover': {
                'indices': [4, 5, 6],  # p4, p5, p6
                'lr_multiplier': 5.0,   # 高学习率：这些参数对短期动态敏感
                'weight_decay': 1e-4,
                'description': '叶/木/根凋落率'
            },
            'slow_decomp': {
                'indices': [0, 7, 8],  # p0, p7, p8
                'lr_multiplier': 0.5,   # 低学习率：长期过程，需要稳定学习
                'weight_decay': 1e-3,
                'description': '凋落物和土壤分解率'
            },
            'allocation': {
                'indices': [2, 3],     # p2, p3
                'lr_multiplier': 2.0,
                'weight_decay': 5e-4,
                'description': 'NPP分配比例'
            },
            'physiology': {
                'indices': [1],        # p1
                'lr_multiplier': 1.0,   # 标准学习率
                'weight_decay': 1e-3,
                'description': '自养呼吸比例 (Ra/GPP)'
            },
            'temperature': {
                'indices': [9],        # p9
                'lr_multiplier': 0.2,   # 最低学习率：有强物理约束 (Q10)
                'weight_decay': 1e-2,
                'description': '温度敏感性系数'
            },
            'lai': {
                'indices': [10],       # p10
                'lr_multiplier': 1.5,
                'weight_decay': 5e-4,
                'description': '比叶面积 (LMA)'
            }
        }
        
        # 构建优化器参数列表
        optimizer_params = []
        
        # 1. TimeXer模型参数（主模型）
        optimizer_params.append({
            "params": self.model.parameters(),
            "lr": self.args.learning_rate,
            # "weight_decay": 1e-5,
            "name": "timexer"  # 用于日志
        })
        # 1b. NEP residual head（小容量校正头）
        optimizer_params.append({
            "params": self.residual_head.parameters(),
            "lr": self.args.r_learning_rate,
            # "weight_decay": 1e-5,
            "name": "residual_head"
        })

        # 2. 物理参数分组
        print("\n" + "="*60)
        print("物理参数分组优化配置:")
        print("="*60)
        
        for group_name, config in param_groups_config.items():
            # 提取该组的参数
            group_params = [physics_params.get_param(i) for i in config['indices']]
            
            group_lr = self.args.p_learning_rate * config['lr_multiplier']
            
            optimizer_params.append({
                "params": group_params,
                "lr": group_lr,
                "weight_decay": config['weight_decay'],
                "name": group_name
            })
            
            # 打印配置信息
            param_names = [f"p{i}" for i in config['indices']]
            print(f"\n【{group_name}】")
            print(f"  参数: {', '.join(param_names)}")
            print(f"  描述: {config['description']}")
            print(f"  学习率: {group_lr:.2e} (基准率 × {config['lr_multiplier']})")
            print(f"  权重衰减: {config['weight_decay']:.2e}")
        
        print("\n" + "="*60 + "\n")
        
        # 使用 AdamW（带解耦权重衰减，比Adam更适合正则化）
        model_optim = torch.optim.AdamW(optimizer_params)
        
        # ✅ 可选：添加学习率调度器（余弦退火，适合物理参数）
        # 为物理参数设置周期性重启，帮助跳出局部最优
        scheduler = None
        return model_optim, scheduler
    

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def _calc_nep_with_residual(self, outputs, batch_y_mark):
        """
        Calculate physics-based NEP and a small residual correction.
        Residual head only sees meteorological drivers (first 3 channels).
        """
        B, T, _ = outputs.shape
        dayl = torch.full((B, T), 12.0, device=outputs.device, dtype=outputs.dtype)

        gpp, npp, nep_dalec, phy_loss, params_p = calculate_metrics(outputs, dayl, self.physics_model)

        # Residual uses only drivers to avoid fighting pool dynamics
        residual_inputs = outputs[..., :3]
        nep_residual = self.residual_head(residual_inputs)
        if nep_residual.ndim == 2:
            nep_residual = nep_residual.unsqueeze(-1)

        nep_hat = nep_dalec + nep_residual.squeeze(-1)
        return {
            "gpp": gpp,
            "npp": npp,
            "nep_dalec": nep_dalec,
            "nep_residual": nep_residual,
            "nep_hat": nep_hat,
            "phy_loss": phy_loss,
            "params_p": params_p,
        }

    def _compute_total_loss(self, nep_outputs, target, criterion):
        if target.ndim == 3 and target.shape[-1] == 1:
            target = target.squeeze(-1)

        nep_hat = nep_outputs["nep_hat"]
        nep_residual = nep_outputs["nep_residual"]
        phy_loss = nep_outputs["phy_loss"]
        nep_mse = criterion(nep_hat, target)
        res_l2 = (nep_residual ** 2).mean()
        if nep_residual.shape[1] > 1:
            smooth_res = ((nep_residual[:, 1:, :] - nep_residual[:, :-1, :]) ** 2).mean()
        else:
            smooth_res = torch.zeros((), device=nep_residual.device, dtype=nep_residual.dtype)
        self.args.disable_phy_loss = False
        lambda_phy = 0.0 if self.args.disable_phy_loss else self.args.lambda_phy
        total_loss = nep_mse + self.args.lambda_r * res_l2 + self.args.lambda_s * smooth_res + lambda_phy * phy_loss
        # total_loss = nep_mse + lambda_phy * phy_loss
        return total_loss, {
            "nep_mse": nep_mse,
            "res_l2": res_l2,
            "res_smooth": smooth_res,
            "phy_loss": phy_loss,
        }

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        self.physics_model.eval()
        self.residual_head.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                
                # 调整特征维度
                f_dim = -1 if self.args.features == 'MS' or self.args.features == 'D' else 0
            
                # outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device).squeeze(2)   

                nep_outputs = self._calc_nep_with_residual(outputs, batch_y_mark)
                total_loss_val, _ = self._compute_total_loss(nep_outputs, batch_y, criterion)
                total_loss.append(total_loss_val.item())
        
        total_loss = np.average(total_loss)
        self.model.train()
        self.physics_model.train()
        self.residual_head.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        # ✅ 使用新的优化器（返回两个对象）
        model_optim, scheduler = self._select_optimizer()
        criterion = self._select_criterion()

        # ✅ 验证物理参数是否在优化器中
        opt_param_ids = set(
            id(p) for g in model_optim.param_groups for p in g["params"]
        )
        print("\n" + "="*60)
        print("验证物理参数是否在优化器中:")
        print("="*60)
        for n, p in self.physics_model.named_parameters():
            in_optim = id(p) in opt_param_ids
            status = "✓" if in_optim else "✗"
            print(f"  {status} {n}: {in_optim}")
        print("="*60 + "\n")

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        best_val_loss = float('inf')
        best_residual_state = None
        best_physics_state = None

        for epoch in range(self.args.train_epochs):
            # ✅ 记录参数在epoch开始时的值
            p_before = {n: p.detach().clone() for n, p in self.physics_model.named_parameters()}
            
            iter_count = 0
            train_loss = []
            self.model.train()
            self.physics_model.train()
            self.residual_head.train()
            epoch_time = time.time()
            
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        
                        f_dim = -1 if self.args.features == 'MS' or self.args.features == 'D' else 0
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device).squeeze(2)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if self.args.features == 'MS' or self.args.features == 'D' else 0
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device).squeeze(2)
                # print(outputs)
                nep_outputs = self._calc_nep_with_residual(outputs, batch_y_mark)
                batch_total_loss, loss_dict = self._compute_total_loss(nep_outputs, batch_y, criterion)
                train_loss.append(batch_total_loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | total_loss: {2:.7f} | nep_loss: {3:.7f} | phy_loss: {4:.7f} | res_l2: {5:.7f} | res_smooth: {6:.7f}".format(
                        i + 1, epoch + 1, batch_total_loss.item(), loss_dict["nep_mse"].item(),
                        loss_dict["phy_loss"].item(), loss_dict["res_l2"].item(), loss_dict["res_smooth"].item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(batch_total_loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    batch_total_loss.backward()
                    
                    # ✅ 每个epoch的第一个batch打印梯度信息
                    if i == 0:
                        print("\n" + "="*60)
                        print(f"Epoch {epoch+1} - 物理参数梯度诊断:")
                        print("="*60)
                        for n, p in self.physics_model.named_parameters():
                            if p.grad is None:
                                print(f"  [NO GRAD] {n}")
                            else:
                                grad_mean = p.grad.abs().mean().item()
                                grad_max = p.grad.abs().max().item()
                                grad_min = p.grad.abs().min().item()
                                print(f"  [GRAD] {n}: mean={grad_mean:.3e}, max={grad_max:.3e}, min={grad_min:.3e}")
                        print("="*60 + "\n")
                    
                    model_optim.step()
            
            # ✅ Epoch结束后，更新学习率调度器
            if scheduler is not None:
                scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            if vali_loss < best_val_loss:
                best_val_loss = vali_loss
                best_residual_state = copy.deepcopy(self.residual_head.state_dict())
                best_physics_state = copy.deepcopy(self.physics_model.state_dict())
                torch.save(best_residual_state, os.path.join(path, 'checkpoint_residual_head.pth'))
                torch.save(best_physics_state, os.path.join(path, 'checkpoint_physics.pth'))

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            
            # # ✅ 打印参数变化情况
            # print("\n" + "="*60)
            # print(f"Epoch {epoch+1} - 物理参数变化:")
            # print("="*60)
            # with torch.no_grad():
            #     params_current = self.physics_model.params()
            #     for i in range(11):
            #         param_name = f"p{i}"
            #         p_val = params_current[i].item()
            #         delta = (params_current[i] - p_before[f'params.z'][i]).abs().item()
            #         print(f"  {param_name}: {p_val:.6f} (Δ={delta:.3e})")
            # print("="*60 + "\n")
            
            # ✅ 打印当前各组学习率
            print("当前学习率:")
            for idx, param_group in enumerate(model_optim.param_groups):
                group_name = param_group.get('name', f'group_{idx}')
                print(f"  {group_name}: {param_group['lr']:.2e}")
            print()

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))

        residual_ckpt = os.path.join(path, 'checkpoint_residual_head.pth')
        physics_ckpt = os.path.join(path, 'checkpoint_physics.pth')
        if best_residual_state is not None:
            if os.path.exists(residual_ckpt):
                self.residual_head.load_state_dict(torch.load(residual_ckpt, map_location=self.device))
            else:
                self.residual_head.load_state_dict(best_residual_state)
        if best_physics_state is not None:
            if os.path.exists(physics_ckpt):
                self.physics_model.load_state_dict(torch.load(physics_ckpt, map_location=self.device))
            else:
                self.physics_model.load_state_dict(best_physics_state)

        
        return self.model



    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))
            residual_ckpt = os.path.join('./checkpoints/' + setting, 'checkpoint_residual_head.pth')
            physics_ckpt = os.path.join('./checkpoints/' + setting, 'checkpoint_physics.pth')
            if os.path.exists(residual_ckpt):
                self.residual_head.load_state_dict(torch.load(residual_ckpt, map_location=self.device))
            if os.path.exists(physics_ckpt):
                self.physics_model.load_state_dict(torch.load(physics_ckpt, map_location=self.device))

        # 存储nep预测值、nep真实值、npp、gpp
        nep_preds = []
        nep_trues = []
        npp_list = []
        gpp_list = []
        time_marks = []
        
        folder_path = '/out/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        self.physics_model.eval()
        self.residual_head.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                # 调整特征维度，确保输出为[bs, pred_len, 8]（temp, swc, 五个碳库，gpp）
                f_dim = -1 if self.args.features == 'MS' or self.args.features == 'D' else 0
                # f_dim = 6 if self.args.data == 'DHF' else f_dim  # 如需启用请取消注释
                # outputs = outputs[:, -self.args.pred_len:, f_dim:]  # 截取目标变量维度
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device).squeeze(2)  

                nep_outputs = self._calc_nep_with_residual(outputs, batch_y_mark)
                gpp_pred = nep_outputs["gpp"]
                npp_pred = nep_outputs["npp"]
                nep_pred = nep_outputs["nep_hat"]
                params_p = nep_outputs["params_p"]

                # 假设batch_y中最后一列或指定列是nep真实值（需根据实际数据调整nep_true的索引）
                # 若nep真实值在batch_y的第X列，替换-1为对应索引，例如：batch_y[:, :, X]
                nep_true = batch_y  # 此处假设batch_y最后一列是nep真实值，需根据实际调整

                pred_time_mark = batch_y_mark[:, -self.args.pred_len:, :]
                time_marks.append(pred_time_mark.detach().cpu().numpy())

                # 逆标准化（若有）
                if test_data.scale and self.args.inverse:
                    # 对nep/npp/gpp进行逆标准化（需根据数据缩放逻辑调整）
                    shape = nep_pred.shape
                    nep_pred = test_data.inverse_transform_y(nep_pred.reshape(-1, 1)).reshape(shape)
                    nep_true = test_data.inverse_transform_y(nep_true.reshape(-1, 1)).reshape(shape)
                    npp_pred = test_data.inverse_transform_y(npp_pred.reshape(-1, 1)).reshape(shape)
                    gpp_pred = test_data.inverse_transform_y(gpp_pred.reshape(-1, 1)).reshape(shape)

                # 收集数据
                nep_preds.append(nep_pred)
                nep_trues.append(nep_true)
                npp_list.append(npp_pred)
                gpp_list.append(gpp_pred)

                # # 可视化（可选，基于nep）
                # if i % 20 == 0:
                #     nep_pd = nep_pred[0].detach().cpu().numpy()
                #     nep_gt = nep_true[0].detach().cpu().numpy()
                #     visual(nep_gt, nep_pd, os.path.join(folder_path, f'nep_{i}.pdf'))

        # 合并数据
        nep_preds = np.concatenate(nep_preds, axis=0)  # [total_samples, pred_len]
        nep_trues = np.concatenate(nep_trues, axis=0)
        npp_array = np.concatenate(npp_list, axis=0)
        gpp_array = np.concatenate(gpp_list, axis=0)

        time_marks = np.concatenate(time_marks, axis=0)

        if time_marks.ndim == 2:
            time_flat = time_marks.reshape(-1, 1)
        else:
            time_flat = time_marks.reshape(-1, time_marks.shape[-1])

        nep_true_flat = nep_trues.reshape(-1)
        nep_pred_flat = nep_preds.reshape(-1)
        csv_path = os.path.join(folder_path, 'nep_pred_true_time.csv')
        print(csv_path)
        with open(csv_path, 'w', newline='') as f_csv:
            writer = csv.writer(f_csv)
            header = [f'time_f{i}' for i in range(time_flat.shape[1])] + ['nep_true', 'nep_pred']
            writer.writerow(header)
            for idx in range(nep_pred_flat.shape[0]):
                writer.writerow([*time_flat[idx].tolist(), float(nep_true_flat[idx]), float(nep_pred_flat[idx])])

        # 计算nep的误差指标
        mae, mse, rmse, mape, mspe,r2 = metric_with_r2(nep_preds, nep_trues)
        print(f'NEP - mse:{mse:.4f}, mae:{mae:.4f}, rmse:{rmse:.4f},r2:{r2:.4f}')
        for i in range(11):  # 0-10共11个参数
            param_key = f"p{i}"  # 动态生成键名：p0, p1, ..., p10
            print(f"{param_key}:", params_p[param_key])
        # # 保存结果（仅nep/npp/gpp）
        # np.save(folder_path + 'nep_pred.npy', nep_preds)
        # np.save(folder_path + 'nep_true.npy', nep_trues)
        # np.save(folder_path + 'npp_pred.npy', npp_array)
        # np.save(folder_path + 'gpp_pred.npy', gpp_array)

        # 写入结果日志
        f = open("ours_result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write(f'NEP - mse:{mse:.4f}, mae:{mae:.4f},{rmse:.4f},{r2:.4f}')
        f.write('\n')
        f.write(f'NPP_mean:{npp_array.mean():.4f}, GPP_mean:{gpp_array.mean():.4f}\n')
        f.write('\n')
        # f.write("\nFinal DALEC Physics Parameters (p0-p10):\n")
        # for i in range(11):  # 0-10 for p0 to p10
        #     param_key = f"p{i}"
        #     param_value = self.physics_model.params[param_key].item()
        #     print(f"{param_key}: {param_value:.6f}")
        #     f.write(f"{param_key}: {param_value:.6f}\n")
        # print()
        # f.write("\n")
        f.close()

        return



