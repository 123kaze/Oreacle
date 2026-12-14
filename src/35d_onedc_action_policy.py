#!/usr/bin/env python3
"""第 35D 阶段：动作价值连续决策策略消融（冻结已训练 M1 / M3 权重，零重训、零新教师、零新特征）。

核心研究问题：
  在 35C 中，M1/M3 使用硬 Top-16 argmax 策略在 2B 下未超过 M2/upd0。
  预测器已经学到的动作率失真价值，是否被硬 Top-K 二值决策浪费了？

严格单变量实验设计（冻结 Stage 35C 的 M1/M3 全部参数，只改价值 -> 动作决策规则）：
- D0：原版硬 Top-16 argmax_gated（直接从 35C checkpoint 读取/校验策略参数，首图全 3 种子 0B+2B 比特流一致性断言）
- D1：原版 Top-16 掩码 + 正收益门控连续幅度（与 D0 严格共享 max(V-,V+) Top-16 空间选择与正负方向，仅改幅度）
- D2：全格正收益门控连续幅度（所有正净收益格按 s_i = relu(V+_i) - relu(V-_i) 连续调制）
  数学保证：V+<=0 且 V-<=0 或 V+==V- 时，s_i=0 => tanh(0)=0 => Δu_i 严格输出 0.00000。

严格防泄漏与物理边界约束：
- 温度 τ 与阻尼 η 全部仅在 64 张训练教师内部确定，绝不触碰 20 张开发验证图与 Kodak/CLIC。
- 阻尼上限默认 eta_cap = 1.0（严格不超出动作价值标签探测半径 ±ε = ±0.03），按最终 compose/center/clamp 后的
  有效量化图扰动 σ_eff = Std(expand8(u_final) - expand8(u_base)) 匹配至 D0；若受上限截断则如实报告匹配误差。
- 保留 Antithetic upd0、M0、M2 及原始 M1_D0/M3_D0 作为同环境基准，报告全部 3 种子均值 ± 标准差及
  图像级 3 种子 bootstrap 配对 95% CI（不挑最佳种子）。
"""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import statistics

import torch
from torch import nn
from torch.nn import functional as F


def load_sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f'缺少依赖脚本: {filename}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s35 = load_sibling('stage35', '35_onedc_action_value.py')
s34, s33, s32b, s32, s31, free, fit, base = (
    s35.s34, s35.s33, s35.s32b, s35.s32, s35.s31, s35.free, s35.fit, s35.base,
)

POLICY_ARMS = ('D0', 'D1', 'D2')


# ------------------------- 1. 正收益门控连续价值决策规则 -------------------------

def continuous_action_values_to_delta_u(v_minus, v_plus, *, eps=0.03, eta=0.5, tau=1e-3, top_k=0):
    """正收益门控连续动作价值策略（D1 严格复用 D0 的 max(V-,V+) Top-K 空间掩码）：
        active_mask = (max(V-, V+) > 0) & TopK(max(V-, V+))   [若 top_k > 0]
        s_i = relu(V+_i) - relu(V-_i)
        Δu_i = 1_{active_mask & (s_i != 0)} * eta * eps * tanh(s_i / tau)

    单变量数学保证：
    - 当 top_k > 0 (D1)：空间选择掩码与动作方向 sign(Δu_i) 与 D0 (argmax_gated) 严格恒等，唯一变化是连续幅度；
    - 若 V+_i <= 0 且 V-_i <= 0：max <= 0 且 s_i = 0 => Δu_i 严格等于 0.00000；
    - 若 V+_i == V-_i（含零收益并列）：s_i = 0 => Δu_i 严格等于 0.00000。
    """
    if tau <= 0:
        raise ValueError(f'tau 必须 > 0，收到 {tau}')
    vm = v_minus.float()
    vp = v_plus.float()
    best_v = torch.maximum(vm, vp)
    pos_mask = best_v > 0.0

    if top_k > 0:
        B, C, H, W = best_v.shape
        k_eff = min(int(top_k), H * W)
        flat = best_v.reshape(B, -1)
        topk_mask = torch.zeros_like(flat, dtype=torch.bool)
        if k_eff > 0:
            _, idx = torch.topk(flat, k=k_eff, dim=1, largest=True, sorted=False)
            topk_mask.scatter_(1, idx, True)
        active_mask = pos_mask & topk_mask.reshape(B, C, H, W)
    else:
        active_mask = pos_mask

    s = F.relu(vp) - F.relu(vm)
    active_mask = active_mask & (s != 0.0)
    raw = float(eta) * float(eps) * torch.tanh(s / float(tau))
    return torch.where(active_mask, raw, torch.zeros_like(raw))


class PolicyOverrideDeployHead(nn.Module):
    """不改动冻结 M1/M3 权重，仅替换动作价值 -> Δu 的决策规则，并完整兼容 CausalPriorAllocation。"""

    def __init__(self, base_net, action_net, *, policy_kind, eps=0.03, eta=0.5, tau=1e-3, top_k=16,
                 scale_min=0.11, scale_max=64.0):
        super().__init__()
        if policy_kind not in ('hard_argmax', 'continuous_tanh'):
            raise ValueError(policy_kind)
        if action_net.objective != 'action_value':
            raise ValueError(f'PolicyOverrideDeployHead 仅支持 action_value 头，收到 {action_net.objective}')
        self.base_net = base_net.requires_grad_(False).eval()
        self.action_net = action_net.requires_grad_(False).eval()
        self.policy_kind = str(policy_kind)
        self.eps = float(eps)
        self.eta = float(eta)
        self.tau = float(tau)
        self.top_k = int(top_k)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)

    @torch.no_grad()
    def predict_delta_u(self, h, z, mu0=None, sigma0=None, prob6=None):
        if prob6 is None and self.action_net.use_prob:
            if mu0 is None or sigma0 is None:
                raise RuntimeError('M3 前向缺少因果 (mu0, sigma0)')
            prob6 = s35.extract_prob_summary_6ch(mu0, sigma0, grid_hw=z.shape[-2:], scale_min=self.scale_min)
        vm, vp, _, _ = self.action_net.forward_physical_action_values(h, z, prob6)
        if self.policy_kind == 'hard_argmax':
            du = s35.action_values_to_delta_u(
                vm, vp, eps=self.eps, eta=self.eta, top_k=self.top_k, mode='argmax_gated', tau=self.tau)
        else:
            du = continuous_action_values_to_delta_u(
                vm, vp, eps=self.eps, eta=self.eta, tau=self.tau, top_k=self.top_k)
        return du, vm, vp

    @torch.no_grad()
    def _compose(self, h, z, mu0=None, sigma0=None, prob6=None):
        u_base = s32b.head_grid8(self.base_net, h, z, 'hz').detach().float()
        du, _, _ = self.predict_delta_u(h, z, mu0=mu0, sigma0=sigma0, prob6=prob6)
        return s35.compose_residual_grid8(u_base, du, clamp_val=self.action_net.clamp_val), du

    @torch.no_grad()
    def forward_grid8(self, h, z, mu0=None, sigma0=None, prob6=None):
        return self._compose(h, z, mu0=mu0, sigma0=sigma0, prob6=prob6)[0]

    @torch.no_grad()
    def forward(self, h, z, mu0=None, sigma0=None, prob6=None):
        grid, du = self._compose(h, z, mu0=mu0, sigma0=sigma0, prob6=prob6)
        offset = s32.expand8(grid)
        zero = (du == 0).all(dim=(-2, -1), keepdim=True)
        if bool(zero.any()):
            offset = torch.where(zero, self.base_net(h, z, 'hz'), offset)
        return offset


@torch.no_grad()
def assert_same_causal_stream(exp, label_a, label_b, trace_a, trace_b, head_a, head_b, overhead):
    """完整核对 .bin 文件字节、编码 trace、因果解码 trace 与解码 RGB 比特级一致。"""
    s35.rate.verify_trace(trace_a, trace_b)
    data_a = (exp.out / f'{label_a}.bin').read_bytes()
    data_b = (exp.out / f'{label_b}.bin').read_bytes()
    if data_a != data_b:
        raise RuntimeError(f'{exp.name} {label_a}/{label_b}: 落盘 .bin 字节不一致')
    scale, body = s31.unpack_compact(data_a, overhead)

    def decode(head):
        alloc = s35.CausalPriorAllocation(exp.codec, exp.lut, head, scale)
        with alloc.attach():
            rgb = exp.model.decode(stream=body)
        s35.rate.verify_trace(trace_a, alloc.prior.trace)
        return rgb

    if not torch.equal(decode(head_a), decode(head_b)):
        raise RuntimeError(f'{exp.name} {label_a}/{label_b}: 独立因果解码 RGB 不一致')


# ------------------------- 2. 训练集内部策略诊断、有效扰动匹配与温度标定 -------------------------

def _effective_delta_std32(u_base, du, clamp_val):
    u_final = s35.compose_residual_grid8(u_base, du, clamp_val=clamp_val)
    diff32 = s32.expand8(u_final) - s32.expand8(u_base)
    return float(diff32.std(unbiased=False)), u_final


@torch.no_grad()
def compute_policy_diagnostics(action_nets, items, device, *, policy_kind, eps, eta, tau, top_k):
    """统计动作排序、池化正收益命中率、实际捕获标签价值与遗憾、Δu 及 compose 后有效扰动强度。"""
    rows = []
    total_active = 0
    total_pos_hits = 0
    total_captured_val = 0.0
    total_weighted_captured_val = 0.0
    total_weight_sum = 0.0
    n_zero_action_imgs = 0
    scale_denom = max(float(eta) * float(eps), 1e-12)

    for net in action_nets:
        net.eval()
        for it in items:
            h = it['h'].to(device)
            z = it['z'].to(device)
            p6 = it['prob6'].to(device)
            u_base = it['base_grid'].to(device).float()
            vm_p, vp_p, _, _ = net.forward_physical_action_values(h, z, p6)
            if policy_kind == 'hard_argmax':
                du = s35.action_values_to_delta_u(vm_p, vp_p, eps=eps, eta=eta, top_k=top_k, mode='argmax_gated', tau=tau)
            else:
                du = continuous_action_values_to_delta_u(vm_p, vp_p, eps=eps, eta=eta, tau=tau, top_k=top_k)

            vm_t = it['v_minus'].to(device).float()
            vp_t = it['v_plus'].to(device).float()
            diff_t = (vp_t - vm_t).flatten()
            diff_p = (vp_p - vm_p).flatten()
            nz = diff_t.abs() > 1e-9
            rank_acc = float(((diff_p[nz] * diff_t[nz]) > 0).float().mean()) if bool(nz.any()) else 0.0

            act_m = (du < 0).flatten()
            act_p = (du > 0).flatten()
            act_any = act_m | act_p
            n_act = int(act_any.sum())
            true_v = torch.where(act_p, vp_t.flatten(), torch.where(act_m, vm_t.flatten(), torch.zeros_like(vm_t.flatten())))
            w_act = (du.abs().flatten() / scale_denom)

            if n_act > 0:
                pos_hits_img = int((true_v[act_any] > 0).sum())
                cap_sum_img = float(true_v[act_any].sum())
                w_cap_sum_img = float((w_act[act_any] * true_v[act_any]).sum())
                w_sum_img = float(w_act[act_any].sum())
                total_active += n_act
                total_pos_hits += pos_hits_img
                total_captured_val += cap_sum_img
                total_weighted_captured_val += w_cap_sum_img
                total_weight_sum += w_sum_img
            else:
                n_zero_action_imgs += 1
                cap_sum_img = 0.0
                w_cap_sum_img = 0.0
                w_sum_img = 0.0

            # Oracle 上界参照（同 top_k 口径下真实标签的正价值之和，用于计算 regret）
            best_true_pos = torch.maximum(vm_t, vp_t).clamp(min=0.0).flatten()
            if top_k > 0:
                ora_sum_img = float(torch.topk(best_true_pos, k=min(int(top_k), best_true_pos.numel())).values.sum())
            else:
                ora_sum_img = float(best_true_pos.sum())

            du_c = du - du.mean(dim=(-2, -1), keepdim=True)
            du_up = s32.expand8(du_c)
            eff_std32, u_final = _effective_delta_std32(u_base, du, net.clamp_val)
            eff_std8 = float((u_final - u_base).std(unbiased=False))
            u_final_std32 = float(s32.expand8(u_final).std(unbiased=False))

            rows.append({
                'action_rank_acc': rank_acc,
                'active_frac': float(act_any.float().mean()),
                'captured_value_sum_per_img': cap_sum_img,
                'weighted_captured_value_sum_per_img': w_cap_sum_img,
                'oracle_value_sum_per_img': ora_sum_img,
                'captured_regret_per_img': float(ora_sum_img - cap_sum_img),
                'weighted_value_mean_per_img': float(w_cap_sum_img / w_sum_img) if w_sum_img > 1e-12 else 0.0,
                'du_std_8x8': float(du_c.std(unbiased=False)),
                'du_std_32x32': float(du_up.std(unbiased=False)),
                'effective_delta_std_8x8': eff_std8,
                'effective_delta_std_32x32': eff_std32,
                'u_final_std_32x32': u_final_std32,
                'du_max_abs': float(du.abs().max()),
            })

    out = s33.average_dict_rows(rows)
    out['total_active_actions'] = int(total_active)
    out['n_zero_action_samples'] = int(n_zero_action_imgs)
    out['pooled_positive_value_hit_rate'] = float(total_pos_hits / total_active) if total_active > 0 else 0.0
    out['pooled_captured_value_mean_active'] = float(total_captured_val / total_active) if total_active > 0 else 0.0
    out['pooled_weighted_captured_value_mean'] = (
        float(total_weighted_captured_val / total_weight_sum) if total_weight_sum > 1e-12 else 0.0
    )
    return out


@torch.no_grad()
def solve_matched_eta(action_nets, train_items, device, *, eps, tau, top_k, target_eff_std_32,
                      eta_min=0.05, eta_cap=1.0, n_bisect=24):
    """在 64 张训练图上按最终 compose/center/clamp 后的有效扰动 σ_eff = Std(expand8(u_final)-expand8(u_base))
    二分求解 eta ∈ [eta_min, eta_cap]（默认 eta_cap=1.0 不越出 ±ε 探测半径）；无法严格匹配时如实报告误差。
    """
    cached = []
    for net in action_nets:
        net.eval()
        for it in train_items:
            h, z, p6 = it['h'].to(device), it['z'].to(device), it['prob6'].to(device)
            u_base = it['base_grid'].to(device).float()
            vm, vp, _, _ = net.forward_physical_action_values(h, z, p6)
            du_unit = continuous_action_values_to_delta_u(vm, vp, eps=eps, eta=1.0, tau=tau, top_k=top_k)
            cached.append((u_base, du_unit, float(net.clamp_val)))

    def eval_eta(eta_val):
        effs, raws = [], []
        for u_base, du_unit, cv in cached:
            du = float(eta_val) * du_unit
            eff_std, _ = _effective_delta_std32(u_base, du, cv)
            du_c = du - du.mean(dim=(-2, -1), keepdim=True)
            effs.append(eff_std)
            raws.append(float(s32.expand8(du_c).std(unbiased=False)))
        return (float(statistics.mean(effs)) if effs else 0.0,
                float(statistics.mean(raws)) if raws else 0.0)

    lo, hi = float(eta_min), float(eta_cap)
    eff_lo, raw_lo = eval_eta(lo)
    eff_hi, raw_hi = eval_eta(hi)

    if eff_hi <= 1e-12:
        return float(lo), {
            'achieved_eff_std_32': 0.0, 'achieved_du_std_32': 0.0,
            'eff_std_match_error': float(-target_eff_std_32), 'eta_clamped': 'zero_signal',
        }
    if target_eff_std_32 >= eff_hi:
        return float(hi), {
            'achieved_eff_std_32': eff_hi, 'achieved_du_std_32': raw_hi,
            'eff_std_match_error': float(eff_hi - target_eff_std_32), 'eta_clamped': 'upper_cap',
        }
    if target_eff_std_32 <= eff_lo:
        return float(lo), {
            'achieved_eff_std_32': eff_lo, 'achieved_du_std_32': raw_lo,
            'eff_std_match_error': float(eff_lo - target_eff_std_32), 'eta_clamped': 'lower_cap',
        }

    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        eff_mid, _ = eval_eta(mid)
        if eff_mid < target_eff_std_32:
            lo = mid
        else:
            hi = mid
    eta_best = 0.5 * (lo + hi)
    eff_best, raw_best = eval_eta(eta_best)
    return float(eta_best), {
        'achieved_eff_std_32': eff_best, 'achieved_du_std_32': raw_best,
        'eff_std_match_error': float(eff_best - target_eff_std_32), 'eta_clamped': 'none',
    }


@torch.no_grad()
def calibrate_continuous_policies_on_train(args, prepared, base_net, action_nets_by_method, d0_cfgs, train_items):
    """严格仅在 64 张训练教师内部标定 D1/D2 的 (τ, η)，绝不触碰 20 张开发验证图。"""
    _, model, device, _, _, _ = prepared
    scale_min = float(getattr(model.codec_model.gaussian_encoder, 'scale_min', 0.11))
    scale_max = float(getattr(model.codec_model.gaussian_encoder, 'scale_max', 64.0))

    cal_dir = args.output / 'train_calibration'
    cal_dir.mkdir(parents=True, exist_ok=True)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = cal_dir

    tau_mults = s34.parse_float_list(args.tau_mults)
    calib_subset = train_items[:args.calib_train_n]

    # 1) 预先在全部 64 张训练图上计算每个方法的 D0 有效扰动强度 σ_eff 与 |s_i| 中位尺度
    base_scales = {}
    candidate_cfgs = {}
    for m, nets in action_nets_by_method.items():
        d0 = d0_cfgs[m]
        d0_diag = compute_policy_diagnostics(
            nets, train_items, device,
            policy_kind='hard_argmax', eps=d0['eps'], eta=d0['eta'], tau=d0['tau'], top_k=d0['top_k'],
        )
        abs_s_pos = []
        for net in nets:
            for it in train_items:
                vm, vp, _, _ = net.forward_physical_action_values(
                    it['h'].to(device), it['z'].to(device), it['prob6'].to(device))
                s = (F.relu(vp) - F.relu(vm)).abs().flatten()
                nz = s[s > 0]
                if nz.numel() > 0:
                    abs_s_pos.append(nz.cpu())
        all_s = torch.cat(abs_s_pos) if abs_s_pos else torch.tensor([1e-3])
        tau_base = max(float(all_s.median()), 1e-6)
        base_scales[m] = {
            'd0_train_diag': d0_diag,
            'tau_base_median_abs_s': tau_base,
            'p75_abs_s': float(all_s.quantile(0.75)),
            'p90_abs_s': float(all_s.quantile(0.90)),
        }
        candidate_cfgs[m] = {'D1': [], 'D2': []}
        for arm, tk in (('D1', d0['top_k']), ('D2', 0)):
            for mult in tau_mults:
                tau = float(mult * tau_base)
                eta_m, m_info = solve_matched_eta(
                    nets, train_items, device, eps=d0['eps'], tau=tau, top_k=tk,
                    target_eff_std_32=d0_diag['effective_delta_std_32x32'], eta_cap=args.eta_cap,
                )
                candidate_cfgs[m][arm].append({
                    'tau_mult': float(mult), 'tau': tau, 'eta': eta_m, 'top_k': int(tk), 'eps': d0['eps'],
                    'target_eff_std_32': d0_diag['effective_delta_std_32x32'],
                    'target_du_std_32': d0_diag['du_std_32x32'],
                    **m_info,
                })

    # 2) 在固定训练子集（calib_train_n 张，全 3 种子平均）上用真实 2B 完整码流 RD 选择最优 τ_mult，并保留 D0 逐图对照
    d0_rd_buckets = {m: [] for m in action_nets_by_method}
    rd_buckets = {
        m: {arm: {c['tau_mult']: [] for c in candidate_cfgs[m][arm]} for arm in ('D1', 'D2')}
        for m in action_nets_by_method
    }
    seen = set()
    for idx, it in enumerate(calib_subset):
        exp_dir = cal_dir / f'cal_{idx:02d}_{Path(it["name"]).stem}'
        if exp_dir.exists():
            shutil.rmtree(exp_dir)
        exp = s35.crop_experiment(sub_args, prepared, it, exp_dir, seen)
        for m, nets in action_nets_by_method.items():
            d0 = d0_cfgs[m]
            d0_rds = []
            for s_idx, net in enumerate(nets):
                d0_head = PolicyOverrideDeployHead(
                    base_net, net, policy_kind='hard_argmax',
                    eps=d0['eps'], eta=d0['eta'], tau=d0['tau'], top_k=d0['top_k'],
                    scale_min=scale_min, scale_max=scale_max,
                ).to(device).eval()
                r2, _ = s35.measure_causal_compact(args, exp, f'{m}_D0_s{s_idx}_2', d0_head, 2)
                d0_rds.append(r2['rd_stream_total'])
            d0_rd_buckets[m].append({'image': it['name'], 'rd_2B_3seed_mean': float(statistics.mean(d0_rds))})

            for arm in ('D1', 'D2'):
                for c in candidate_cfgs[m][arm]:
                    seed_rds = []
                    for s_idx, net in enumerate(nets):
                        dhead = PolicyOverrideDeployHead(
                            base_net, net, policy_kind='continuous_tanh',
                            eps=c['eps'], eta=c['eta'], tau=c['tau'], top_k=c['top_k'],
                            scale_min=scale_min, scale_max=scale_max,
                        ).to(device).eval()
                        r2, _ = s35.measure_causal_compact(
                            args, exp, f'{m}_{arm}_t{str(c["tau_mult"]).replace(".", "p")}_s{s_idx}_2', dhead, 2)
                        seed_rds.append(r2['rd_stream_total'])
                    mean_rd = float(statistics.mean(seed_rds))
                    rd_buckets[m][arm][c['tau_mult']].append({
                        'image': it['name'], 'rd_2B_3seed_mean': mean_rd,
                        'delta_vs_D0': float(mean_rd - d0_rd_buckets[m][-1]['rd_2B_3seed_mean']),
                    })
        print(f'[35D-Calib {idx+1}/{len(calib_subset)}] {it["name"]} done', flush=True)
        del exp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    locked = {}
    for m in action_nets_by_method:
        d0 = d0_cfgs[m]
        d0_cal_rd = float(statistics.mean(r['rd_2B_3seed_mean'] for r in d0_rd_buckets[m]))
        locked[m] = {
            'D0': {
                'policy_kind': 'hard_argmax', 'eps': d0['eps'], 'eta': d0['eta'], 'tau': d0['tau'],
                'top_k': d0['top_k'], 'train_calib_rd_total_2B': d0_cal_rd,
                'per_image_calib': d0_rd_buckets[m],
            },
        }
        for arm in ('D1', 'D2'):
            for c in candidate_cfgs[m][arm]:
                per_img = rd_buckets[m][arm][c['tau_mult']]
                c['train_calib_rd_total_2B'] = float(statistics.mean(r['rd_2B_3seed_mean'] for r in per_img))
                c['delta_vs_D0_calib_rd'] = float(c['train_calib_rd_total_2B'] - d0_cal_rd)
                c['wins_vs_D0_calib'] = int(sum(1 for r in per_img if r['delta_vs_D0'] < 0))
                c['per_image_calib'] = per_img
            best = min(candidate_cfgs[m][arm], key=lambda c: c['train_calib_rd_total_2B'])
            locked[m][arm] = {
                'policy_kind': 'continuous_tanh', 'eps': best['eps'],
                'eta': best['eta'], 'tau': best['tau'], 'top_k': best['top_k'],
                'tau_mult': best['tau_mult'],
                'target_eff_std_32': best['target_eff_std_32'],
                'achieved_eff_std_32': best['achieved_eff_std_32'],
                'eff_std_match_error': best['eff_std_match_error'],
                'eta_clamped': best['eta_clamped'],
                'train_calib_rd_total_2B': best['train_calib_rd_total_2B'],
                'delta_vs_D0_calib_rd': best['delta_vs_D0_calib_rd'],
                'wins_vs_D0_calib': best['wins_vs_D0_calib'],
            }
            print(f"[35D-Calib {m} {arm}] locked tau_mult={best['tau_mult']} tau={best['tau']:.3e} "
                  f"eta={best['eta']:.3f}({best['eta_clamped']}) eff_std32={best['achieved_eff_std_32']:.5f} "
                  f"(D0={best['target_eff_std_32']:.5f}, err={best['eff_std_match_error']:+.5f}) "
                  f"calib_RD={best['train_calib_rd_total_2B']:.5f} (vs D0 {best['delta_vs_D0_calib_rd']:+.5f}, "
                  f"{best['wins_vs_D0_calib']}/{len(calib_subset)})",
                  flush=True)

    calib_summary = {
        'calib_scope': 'strictly_inside_64_train_teachers_no_dev_val_access',
        'calib_train_n': len(calib_subset),
        'calib_images': [it['name'] for it in calib_subset],
        'tau_mults': tau_mults,
        'eta_cap': float(args.eta_cap),
        'base_scales': base_scales,
        'candidates': candidate_cfgs,
        'locked_policies': locked,
    }
    s31.save_atomic(cal_dir / 'summary.json', calib_summary)
    return calib_summary


# ------------------------- 3. 20 张开发验证图全量 3 种子真实 0B/2B 评估 -------------------------

def run_dev_eval_35d(args, prepared, base_net, reloaded_heads, train_items, dev_diag_items, locked_policies):
    splits, model, device, metrics, lut, _ = prepared
    scale_min = float(getattr(model.codec_model.gaussian_encoder, 'scale_min', 0.11))
    scale_max = float(getattr(model.codec_model.gaussian_encoder, 'scale_max', 64.0))

    out_dir = args.output / 'dev_val_eval'
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_args = argparse.Namespace(**vars(args))
    sub_args.output = out_dir

    # 组装待测模型：M0 / M2 原版重载基准 + M1/M3 的 D0 / D1 / D2（全部 3 种子，不挑单种子）
    deploy_models = {}
    group_tags_map = {}

    for m in ('M0', 'M2'):
        tags = []
        for s_idx, head in enumerate(reloaded_heads[m]):
            tag = f'{m}_s{s_idx}'
            deploy_models[tag] = head
            tags.append(tag)
        group_tags_map[m] = tags

    policy_diagnostics = {}
    for m in ('M1', 'M3'):
        nets = [h.delta_net for h in reloaded_heads[m]]
        for arm in POLICY_ARMS:
            cfg = locked_policies[m][arm]
            tags = []
            for s_idx, head in enumerate(reloaded_heads[m]):
                tag = f'{m}_{arm}_s{s_idx}'
                deploy_models[tag] = PolicyOverrideDeployHead(
                    head.base_net, head.delta_net, policy_kind=cfg['policy_kind'],
                    eps=cfg['eps'], eta=cfg['eta'], tau=cfg['tau'], top_k=cfg['top_k'],
                    scale_min=scale_min, scale_max=scale_max,
                ).to(device).eval()
                tags.append(tag)
            group_tags_map[f'{m}_{arm}'] = tags
            policy_diagnostics[f'{m}_{arm}'] = {
                'train64': compute_policy_diagnostics(
                    nets, train_items, device,
                    policy_kind=cfg['policy_kind'], eps=cfg['eps'], eta=cfg['eta'], tau=cfg['tau'], top_k=cfg['top_k'],
                ),
                'dev4_diag': (
                    compute_policy_diagnostics(
                        nets, dev_diag_items, device,
                        policy_kind=cfg['policy_kind'], eps=cfg['eps'], eta=cfg['eta'], tau=cfg['tau'], top_k=cfg['top_k'],
                    ) if dev_diag_items else None
                ),
            }

    selected_records = [r for r in splits['calibration'] if r['name'] in free.HEAD_IMAGES]
    if args.dev_limit > 0:
        selected_records = selected_records[:args.dev_limit]
    expected_n = args.dev_limit if args.dev_limit > 0 else len(free.HEAD_IMAGES)
    if len(selected_records) != expected_n:
        raise RuntimeError(f'开发验证图数量不符：期望 {expected_n}，实际 {len(selected_records)}')

    dev_diag_by_name = {it['name']: it for it in dev_diag_items}
    dev_teacher_gaps = {'antithetic_upd0': [], **{t: [] for t in deploy_models}}

    rows = []
    for i, record in enumerate(selected_records):
        exp_dir = out_dir / Path(record['name']).stem
        if exp_dir.exists():
            shutil.rmtree(exp_dir)
        exp = free.ImageExperiment(sub_args, model, device, metrics, lut, record)
        nat = {**exp.native_row, **s32.stream_rd(args, exp.native_row)}
        u0, _ = s33.measure_compact_with_trace(args, exp, 'uniform_0', 'uniform', None, 0)
        u2, _ = s33.measure_compact_with_trace(args, exp, 'uniform_2', 'uniform', None, 2)
        b0, tr_b0 = s33.measure_compact_with_trace(args, exp, 'antithetic_upd0_0', 'hz', base_net, 0)
        b2, tr_b2 = s33.measure_compact_with_trace(args, exp, 'antithetic_upd0_2', 'hz', base_net, 2)
        base_log2_0 = tr_b0['delta'].float().log2()
        base_log2_2 = tr_b2['delta'].float().log2()
        b0['effective_delta_std_32_vs_upd0'] = 0.0
        b2['effective_delta_std_32_vs_upd0'] = 0.0
        row = {
            'image': exp.name, 'native': nat, 'uniform_0': u0, 'uniform_2': u2,
            'antithetic_upd0_0': b0, 'antithetic_upd0_2': b2,
        }

        diag_item = dev_diag_by_name.get(exp.name)
        diag_t_row = diag_t_tr = None
        if diag_item is not None:
            d_nat = diag_item['stream_evals']['native']
            if (int(d_nat['actual_bytes']) != int(nat['actual_bytes'])
                    or abs(float(d_nat['lpips']) - float(nat['lpips'])) > 1e-6
                    or abs(float(d_nat['dists']) - float(nat['dists'])) > 1e-6):
                raise RuntimeError(f'{exp.name}: 开发测距教师与正式评估 Native 不一致！')
            diag_t_row, diag_t_tr = s33.measure_compact_with_trace(
                args, exp, 'dev_diag_teacher_2', 'oracle', s32.expand8(diag_item['u_teacher_ls'].to(device)), 2)
            fl_b = s33.symbol_flip_diagnostics(exp.native_trace['symbols'], diag_t_tr['symbols'], tr_b2['symbols'])
            base_rd = float(b2['rd_stream_total'])
            teach_rd = float(diag_t_row['rd_stream_total'])
            fl_b.update({'image': exp.name, 'student_rd_total': base_rd, 'teacher_rd_total': teach_rd,
                         'base_rd_total': base_rd, 'rd_gap_vs_teacher_total': float(base_rd - teach_rd),
                         'recovery_over_base': 0.0 if (base_rd - teach_rd) > 1e-9 else None})
            dev_teacher_gaps['antithetic_upd0'].append(fl_b)

        # 首图强断言：M1/M3 全部 3 个种子的 D0 在 0B 与 2B 上必须与原版 35C 重载头 .bin + RGB 比特级完全一致
        if i == 0:
            for m in ('M1', 'M3'):
                for s_idx, orig_head in enumerate(reloaded_heads[m]):
                    d0_head = deploy_models[f'{m}_D0_s{s_idx}']
                    for ov in (0, 2):
                        lbl_o = f'{m}_s{s_idx}_orig35c_chk_{ov}'
                        lbl_d = f'{m}_D0_s{s_idx}_chk_{ov}'
                        _, tr_orig = s35.measure_causal_compact(args, exp, lbl_o, orig_head, ov)
                        _, tr_d0 = s35.measure_causal_compact(args, exp, lbl_d, d0_head, ov)
                        assert_same_causal_stream(exp, lbl_o, lbl_d, tr_orig, tr_d0, orig_head, d0_head, ov)
            print(f'[35D-Check] M1_D0 & M3_D0 ALL {args.num_seeds} seeds x (0B+2B) .bin+RGB bit-exact with 35C PASSED!',
                  flush=True)

        for tag, dhead in deploy_models.items():
            r0, tr0 = s35.measure_causal_compact(args, exp, f'{tag}_0', dhead, 0)
            r2, tr2 = s35.measure_causal_compact(args, exp, f'{tag}_2', dhead, 2)
            # 实测最终量化步长相对 Antithetic upd0 的空间有效扰动（含 compose/clamp/bfloat16，std 自然扣除全局尺度平移）
            r0['effective_delta_std_32_vs_upd0'] = float((tr0['delta'].float().log2() - base_log2_0).std(unbiased=False))
            r2['effective_delta_std_32_vs_upd0'] = float((tr2['delta'].float().log2() - base_log2_2).std(unbiased=False))
            row[f'{tag}_0'] = r0
            row[f'{tag}_2'] = r2
            if diag_item is not None and diag_t_row is not None:
                fl = s33.symbol_flip_diagnostics(exp.native_trace['symbols'], diag_t_tr['symbols'], tr2['symbols'])
                base_rd = float(b2['rd_stream_total'])
                teach_rd = float(diag_t_row['rd_stream_total'])
                stu_rd = float(r2['rd_stream_total'])
                denom = base_rd - teach_rd
                fl.update({
                    'image': exp.name, 'student_rd_total': stu_rd, 'teacher_rd_total': teach_rd,
                    'base_rd_total': base_rd, 'rd_gap_vs_teacher_total': float(stu_rd - teach_rd),
                    'recovery_over_base': float((base_rd - stu_rd) / denom) if denom > 1e-9 else None,
                })
                dev_teacher_gaps[tag].append(fl)

        s31.save_atomic(exp.out / 'result.json', row)
        rows.append(row)
        print(f'[35D {i+1:2d}/{len(selected_records)}] {exp.name} upd0={b2["rd_stream_total"]:.5f} '
              f'M1(D0/D1/D2)={row["M1_D0_s0_2"]["rd_stream_total"]:.5f}/{row["M1_D1_s0_2"]["rd_stream_total"]:.5f}/{row["M1_D2_s0_2"]["rd_stream_total"]:.5f} '
              f'M3(D0/D1/D2)={row["M3_D0_s0_2"]["rd_stream_total"]:.5f}/{row["M3_D1_s0_2"]["rd_stream_total"]:.5f}/{row["M3_D2_s0_2"]["rd_stream_total"]:.5f}',
              flush=True)

    labels = ['native', 'uniform_0', 'uniform_2', 'antithetic_upd0_0', 'antithetic_upd0_2']
    for tag in deploy_models:
        labels.extend([f'{tag}_0', f'{tag}_2'])

    means = {lbl: s33.average_metric_rows([r[lbl] for r in rows]) for lbl in labels}
    for lbl in labels:
        if all('effective_delta_std_32_vs_upd0' in r[lbl] for r in rows):
            means[lbl]['effective_delta_std_32_vs_upd0'] = float(
                statistics.mean(r[lbl]['effective_delta_std_32_vs_upd0'] for r in rows)
            )
    byte_stats = {lbl: s33.byte_error_summary(rows, lbl, args.byte_tolerance) for lbl in labels if lbl != 'native'}
    group_3seed_summary = {g: s34._aggregate_seed_group(means, byte_stats, tags) for g, tags in group_tags_map.items()}
    # 补充 20 图实测有效扰动均值到 3 种子汇总表
    for g, tags in group_tags_map.items():
        for ov in ('0', '2'):
            vals = [means[f'{t}_{ov}']['effective_delta_std_32_vs_upd0'] for t in tags]
            group_3seed_summary[g][f'ov_{ov}B']['effective_delta_std_32_vs_upd0_mean'] = float(statistics.mean(vals))
            group_3seed_summary[g][f'ov_{ov}B']['effective_delta_std_32_vs_upd0_std'] = (
                float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
            )

    avg_rows = s34.build_seed_averaged_rows(rows, group_tags_map)

    key_pairs = []
    for ov in ('0', '2'):
        for m in ('M0', 'M2'):
            key_pairs.append((f'{m}_3seed_avg_{ov}', f'antithetic_upd0_{ov}'))
            key_pairs.append((f'{m}_3seed_avg_{ov}', 'native'))
        for m in ('M1', 'M3'):
            for arm in POLICY_ARMS:
                if arm != 'D0':
                    key_pairs.append((f'{m}_{arm}_3seed_avg_{ov}', f'{m}_D0_3seed_avg_{ov}'))
                key_pairs.append((f'{m}_{arm}_3seed_avg_{ov}', f'antithetic_upd0_{ov}'))
                key_pairs.append((f'{m}_{arm}_3seed_avg_{ov}', f'M0_3seed_avg_{ov}'))
                key_pairs.append((f'{m}_{arm}_3seed_avg_{ov}', f'M2_3seed_avg_{ov}'))
                key_pairs.append((f'{m}_{arm}_3seed_avg_{ov}', 'native'))
            key_pairs.append((f'{m}_D2_3seed_avg_{ov}', f'{m}_D1_3seed_avg_{ov}'))

    paired_35d = {}
    for l_k, r_k in key_pairs:
        paired_35d[f'{l_k}__{r_k}__all'] = s34.paired_with_rd_total(avg_rows, l_k, r_k, None)
        if l_k.endswith('_2'):
            paired_35d[f'{l_k}__{r_k}__tol'] = s34.paired_with_rd_total(avg_rows, l_k, r_k, args.byte_tolerance)

    dev_gap_summary = {t: s34.aggregate_dev_teacher_gaps(glist) for t, glist in dev_teacher_gaps.items() if glist}

    summary = {
        'n_images': len(rows),
        'locked_policies': locked_policies,
        'policy_diagnostics': policy_diagnostics,
        'means': means,
        'byte_error_summary': byte_stats,
        'group_3seed_summary': group_3seed_summary,
        'paired_35d': paired_35d,
        'dev_diag_teacher_gap': dev_gap_summary,
        'dev_diag_per_image': {t: g for t, g in dev_teacher_gaps.items() if g},
        'images': [r['image'] for r in rows],
        'rows': rows,
    }
    s31.save_atomic(out_dir / 'summary.json', summary)
    print('[35D 3-SEED SUMMARY]', json.dumps(group_3seed_summary, indent=2), flush=True)
    return summary


# ------------------------- 4. CLI 与主流程 -------------------------

def validate_args(parser, args):
    if args.rate_weight is None:
        args.rate_weight = args.checkpoint_lambda
    if not (args.teacher_bank_dir / 'manifest.json').is_file():
        parser.error(f'教师库缺少 manifest.json: {args.teacher_bank_dir}')
    if not args.stage35c_ckpt_dir.is_dir():
        parser.error(f'--stage35c-ckpt-dir 不存在: {args.stage35c_ckpt_dir}')
    if not args.ckpt_antithetic.is_file():
        parser.error(f'--ckpt-antithetic 不存在: {args.ckpt_antithetic}')
    if args.calib_train_n < 1 or args.eta_cap <= 0 or args.eta_cap > 1.0 + 1e-9:
        parser.error('标定参数非法（--eta-cap 须在 (0, 1.0] 范围内，避免越出 ±ε 探测半径）')
    if args.output.exists() and not args.resume:
        parser.error('输出目录已存在（如需续跑请加 --resume）')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'unet-config', 'scheduler-config', 'vae', 'checkpoint-dir', 'manifest',
                'teacher-bank-dir', 'stage35c-ckpt-dir', 'ckpt-antithetic', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--dev-diag-bank-dir', type=Path)
    parser.add_argument('--iqa-packages', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint-lambda', type=float, choices=(1.8, 2.9, 4.6), default=1.8)
    parser.add_argument('--seed', type=int, default=231)
    parser.add_argument('--byte-tolerance', type=int, default=8)
    parser.add_argument('--lpips-weight', type=float, default=1.0)
    parser.add_argument('--dists-weight', type=float, default=1.0)
    parser.add_argument('--rate-weight', type=float)
    parser.add_argument('--fd-eps', type=float, default=0.03)
    parser.add_argument('--teacher-std', type=float, default=0.025)
    parser.add_argument('--teacher-std-candidates', type=str, default='0.005,0.01,0.02,0.025,0.04,0.06')
    parser.add_argument('--tau-mults', type=str, default='0.5,1.0,2.0')
    parser.add_argument('--eta-cap', type=float, default=1.0, help='阻尼上限，默认 1.0 不超出 ±ε 探测半径')
    parser.add_argument('--calib-train-n', type=int, default=8, help='训练集内部标定 τ 的图像数（绝不触碰开发集）')
    parser.add_argument('--num-seeds', type=int, default=3)
    parser.add_argument('--dev-limit', type=int, default=0)
    return parser


def _assert_same_module_state(mod_a, mod_b, label):
    sa = mod_a.state_dict()
    sb = mod_b.state_dict()
    if set(sa.keys()) != set(sb.keys()):
        raise RuntimeError(f'{label}: state_dict 键不匹配')
    for k in sa:
        if not torch.equal(sa[k].cpu(), sb[k].cpu()):
            raise RuntimeError(f'{label}: 底座权重张量 {k} 与 Antithetic ckpt 不一致！')


def _verify_stage35c_provenance(stage35c_ckpt_dir, ckpt_meta, fingerprints):
    """若同级存在 Stage 35C 历史 summary.json / config.json，则交叉校验全部权重指纹与运行来源一致。"""
    phase35c_dir = stage35c_ckpt_dir.parent
    info = {'verified_against_35c_summary': False, 'verified_against_35c_config': False}
    sum_p = phase35c_dir / 'summary.json'
    if sum_p.is_file():
        s35c = json.loads(sum_p.read_text())
        mm = s35c.get('model_meta', {})
        for tag, meta in ckpt_meta.items():
            if tag not in mm or mm[tag].get('sha256') != meta.get('sha256'):
                raise RuntimeError(f'{tag}: 权重 SHA-256 与 Stage 35C summary.json 不一致！')
        info['verified_against_35c_summary'] = True
    cfg_p = phase35c_dir.parent / 'config.json'
    if cfg_p.is_file():
        c35 = json.loads(cfg_p.read_text())
        if c35.get('fingerprints') != fingerprints:
            raise RuntimeError('Stage 35C config.json 中的模型/数据指纹与当前运行不一致！')
        info['verified_against_35c_config'] = True
    return info


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.teacher_start = 'warm'
    validate_args(parser, args)

    fingerprints = s34.compute_fingerprints(args)
    prepared = free.prepare(args)
    splits, _, device, _, _, _ = prepared

    train_items, _ = s35.load_and_verify_action_dataset(
        args.teacher_bank_dir, args.teacher_bank_dir / 'manifest.json',
        args, fingerprints, splits, expected_role='train_only',
    )
    dev_diag_items = []
    if args.dev_diag_bank_dir and (args.dev_diag_bank_dir / 'manifest.json').is_file():
        dev_diag_items, _ = s35.load_and_verify_action_dataset(
            args.dev_diag_bank_dir, args.dev_diag_bank_dir / 'manifest.json',
            args, fingerprints, splits, expected_role='dev_eval_only_NEVER_TRAIN',
        )

    base_net = s35.load_base(args, prepared)

    # 通过 Stage 35 官方 reload_deployment 加载全部冻结部署权重（含 SHA-256 与原始策略配置读取/断言）
    reloaded_heads = {}
    ckpt_meta = {}
    d0_cfgs = {}
    expected_rd_w = torch.tensor([args.lpips_weight, args.dists_weight, args.rate_weight], dtype=torch.float32)
    for m in s35.METHODS:
        spec = s35.METHOD_SPECS[m]
        heads = []
        for s_idx in range(args.num_seeds):
            tag = f'{m}_s{s_idx}'
            ckpt = args.stage35c_ckpt_dir / f'{tag}.safetensors'
            if not ckpt.is_file():
                raise FileNotFoundError(f'缺少冻结部署权重: {ckpt}')
            head = s35.reload_deployment(ckpt, device).requires_grad_(False).eval()
            _assert_same_module_state(head.base_net, base_net, f'{tag}.base_net')
            dn = head.delta_net
            if dn.use_prob != spec['use_prob'] or dn.objective != spec['objective']:
                raise RuntimeError(f'{tag}: 模型结构与 {m} 不符')
            torch.testing.assert_close(dn.rd_weights.cpu().float(), expected_rd_w, atol=1e-7, rtol=0)
            if m in ('M1', 'M3'):
                pcfg = dn.get_policy_cfg()
                if pcfg['mode'] != 'argmax_gated' or abs(pcfg['eps'] - args.fd_eps) > 1e-6 or pcfg['top_k'] <= 0:
                    raise RuntimeError(f'{tag}: 冻结权重原策略非预期硬 Top-K argmax_gated: {pcfg}')
                if m not in d0_cfgs:
                    d0_cfgs[m] = pcfg
                elif pcfg != d0_cfgs[m]:
                    raise RuntimeError(f'{tag}: 各种子原始策略配置不一致: {pcfg} != {d0_cfgs[m]}')
            heads.append(head)
            ckpt_meta[tag] = json.loads(ckpt.with_suffix('.json').read_text())
        reloaded_heads[m] = heads

    provenance = _verify_stage35c_provenance(args.stage35c_ckpt_dir, ckpt_meta, fingerprints)
    ckpt_sha256s = {tag: meta['sha256'] for tag, meta in ckpt_meta.items()}

    args.output.mkdir(parents=True, exist_ok=args.resume)
    cfg_path = args.output / 'config.json'
    new_cfg = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'fingerprints': fingerprints,
        'd0_cfgs_from_ckpt': d0_cfgs,
        'checkpoint_sha256s': ckpt_sha256s,
        'stage35c_provenance': provenance,
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
    }
    if args.resume and cfg_path.is_file():
        old_cfg = json.loads(cfg_path.read_text())
        if old_cfg.get('fingerprints') != fingerprints or old_cfg.get('checkpoint_sha256s') != ckpt_sha256s:
            raise RuntimeError('--resume 检测到原输出目录与当前指纹或权重 SHA-256 不一致，拒绝覆盖！')
    else:
        s31.save_atomic(cfg_path, new_cfg)

    calib = calibrate_continuous_policies_on_train(
        args, prepared, base_net,
        {'M1': [h.delta_net for h in reloaded_heads['M1']], 'M3': [h.delta_net for h in reloaded_heads['M3']]},
        d0_cfgs, train_items,
    )
    dev_eval = run_dev_eval_35d(
        args, prepared, base_net, reloaded_heads, train_items, dev_diag_items, calib['locked_policies'],
    )

    s31.save_atomic(args.output / 'summary.json', {
        'd0_cfgs_from_ckpt': d0_cfgs,
        'stage35c_provenance': provenance,
        'loaded_checkpoints': ckpt_meta,
        'train_calibration': calib,
        'dev_val_eval': {k: v for k, v in dev_eval.items() if k != 'rows'},
    })
    print('STAGE 35D COMPLETE', flush=True)


if __name__ == '__main__':
    main()
