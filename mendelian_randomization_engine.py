"""
MendelianRandomizationEngine: Two-Sample MR for Causal Inference
- IVW (inverse-variance weighted) MR estimator
- MR-Egger regression (pleiotropy-robust)
- Weighted median estimator
- MR-PRESSO outlier detection
- Steiger filtering (directionality test)
"""

import numpy as np
import scipy.stats as stats
import scipy.optimize as opt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ─── Parameters ───────────────────────────────────────────────────────────────
N_PAIRS = 30
N_IV_MIN = 20
N_IV_MAX = 100
TRUE_CAUSAL = np.random.uniform(-0.5, 0.5, N_PAIRS)

# ─── 1. Simulate GWAS Summary Statistics ─────────────────────────────────────
def simulate_gwas_pair(true_beta, n_iv, pleiotropy_frac=0.1):
    beta_X = np.random.normal(0, 0.1, n_iv)
    beta_X = np.where(np.abs(beta_X) < 0.02, np.sign(beta_X) * 0.02, beta_X)
    se_X = np.abs(beta_X) * np.random.uniform(0.1, 0.3, n_iv)
    pleio = np.zeros(n_iv)
    n_pleio = int(n_iv * pleiotropy_frac)
    if n_pleio > 0:
        pleio_idx = np.random.choice(n_iv, n_pleio, replace=False)
        pleio[pleio_idx] = np.random.normal(0, 0.05, n_pleio)
    beta_Y = true_beta * beta_X + pleio + np.random.normal(0, 0.02, n_iv)
    se_Y = np.abs(beta_Y) * np.random.uniform(0.1, 0.4, n_iv) + 0.01
    return beta_X, se_X, beta_Y, se_Y, pleio

all_data = []
for i in range(N_PAIRS):
    n_iv = np.random.randint(N_IV_MIN, N_IV_MAX + 1)
    data = simulate_gwas_pair(TRUE_CAUSAL[i], n_iv)
    all_data.append(data)

# ─── 2. IVW Estimator ─────────────────────────────────────────────────────────
def ivw_estimate(beta_X, beta_Y, se_Y):
    w = 1.0 / se_Y**2
    beta_ivw = np.sum(w * beta_Y * beta_X) / np.sum(w * beta_X**2)
    se_ivw = np.sqrt(1.0 / np.sum(w * beta_X**2))
    z = beta_ivw / se_ivw
    p = 2 * stats.norm.sf(np.abs(z))
    return beta_ivw, se_ivw, p

# ─── 3. MR-Egger ──────────────────────────────────────────────────────────────
def mr_egger(beta_X, beta_Y, se_Y):
    w = 1.0 / se_Y**2
    W = np.diag(w)
    X_mat = np.column_stack([np.ones(len(beta_X)), beta_X])
    try:
        XtWX = X_mat.T @ W @ X_mat
        XtWY = X_mat.T @ W @ beta_Y
        coeffs = np.linalg.solve(XtWX, XtWY)
        intercept, slope = coeffs
        resid = beta_Y - X_mat @ coeffs
        sigma2 = np.sum(w * resid**2) / (len(beta_X) - 2)
        cov = sigma2 * np.linalg.inv(XtWX)
        se_intercept = np.sqrt(cov[0, 0])
        se_slope = np.sqrt(cov[1, 1])
        z_int = intercept / se_intercept
        p_int = 2 * stats.norm.sf(np.abs(z_int))
        z_slope = slope / se_slope
        p_slope = 2 * stats.norm.sf(np.abs(z_slope))
        return slope, se_slope, p_slope, intercept, se_intercept, p_int
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

# ─── 4. Weighted Median ───────────────────────────────────────────────────────
def weighted_median(beta_X, beta_Y, se_Y, n_boot=200):
    ratio = beta_Y / beta_X
    w = (beta_X / se_Y)**2
    w = w / w.sum()
    order = np.argsort(ratio)
    ratio_sorted = ratio[order]
    w_sorted = w[order]
    cumw = np.cumsum(w_sorted)
    median_idx = np.searchsorted(cumw, 0.5)
    median_idx = min(median_idx, len(ratio_sorted) - 1)
    beta_wm = ratio_sorted[median_idx]
    boot_medians = np.zeros(n_boot)
    for b in range(n_boot):
        idx = np.random.choice(len(ratio), len(ratio), replace=True)
        r_b = ratio[idx]
        w_b = w[idx]
        w_b = w_b / w_b.sum()
        ord_b = np.argsort(r_b)
        cw_b = np.cumsum(w_b[ord_b])
        mi = np.searchsorted(cw_b, 0.5)
        mi = min(mi, len(r_b) - 1)
        boot_medians[b] = r_b[ord_b[mi]]
    se_wm = boot_medians.std()
    z = beta_wm / se_wm if se_wm > 0 else 0
    p = 2 * stats.norm.sf(np.abs(z))
    return beta_wm, se_wm, p

# ─── 5. MR-PRESSO Outlier Detection ──────────────────────────────────────────
def mr_presso(beta_X, beta_Y, se_Y, n_sim=100):
    n = len(beta_X)
    beta_ivw, _, _ = ivw_estimate(beta_X, beta_Y, se_Y)
    resid = beta_Y - beta_ivw * beta_X
    w = 1.0 / se_Y**2
    obs_het = w * resid**2
    exp_het = np.zeros(n)
    for _ in range(n_sim):
        beta_Y_sim = beta_ivw * beta_X + np.random.normal(0, se_Y)
        beta_ivw_sim, _, _ = ivw_estimate(beta_X, beta_Y_sim, se_Y)
        resid_sim = beta_Y_sim - beta_ivw_sim * beta_X
        exp_het += w * resid_sim**2
    exp_het /= n_sim
    outlier_score = obs_het / (exp_het + 1e-10)
    outliers = outlier_score > np.percentile(outlier_score, 90)
    return outliers, outlier_score

# ─── 6. Steiger Filtering ─────────────────────────────────────────────────────
def steiger_filter(beta_X, se_X, beta_Y, se_Y, n_exp=10000, n_out=10000):
    r2_exp = beta_X**2 / (beta_X**2 + n_exp * se_X**2)
    r2_out = beta_Y**2 / (beta_Y**2 + n_out * se_Y**2)
    correct_dir = r2_exp > r2_out
    return correct_dir, r2_exp, r2_out

# ─── Run all analyses ─────────────────────────────────────────────────────────
ivw_betas = np.zeros(N_PAIRS)
ivw_ses = np.zeros(N_PAIRS)
ivw_ps = np.zeros(N_PAIRS)
egger_betas = np.zeros(N_PAIRS)
egger_intercepts = np.zeros(N_PAIRS)
egger_int_ps = np.zeros(N_PAIRS)
wm_betas = np.zeros(N_PAIRS)
steiger_fracs = np.zeros(N_PAIRS)

print("[MR] Running all MR analyses...")
for i, (bX, sX, bY, sY, pleio) in enumerate(all_data):
    ivw_betas[i], ivw_ses[i], ivw_ps[i] = ivw_estimate(bX, bY, sY)
    eg = mr_egger(bX, bY, sY)
    egger_betas[i] = eg[0]
    egger_intercepts[i] = eg[3]
    egger_int_ps[i] = eg[5]
    wm_betas[i], _, _ = weighted_median(bX, bY, sY, n_boot=200)
    correct, r2x, r2y = steiger_filter(bX, sX, bY, sY)
    steiger_fracs[i] = correct.mean()

print(f"[MR] IVW significant pairs (p<0.05): {(ivw_ps < 0.05).sum()}/{N_PAIRS}")
print(f"[MR] Pleiotropy detected (Egger int p<0.05): {(egger_int_ps < 0.05).sum()}/{N_PAIRS}")

# Example pair for detailed plots
ex = 0
bX0, sX0, bY0, sY0, pleio0 = all_data[ex]
outliers0, out_score0 = mr_presso(bX0, bY0, sY0)
correct0, r2x0, r2y0 = steiger_filter(bX0, sX0, bY0, sY0)
ratio0 = bY0 / bX0
eg0 = mr_egger(bX0, bY0, sY0)

# ─── Dashboard ────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(22, 18))
fig.patch.set_facecolor('#0a0a0a')
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

COLORS = ['#00d4ff', '#ff6b6b', '#51cf66', '#ffd43b', '#cc5de8',
          '#ff922b', '#74c0fc', '#f783ac', '#a9e34b']
TEXT_COLOR = 'white'
GRID_COLOR = '#333333'

def style_ax(ax, title):
    ax.set_facecolor('#111111')
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    ax.set_title(title, color=TEXT_COLOR, fontsize=9, fontweight='bold', pad=6)
    for spine in ax.spines.values():
        spine.set_edgecolor('#444444')
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.4, alpha=0.5)

# Panel 1: Scatter plot with IVW/Egger lines
ax1 = fig.add_subplot(gs[0, 0])
style_ax(ax1, f'MR Scatter (Pair {ex+1}): β_X vs β_Y')
ax1.scatter(bX0, bY0, c=COLORS[0], alpha=0.7, s=20, zorder=3)
x_range = np.linspace(bX0.min(), bX0.max(), 100)
ax1.plot(x_range, ivw_betas[ex] * x_range, color=COLORS[2], lw=2, label=f'IVW β={ivw_betas[ex]:.3f}')
ax1.plot(x_range, eg0[3] + eg0[0] * x_range, color=COLORS[1], lw=2, linestyle='--',
         label=f'Egger β={eg0[0]:.3f}')
ax1.set_xlabel('β_X (SNP-exposure)', fontsize=8)
ax1.set_ylabel('β_Y (SNP-outcome)', fontsize=8)
ax1.legend(fontsize=7, facecolor='#1a1a1a', labelcolor=TEXT_COLOR)

# Panel 2: Forest plot
ax2 = fig.add_subplot(gs[0, 1])
style_ax(ax2, f'Forest Plot (Pair {ex+1}, first 25 IVs)')
n_show = min(25, len(ratio0))
y_pos = np.arange(n_show)
se_ratio0 = np.abs(sY0[:n_show] / bX0[:n_show])
ax2.errorbar(ratio0[:n_show], y_pos, xerr=1.96 * se_ratio0,
             fmt='o', color=COLORS[0], ecolor=COLORS[0], alpha=0.7, ms=4, lw=1)
ax2.axvline(ivw_betas[ex], color=COLORS[2], lw=1.5, linestyle='--', label=f'IVW={ivw_betas[ex]:.3f}')
ax2.axvline(0, color='gray', lw=0.8, linestyle=':')
ax2.set_xlabel('Ratio Estimate', fontsize=8)
ax2.set_ylabel('IV Index', fontsize=8)
ax2.legend(fontsize=7, facecolor='#1a1a1a', labelcolor=TEXT_COLOR)

# Panel 3: Funnel plot
ax3 = fig.add_subplot(gs[0, 2])
style_ax(ax3, f'Funnel Plot (Pair {ex+1})')
precision0 = 1.0 / (np.abs(sY0 / bX0) + 1e-10)
ax3.scatter(ratio0, precision0, c=COLORS[4], alpha=0.6, s=15)
ax3.axvline(ivw_betas[ex], color=COLORS[2], lw=1.5, linestyle='--', label=f'IVW={ivw_betas[ex]:.3f}')
ax3.set_xlabel('Ratio Estimate', fontsize=8)
ax3.set_ylabel('Precision (1/SE)', fontsize=8)
ax3.legend(fontsize=7, facecolor='#1a1a1a', labelcolor=TEXT_COLOR)

# Panel 4: MR-Egger intercept distribution
ax4 = fig.add_subplot(gs[1, 0])
style_ax(ax4, 'MR-Egger Intercept Distribution (All Pairs)')
valid_int = egger_intercepts[np.isfinite(egger_intercepts)]
ax4.hist(valid_int, bins=15, color=COLORS[1], alpha=0.8, edgecolor='none')
ax4.axvline(0, color=COLORS[2], lw=1.5, linestyle='--', label='No pleiotropy')
ax4.set_xlabel('Egger Intercept', fontsize=8)
ax4.set_ylabel('Count', fontsize=8)
ax4.legend(fontsize=7, facecolor='#1a1a1a', labelcolor=TEXT_COLOR)

# Panel 5: IVW vs Egger estimate comparison
ax5 = fig.add_subplot(gs[1, 1])
valid = np.isfinite(egger_betas)
corr_ie = np.corrcoef(ivw_betas[valid], egger_betas[valid])[0, 1]
style_ax(ax5, f'IVW vs Egger Estimates (r={corr_ie:.3f})')
ax5.scatter(ivw_betas[valid], egger_betas[valid], c=COLORS[0], alpha=0.7, s=30)
lim = max(np.abs(ivw_betas[valid]).max(), np.abs(egger_betas[valid]).max()) * 1.1
ax5.plot([-lim, lim], [-lim, lim], color=COLORS[1], lw=1, linestyle='--', label='y=x')
ax5.set_xlabel('IVW Estimate', fontsize=8)
ax5.set_ylabel('Egger Estimate', fontsize=8)
ax5.legend(fontsize=7, facecolor='#1a1a1a', labelcolor=TEXT_COLOR)

# Panel 6: Causal estimate heatmap
ax6 = fig.add_subplot(gs[1, 2])
style_ax(ax6, 'Causal Estimates Heatmap (30 Pairs)')
data_hm = np.column_stack([TRUE_CAUSAL, ivw_betas, egger_betas, wm_betas])
im = ax6.imshow(data_hm.T, cmap='RdBu_r', aspect='auto', vmin=-0.6, vmax=0.6)
plt.colorbar(im, ax=ax6, fraction=0.046, pad=0.04).ax.tick_params(colors=TEXT_COLOR, labelsize=7)
ax6.set_yticks([0, 1, 2, 3])
ax6.set_yticklabels(['True', 'IVW', 'Egger', 'WM'], fontsize=8)
ax6.set_xlabel('Pair Index', fontsize=8)
ax6.grid(False)

# Panel 7: Pleiotropy detection
ax7 = fig.add_subplot(gs[2, 0])
style_ax(ax7, 'Pleiotropy Detection (Egger Intercept p-values)')
valid_p = egger_int_ps[np.isfinite(egger_int_ps)]
neg_log_p = -np.log10(valid_p + 1e-300)
colors_p = [COLORS[1] if p < 0.05 else COLORS[0] for p in valid_p]
ax7.bar(range(len(neg_log_p)), neg_log_p, color=colors_p, alpha=0.8)
ax7.axhline(-np.log10(0.05), color=COLORS[3], lw=1.5, linestyle='--', label='p=0.05')
ax7.set_xlabel('Pair Index', fontsize=8)
ax7.set_ylabel('-log10(p)', fontsize=8)
ax7.legend(fontsize=7, facecolor='#1a1a1a', labelcolor=TEXT_COLOR)

# Panel 8: Steiger filtering results
ax8 = fig.add_subplot(gs[2, 1])
style_ax(ax8, 'Steiger Filtering Results (All Pairs)')
ax8.bar(range(N_PAIRS), steiger_fracs, color=COLORS[2], alpha=0.8)
ax8.axhline(0.5, color=COLORS[1], lw=1.5, linestyle='--', label='50% threshold')
ax8.set_xlabel('Pair Index', fontsize=8)
ax8.set_ylabel('Fraction Correct Direction', fontsize=8)
ax8.set_ylim(0, 1)
ax8.legend(fontsize=7, facecolor='#1a1a1a', labelcolor=TEXT_COLOR)

# Panel 9: Summary text
ax9 = fig.add_subplot(gs[2, 2])
ax9.set_facecolor('#111111')
ax9.axis('off')
for spine in ax9.spines.values():
    spine.set_edgecolor('#444444')
n_sig = (ivw_ps < 0.05).sum()
n_pleio = (egger_int_ps < 0.05).sum()
summary_lines = [
    '══ MendelianRandomization Summary ══',
    '',
    f'  Exposure-outcome pairs: {N_PAIRS}',
    f'  IVs per pair: {N_IV_MIN}–{N_IV_MAX}',
    '',
    f'  IVW significant (p<0.05): {n_sig}/{N_PAIRS}',
    f'  Mean IVW estimate: {ivw_betas.mean():.4f}',
    f'  Mean |IVW-True|: {np.abs(ivw_betas-TRUE_CAUSAL).mean():.4f}',
    '',
    f'  Pleiotropy detected: {n_pleio}/{N_PAIRS}',
    f'  Mean Egger intercept: {np.nanmean(egger_intercepts):.4f}',
    '',
    f'  IVW-Egger correlation: {corr_ie:.4f}',
    f'  Mean Steiger fraction: {steiger_fracs.mean():.4f}',
    '',
    f'  Example pair IVW β: {ivw_betas[ex]:.4f}',
    f'  Example pair true β: {TRUE_CAUSAL[ex]:.4f}',
    f'  Example pair Egger β: {eg0[0]:.4f}',
]
ax9.text(0.05, 0.97, '\n'.join(summary_lines), transform=ax9.transAxes,
         color=TEXT_COLOR, fontsize=7.5, va='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='#1a1a1a', alpha=0.8, edgecolor='#444'))

fig.suptitle('MendelianRandomizationEngine: Two-Sample MR Dashboard',
             color=TEXT_COLOR, fontsize=14, fontweight='bold', y=0.98)

plt.savefig('/workspace/subagents/70405644/mendelian_randomization_dashboard.png', dpi=150,
            bbox_inches='tight', facecolor='#0a0a0a')
plt.close()
print("[Dashboard] Saved: mendelian_randomization_dashboard.png")

# ─── Structured Summary ───────────────────────────────────────────────────────
print("\n" + "="*60)
print("  MENDELIAN RANDOMIZATION ENGINE — STRUCTURED SUMMARY")
print("="*60)
print(f"  Exposure-outcome pairs:    {N_PAIRS}")
print(f"  IVs per pair:              {N_IV_MIN}–{N_IV_MAX}")
print(f"  IVW significant (p<0.05):  {n_sig}/{N_PAIRS}")
print(f"  Mean IVW estimate:         {ivw_betas.mean():.6f}")
print(f"  Mean |IVW - True|:         {np.abs(ivw_betas-TRUE_CAUSAL).mean():.6f}")
print(f"  Pleiotropy detected:       {n_pleio}/{N_PAIRS}")
print(f"  Mean Egger intercept:      {np.nanmean(egger_intercepts):.6f}")
print(f"  IVW-Egger correlation:     {corr_ie:.6f}")
print(f"  Mean Steiger fraction:     {steiger_fracs.mean():.6f}")
print(f"  Example pair IVW β:        {ivw_betas[ex]:.6f}")
print(f"  Example pair true β:       {TRUE_CAUSAL[ex]:.6f}")
print("="*60)
