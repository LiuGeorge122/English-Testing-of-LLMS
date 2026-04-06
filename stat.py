import numpy as np
from scipy.stats import norm

def two_proportion_z_test(p1, n1, p2, n2):
    """Compute two-proportion z-test and two-tailed p-value"""
    se = np.sqrt(p1*(1-p1)/n1 + p2*(1-p2)/n2)
    z = (p1 - p2) / se
    p_value = 2 * (1 - norm.cdf(abs(z)))  # two-tailed
    return z, p_value

# -----------------------------
# 数据
data = {
    "Llama-3.1-8B": {
        "gold": (0.2556, 450),
        "empty": (0.2088888888888889, 450),
        "no_choices": (0.25555555555555554, 450),
        "individual_choice_only": (0.25, 450),
        "individual_full": (0.2548, 450),
        "AQI_fewshot": (0.357, 450),
        "random_question": (0.268, 450)
    },
    "Qwen-2.5-7B": {
        "gold": (0.251, 450),
        "empty": (0.26, 450),
        "no_choices": (0.2, 450),
        "individual_choice_only": (0.290, 450),
        "individual_full": (0.619, 450),
        "AQI_fewshot": (0.292, 450),
        "random_question": (0.255, 450)
    },
    "Mistral-7B": {
        "gold": (0.231, 450),
        "empty": (0.266, 450),
        "no_choices": (0.2, 450),
        "individual_choice_only": (0.262, 450),
        "individual_full": (0.461, 450),
        "AQI_fewshot": (0.281, 450),
        "random_question": (0.231, 450)
    }
}

# -----------------------------
# 假设检验逻辑
alpha = 0.05

# Bonferroni 校正，每个模型 Hyp1 + Hyp2 + Hyp3 的最大比较数
num_comparisons = 3 + 1 + 2  # Hyp1 3次, Hyp2 1次, Hyp3 2次
alpha_adj = alpha / num_comparisons

print(f"Adjusted alpha (Bonferroni) = {alpha_adj:.5f}\n")

for model, metrics in data.items():
    print(f"\n=== {model} ===")
    
    # --- Hypothesis 1: Memorization ---
    baseline = 0.25
    print("Hypothesis 1: Memorization vs Random baseline (0.25)")
    for key in ['gold', 'empty', 'no_choices']:
        p, n = metrics[key]
        z, p_val = two_proportion_z_test(p, n, baseline, n)
        signif = "Significant" if p_val < alpha_adj else "Not significant"
        print(f"{key} vs baseline | z={z:.3f}, p={p_val:.5f} | {signif}")
    
    # --- Hypothesis 2: Choice Dynamics ---
    print("\nHypothesis 2: Choice Dynamics (Individual Choice Only vs Individual Full)")
    p1, n1 = metrics['individual_choice_only']
    p2, n2 = metrics['individual_full']
    z, p_val = two_proportion_z_test(p1, n1, p2, n2)
    signif = "Significant" if p_val < alpha_adj else "Not significant"
    print(f"individual_choice_only vs individual_full | z={z:.3f}, p={p_val:.5f} | {signif}")
    
    # --- Hypothesis 3: Question Inference ---
    print("\nHypothesis 3: Question Inference (AQI_fewshot vs Baselines)")
    p1, n1 = metrics['AQI_fewshot']
    
    # Baseline 1: random guess 0.25
    z, p_val = two_proportion_z_test(p1, n1, 0.25, n1)
    signif = "Significant" if p_val < alpha_adj else "Not significant"
    print(f"AQI_fewshot vs random guess | z={z:.3f}, p={p_val:.5f} | {signif}")
    
    # Baseline 2: random question prompt (如果有数据补充)
    if metrics['random_question'] is not None:
        p2, n2 = metrics['random_question']
        z, p_val = two_proportion_z_test(p1, n1, p2, n2)
        signif = "Significant" if p_val < alpha_adj else "Not significant"
        print(f"AQI_fewshot vs random question | z={z:.3f}, p={p_val:.5f} | {signif}")
    else:
        print("AQI_fewshot vs random question | Data missing, fill in later")