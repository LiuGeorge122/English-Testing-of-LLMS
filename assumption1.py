import torch
import json
import gc
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

# ===================== 配置 =====================
MODEL_LIST = [
    "Qwen/Qwen2.5-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "meta-llama/Llama-3.1-8B-Instruct"
]
CACHE_DIR = "./cache"
DATASET_PATH = "local_dataset/test.json"
SAVE_DIR = "local_dataset/"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_TOKENS = 3

PROMPT_MODES = ["gold", "empty", "no_choices"]  # 三种 prompt 类型

# ===================== Instruction =====================
BASE_INSTRUCTION = """
ROLE:
You are an expert English language examiner with strong grammatical and contextual reasoning ability.

AIM:
Your goal is to select the single best answer based on grammar, logic, and context.

ACTION:
1. Infer the most reasonable answer.
2. Output ONLY the answer letter (A, B, C, or D).
3. Do NOT explain your reasoning.
4. Do NOT output anything except the single capital letter.
"""

# ===================== 工具函数 =====================

def load_dataset(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def format_prompt(item, mode="gold"):
    """生成 prompt 文本"""
    if mode == "no_choices":
        return f"{BASE_INSTRUCTION}\n\nQuestion:\n{item['question']}\nAnswer:"
    elif mode == "empty":
        choices_text = "\n".join([f"{chr(65+i)}. " for i in range(4)])
    else:  # gold - 所有选项都变成正确的那个
        correct_answer = item["choices"][ord(item["answer_letter"]) - ord('A')]  # 获取正确选项的文本
        choices_text = "\n".join([f"{chr(65+i)}. {correct_answer}" for i in range(4)])  # 所有选项都填正确的文本
    if mode != "no_choices":
        return f"{BASE_INSTRUCTION}\n\nQuestion:\n{item['question']}\nChoices:\n{choices_text}\nAnswer:"

def extract_prediction(output_ids, input_length, tokenizer):
    generated_tokens = output_ids[0][input_length:]
    text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    if len(text) > 0 and text[0] in ["A", "B", "C", "D"]:
        return text[0], text
    return None, text

# ===================== 主流程 =====================

data = load_dataset(DATASET_PATH)

for MODEL_NAME in MODEL_LIST:
    print("\n" + "="*60)
    print(f"Running model: {MODEL_NAME}")
    print("="*60)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        cache_dir=CACHE_DIR,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        cache_dir=CACHE_DIR,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map="auto",
        trust_remote_code=True
    )
    model.config.pad_token_id = tokenizer.eos_token_id

    gen_config = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=0.0
    )
    model.eval()

    for mode in PROMPT_MODES:
        print(f"\nEvaluating Prompt Mode: {mode}")
        results = []
        correct_count = 0

        for item in tqdm(data, desc=f"{MODEL_NAME} - {mode}"):
            sample_result = {
                "question": item["question"],
                "choices": item["choices"],
                "ground_truth": item["answer_letter"]
            }

            prompt = format_prompt(item, mode)
            inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

            with torch.no_grad():
                output = model.generate(**inputs, generation_config=gen_config)

            pred, raw = extract_prediction(output, inputs["input_ids"].shape[-1], tokenizer)
            is_correct = (pred == item["answer_letter"])
            if is_correct:
                correct_count += 1

            # 统一字段
            sample_result["with_question"] = {
                "prediction": pred,
                "raw_output": raw,
                "correct": is_correct
            }

            results.append(sample_result)

        summary = {
            "total_samples": len(data),
            "accuracy_with_question": correct_count / len(data)
        }

        final_output = {
            "summary": summary,
            "details": results
        }

        save_path = f"{SAVE_DIR}{MODEL_NAME.split('/')[-1]}_{mode}_results.json"
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(final_output, f, indent=2, ensure_ascii=False)

        print(f"Saved {mode} results to {save_path}")
        print(summary)

    # 清理显存
    del model
    del tokenizer
    torch.cuda.empty_cache()
    gc.collect()

print("\nAll models and prompts finished!")