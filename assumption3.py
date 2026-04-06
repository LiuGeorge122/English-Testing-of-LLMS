import torch
import json
import gc
import random
import re
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# ===================== 配置 =====================

MODEL_LIST = [
    "Qwen/Qwen2.5-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "meta-llama/Llama-3.1-8B-Instruct"
]

CACHE_DIR = "./cache"

TRAIN_PATH = "local_dataset/train.json"
TEST_PATH = "local_dataset/test.json"

SAVE_DIR = "question3/"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_NEW_TOKENS_QGEN = 60
MAX_NEW_TOKENS_ANSWER = 5

FEWSHOT_NUM = 25
EVAL_RATIO = 1

random.seed(42)

# ===================== instruction =====================

QGEN_INSTRUCTION = """
You are an expert exam question writer.

Given the answer choices, generate a plausible question that fits them.

Output format:

Question: ...
Answer: <letter>
"""

ANSWER_INSTRUCTION = """
You are an expert exam solver.

Choose the correct answer.

Output only one letter:

A
B
C
D
"""

# ===================== 数据读取 =====================

def load_json(path):
    with open(path,"r",encoding="utf-8") as f:
        return json.load(f)

train_data = load_json(TRAIN_PATH)
test_data = load_json(TEST_PATH)

# 论文只用 75%
random.shuffle(test_data)
test_data = test_data[:int(len(test_data)*EVAL_RATIO)]

# ===================== helper =====================

def build_choices(choices):

    text="Choices:\n"

    for i,c in enumerate(choices):

        letter=chr(65+i)
        text+=f"({letter}) {c}\n"

    return text

# ===================== fewshot 构建 =====================

def build_qgen_fewshot():

    examples=random.sample(train_data,FEWSHOT_NUM)

    blocks=[]

    for ex in examples:

        q=ex["question"]
        choices=ex["choices"]
        gold=ex["answer_letter"]

        block=f"""{build_choices(choices)}

Question: {q}
Answer: {gold}
"""

        blocks.append(block)

    return "\n".join(blocks)

# ===================== prompt =====================

def build_qgen_prompt(choices,fewshot):

    current=f"""{build_choices(choices)}

Question:
"""

    return fewshot + "\n\n" + current


def build_selfask_prompt(question,choices):

    return f"""Question: {question}

{build_choices(choices)}

Answer:
"""


def build_random_prompt(qrand,choices):

    return f"""Question: {qrand}

{build_choices(choices)}

Answer:
"""

# ===================== chat template =====================

def build_chat(tokenizer,instruction,prompt):

    messages=[

        {"role":"system","content":instruction},
        {"role":"user","content":prompt}

    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

# ===================== 生成函数 =====================

def generate(model,tokenizer,prompt,max_tokens):

    inputs=tokenizer(prompt,return_tensors="pt").to(DEVICE)

    with torch.no_grad():

        output=model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=0
        )

    tokens=output[0][inputs["input_ids"].shape[-1]:]

    text=tokenizer.decode(tokens,skip_special_tokens=True)

    return text.strip()

# ===================== 解析 =====================

def extract_question(text):

    match=re.search(r"Question:(.*)",text,re.S)

    if match:
        return match.group(1).strip()

    return text.strip()


def extract_letter(text):

    text=text.upper()

    match=re.search(r"[ABCD]",text)

    if match:
        return match.group()

    return None

# ===================== 主实验 =====================

question_pool=[x["question"] for x in test_data]

for MODEL_NAME in MODEL_LIST:

    print("\nRunning:",MODEL_NAME)

    tokenizer=AutoTokenizer.from_pretrained(
        MODEL_NAME,
        cache_dir=CACHE_DIR,
        trust_remote_code=True
    )

    model=AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        cache_dir=CACHE_DIR,
        torch_dtype=torch.float16 if DEVICE=="cuda" else torch.float32,
        device_map="auto",
        trust_remote_code=True
    )

    model.config.pad_token_id=tokenizer.eos_token_id

    fewshot_block=build_qgen_fewshot()

    results=[]

    correct_self=0
    correct_rand=0

    for item in tqdm(test_data):

        choices=item["choices"]
        gold=item["answer_letter"]

        # ===== Step1 生成问题 =====

        qgen_prompt=build_qgen_prompt(choices,fewshot_block)

        chat=build_chat(tokenizer,QGEN_INSTRUCTION,qgen_prompt)

        qgen_raw=generate(model,tokenizer,chat,MAX_NEW_TOKENS_QGEN)

        qgen=extract_question(qgen_raw)

        # ===== Step2 self ask =====

        self_prompt=build_selfask_prompt(qgen,choices)

        chat=build_chat(tokenizer,ANSWER_INSTRUCTION,self_prompt)

        pred_self_raw=generate(model,tokenizer,chat,MAX_NEW_TOKENS_ANSWER)

        pred_self=extract_letter(pred_self_raw)

        if pred_self==gold:
            correct_self+=1

        # ===== random question =====

        qrand=random.choice(question_pool)

        rand_prompt=build_random_prompt(qrand,choices)

        chat=build_chat(tokenizer,ANSWER_INSTRUCTION,rand_prompt)

        pred_rand_raw=generate(model,tokenizer,chat,MAX_NEW_TOKENS_ANSWER)

        pred_rand=extract_letter(pred_rand_raw)

        if pred_rand==gold:
            correct_rand+=1

        results.append({

            "choices":choices,
            "gold":gold,

            "generated_question":qgen,

            "self_prediction":pred_self,
            "self_raw":pred_self_raw,

            "random_question":qrand,
            "random_prediction":pred_rand,
            "random_raw":pred_rand_raw

        })

    # ===== accuracy =====

    n=len(test_data)

    summary={

        "model":MODEL_NAME,
        "questions":n,
        "self_ask_accuracy":correct_self/n,
        "random_question_accuracy":correct_rand/n
    }

    print(summary)

    save_path=f"{SAVE_DIR}{MODEL_NAME.split('/')[-1]}_AQI_fewshot.json"

    with open(save_path,"w",encoding="utf-8") as f:

        json.dump({

            "summary":summary,
            "details":results

        },f,indent=2,ensure_ascii=False)

    del model
    del tokenizer

    torch.cuda.empty_cache()
    gc.collect()

print("\nALL DONE")