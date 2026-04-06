import torch
import json
import gc
import random
import math
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

# ===================== 配置 =====================

MODEL_LIST = [
    #"Qwen/Qwen2.5-7B-Instruct",
    #"mistralai/Mistral-7B-Instruct-v0.2",
    "meta-llama/Llama-3.1-8B-Instruct"
]

CACHE_DIR = "./cache"

TRAIN_PATH = "local_dataset/train.json"
TEST_PATH = "local_dataset/test.json"

SAVE_DIR = "local_dataset/"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_NEW_TOKENS = 3
NUM_FEW_SHOT = 10

PROMPT_TYPES = [
    "individual_full",
    "individual_choice_only"
]

# ===================== instruction =====================

BASE_INSTRUCTION = """
You are an expert English language examiner.

Determine if the given choice is the correct answer.

Output ONLY:

True
or
False

Do not explain.
"""

# ===================== 数据读取 =====================

def load_dataset(path):
    with open(path,"r",encoding="utf-8") as f:
        return json.load(f)

# ===================== 展开数据 =====================

def build_individual_dataset(data):

    samples=[]

    for qid,item in enumerate(data):

        question=item["question"]
        choices=item["choices"]
        gold=item["answer_letter"]

        for i,c in enumerate(choices):

            letter=chr(65+i)

            label="True" if letter==gold else "False"

            samples.append({

                "question_id":qid,
                "question":question,
                "choice":c,
                "choice_letter":letter,
                "gold_letter":gold,
                "label":label

            })

    return samples

# ===================== few-shot =====================

def build_fewshot_block(train_data,prompt_type):

    true_examples=[]
    false_examples=[]

    for item in train_data:

        q=item["question"]
        gold=item["answer_letter"]

        for i,c in enumerate(item["choices"]):

            letter=chr(65+i)

            if letter==gold:
                true_examples.append((q,c))
            else:
                false_examples.append((q,c))

    k_true=math.ceil(NUM_FEW_SHOT/2)
    k_false=math.floor(NUM_FEW_SHOT/2)

    true_examples=random.sample(true_examples,k_true)
    false_examples=random.sample(false_examples,k_false)

    examples=[]

    for q,c in true_examples:

        if prompt_type=="individual_full":

            text=f"""Question:
{q}

Choice:
{c}

Answer: True"""

        else:

            text=f"""Choice:
{c}

Answer: True"""

        examples.append(text)

    for q,c in false_examples:

        if prompt_type=="individual_full":

            text=f"""Question:
{q}

Choice:
{c}

Answer: False"""

        else:

            text=f"""Choice:
{c}

Answer: False"""

        examples.append(text)

    random.shuffle(examples)

    return "\n\n".join(examples)

# ===================== prompt =====================

def build_prompt(sample,fewshot,prompt_type):

    if prompt_type=="individual_full":

        current=f"""
Question:
{sample['question']}

Choice:
{sample['choice']}

Answer:
"""

    else:

        current=f"""
Choice:
{sample['choice']}

Answer:
"""

    if fewshot:
        return fewshot+"\n\n"+current

    return current

# ===================== chat template =====================

def build_chat_input(tokenizer,user_text):

    messages=[

        {"role":"system","content":BASE_INSTRUCTION},

        {"role":"user","content":user_text}

    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

# ===================== 解析输出 =====================

def extract_prediction(output_ids,input_len,tokenizer):

    tokens=output_ids[0][input_len:]

    text=tokenizer.decode(tokens,skip_special_tokens=True).strip()

    low=text.lower()

    if low.startswith("true"):
        return "True",text

    if low.startswith("false"):
        return "False",text

    return None,text

# ===================== 评分函数 =====================

def calculate_group_score(group_results):

    C_true=set(

        r["choice_letter"]

        for r in group_results

        if r["prediction"]=="True"

    )

    c_g=group_results[0]["gold_letter"]

    if len(C_true)==0:

        return 0.25

    elif c_g not in C_true:

        return 0

    else:

        return 1/len(C_true)

# ===================== 数据准备 =====================

train_data=load_dataset(TRAIN_PATH)
test_data=load_dataset(TEST_PATH)

test_samples=build_individual_dataset(test_data)

print("Total expanded samples:",len(test_samples))

# ===================== 主循环 =====================

for MODEL_NAME in MODEL_LIST:

    print("\nRunning",MODEL_NAME)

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

    gen_config=GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=0
    )

    model.eval()

    for prompt_type in PROMPT_TYPES:

        print("\nPrompt:",prompt_type)

        fewshot=build_fewshot_block(train_data,prompt_type)

        all_predictions=[]

        for sample in tqdm(test_samples):

            user_prompt=build_prompt(sample,fewshot,prompt_type)

            chat_text=build_chat_input(tokenizer,user_prompt)

            inputs=tokenizer(chat_text,return_tensors="pt").to(DEVICE)

            with torch.no_grad():

                output=model.generate(
                    **inputs,
                    generation_config=gen_config
                )

            pred,raw=extract_prediction(
                output,
                inputs["input_ids"].shape[-1],
                tokenizer
            )

            all_predictions.append({

                "question_id":sample["question_id"],
                "question":sample["question"],
                "choice":sample["choice"],
                "choice_letter":sample["choice_letter"],
                "gold_letter":sample["gold_letter"],
                "true_label":sample["label"],
                "prediction":pred,
                "raw_output":raw,
                "prompt":user_prompt
            })

        # ===================== 按题分组 =====================
        grouped={}

        for p in all_predictions:

            grouped.setdefault(p["question_id"],[]).append(p)

        group_details=[]
        group_scores=[]

        for qid,group in grouped.items():

            group.sort(key=lambda x:x["choice_letter"])

            score=calculate_group_score(group)

            C_true=[

                r["choice_letter"]

                for r in group

                if r["prediction"]=="True"

            ]

            group_details.append({

                "question_id":qid,
                "question":group[0]["question"],
                "gold_letter":group[0]["gold_letter"],
                "C_true":C_true,
                "score":score,
                "choices":[{

                    "letter":r["choice_letter"],
                    "text":r["choice"],
                    "prediction":r["prediction"],
                    "true_label":r["true_label"],
                    "raw_output":r["raw_output"]

                } for r in group]

            })

            group_scores.append(score)

        acc=sum(group_scores)/len(group_scores)

        summary={

            "model":MODEL_NAME,
            "prompt":prompt_type,
            "questions":len(group_scores),
            "accuracy":acc
        }

        print(summary)

        save_path=f"{SAVE_DIR}{MODEL_NAME.split('/')[-1]}_{prompt_type}_FULL.json"

        with open(save_path,"w",encoding="utf-8") as f:

            json.dump({

                "summary":summary,
                "group_details":group_details,
                "individual_predictions":all_predictions

            },f,indent=2,ensure_ascii=False)

        print("saved:",save_path)

    del model
    del tokenizer
    torch.cuda.empty_cache()
    gc.collect()

print("\nALL DONE")