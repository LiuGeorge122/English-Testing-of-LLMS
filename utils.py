import json
import os

def load_dataset(path):
    """
    读取 JSON 数据集
    返回 list[dict] 格式
    """
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def format_prompt(item, give_question=True):
    """
    构建 prompt
    """
    if give_question:
        prompt = f"Question: {item['question']}\nChoices: {', '.join(item['choices'])}\nAnswer:"
    else:
        prompt = "Answer:"
    return prompt