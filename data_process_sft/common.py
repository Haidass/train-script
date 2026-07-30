import logging
import asyncio
import os
import json
import requests
# from enum import StrEnum
from pydantic import BaseModel
from transformers import AutoTokenizer
from concurrent.futures import ThreadPoolExecutor, as_completed
from fastapi.responses import JSONResponse
from typing import (
    Callable,
    Generator,
    Dict,
    List,
    Any,
    Awaitable
)


# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s',
    handlers=[
        logging.StreamHandler()  # 输出到控制台
    ]
)

def get_logger(name):
    return logging.getLogger(name)

logger = get_logger(__name__)



class TokenLength:
    def __init__(self, model_path: str | None = None):
        model_path = "/mnt/models/MODELS/Qwen3.6-35B-A3B"
        if not model_path:
            raise ValueError("Model path must be provided via argument or BASE_LLM_PATH environment variable.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.safe_ratio = 0.8

    def count_tokens(self, text: str) -> int:
        """估算token数量"""
        if hasattr(self.tokenizer, "encode"):
            return len(self.tokenizer.encode(text))
        else:
            return len(self.tokenizer.encode(text, add_special_tokens=False)) 

    def get_token_len(self, text):
        tokenized_text = self.tokenizer(text, return_tensors="pt")
        token_count = tokenized_text.input_ids.shape[1]
        return token_count

    def check_text_length(self, text, max_length=60000):
        """
        判断文本长度是否超过指定的最大 token 数量
        :param text: 输入文本
        :param max_length: 最大 token 数量，默认为6000
        :return: 如果文本长度超过最大长度，返回True；否则返回False
        """
        token_count = self.count_tokens(text)
        logger.debug(f'token count{token_count}')
        return token_count > max_length

    # 估算当前总token数（粗略：每条消息额外+5 tokens用于role等元数据）
    def estimate_total_tokens(self, msgs):
            total = 0
            for msg in msgs:
                total += 5 + self.count_tokens(msg["content"])
            return total

    def truncate_messages(self, messages: list[dict], reserve_tokens: int = 512, max_length=60000) -> list[dict]:
        """
        截断messages，确保总token数 <= max_model_len * 0.8
        优先保留：system prompt + 最近对话
        """
        logger.info(f"message:{messages}")
        max_allowed = int(max_length * self.safe_ratio) - reserve_tokens
        
        total_tokens = self.estimate_total_tokens(messages)
        
        if total_tokens <= max_allowed:
            return messages  # 无需截断
        
        # 必须截断：保留system（如果有），从开头删除user/assistant轮次
        truncated = messages.copy()
        
        # 找到system消息位置（通常在开头）
        has_system = truncated and truncated[0].get("role") == "system"
        start_idx = 1 if has_system else 0  # 从第1轮对话开始删
        
        # 从最旧的对话轮次开始删除，直到满足长度要求
        while len(truncated) > (1 if has_system else 0) and self.estimate_total_tokens(truncated) > max_allowed:
            if start_idx < len(truncated):
                truncated.pop(start_idx)  # 删除最旧的非system消息
            else:
                break
        
        # 极端情况：连system都超长，强制截断content
        if self.estimate_total_tokens(truncated) > max_allowed:
            if truncated:
                truncated[-1]["content"] = truncated[-1]["content"][:max_allowed // 2]  # 保留最近消息的部分内容
        
        return truncated


def token_length():
    return  TokenLength()
