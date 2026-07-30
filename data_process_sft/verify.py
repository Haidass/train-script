import json
import re
import tqdm

# 1. 读取原始数据集
with open("/home/wh/code/LlamaFactory-main/data/merged_0.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# 2. 定义要匹配的关键词（不区分大小写）
keywords = ["阶跃星辰", "StepFun", "step", "阶跃", "星辰"]
pattern = re.compile("|".join(keywords), re.IGNORECASE)

# 3. 筛选数据
filtered_data = []
for item in tqdm.tqdm(data):
    # 遍历每条对话的所有内容，检查是否包含关键词
    conversations = item.get("conversations", [])
    # 把所有对话内容拼接成文本用于检查
    all_text = " ".join([c.get("value", "") for c in conversations])
    
    # 如果包含任意关键词，保留这条数据
    if pattern.search(all_text):
        filtered_data.append(item)

# 4. 保存到新文件
with open("/home/wh/code/LlamaFactory-main/data/name0.json", "w", encoding="utf-8") as f:
    json.dump(filtered_data, f, ensure_ascii=False, indent=2)

# 输出结果
print(f"原始数据总数：{len(data)}")
print(f"筛选后数据总数：{len(filtered_data)}")
print("已保存到 name.json")