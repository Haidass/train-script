import json
import re
import tqdm
import os

INPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/after_step4"
OUTPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/after_step5"
REMAINING_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/remaining_data"


def fileter():
    """
    根据指定关键词过滤单份对话数据集
    将包含阶跃相关关键词的数据单独抽取，剩余数据另外保存
    :param file_index: 文件编号，用于拼接原始文件名 name_{file_index}_replace.json
    """
    # 1. 读取原始数据集
    files = os.listdir(INPUT_DIR)
    for file_name in tqdm.tqdm(files):
        input_file = os.path.join(INPUT_DIR, file_name)
        dirty_file = os.path.join(OUTPUT_DIR, file_name.replace(".json", "_dirty.json"))
        cleaned_file = os.path.join(REMAINING_DIR, file_name.replace(".json", "_step5.json"))
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 2. 定义要匹配的关键词（不区分大小写）
        keywords = ["阶跃星辰", "StepFun", "step", "阶跃", "星辰"]
        pattern = re.compile("|".join(keywords), re.IGNORECASE)

        # 3. 筛选数据
        filtered_data = []
        remaining_data = []
        for item in tqdm.tqdm(data):
            # 遍历每条对话的所有内容，检查是否包含关键词
            conversations = item.get("conversations", [])
            # 把所有对话内容拼接成文本用于检查
            all_text = " ".join([c.get("value", "") for c in conversations])
            
            # 如果包含任意关键词，保留这条数据
            if pattern.search(all_text):
                filtered_data.append(item)
            else:
                remaining_data.append(item)

        # 5. 保存包含关键词的数据
        with open(dirty_file, "w", encoding="utf-8") as f:
            json.dump(filtered_data, f, ensure_ascii=False, indent=2)

        # 6. 保存剔除后剩下的数据
        with open(cleaned_file, "w", encoding="utf-8") as f:
            json.dump(remaining_data, f, ensure_ascii=False, indent=2)

        # 输出结果
        print(f"原始数据总数：{len(data)}")
        print(f"筛选后（含关键词）数据总数：{len(filtered_data)}")
        print(f"剔除后（不含关键词）剩余数据总数：{len(remaining_data)}")
        print("已保存：name0.json（筛选结果）、remaining_data.json（剔除后数据）")


if __name__ == '__main__':
    fileter()

