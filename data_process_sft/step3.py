import json
import re
import tqdm
import os

INPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/sharegpt_merged"
REMAINING_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/remaining_data"
OUTPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/after_step3"

def fileter():
    """
    根据指定关键词过滤对话数据集
    功能：将原始json对话数据分为两类：含阶跃星辰相关关键词数据、不含关键词剩余数据，并分别保存文件
    :param file_index: 文件编号，用于拼接输入输出文件名，循环处理0~8号数据集
    """
    # 1. 读取对应编号的原始合并数据集json文件
    files = os.listdir(INPUT_DIR)
    for file_name in files:
        input_file = os.path.join(INPUT_DIR, file_name)
        remaining_file = os.path.join(REMAINING_DIR, file_name.replace(".json", "_step3.json"))
        filter_out_path = os.path.join(OUTPUT_DIR, file_name.replace(".json", "_filter.json"))
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 2. 定义需要过滤匹配的关键词列表，包含中英文相关标识
        keywords = ["阶跃星辰", "StepFun", "step", "阶跃", "星辰"]
        # 编译正则表达式，多关键词或匹配，忽略大小写
        pattern = re.compile("|".join(keywords), re.IGNORECASE)

        # 3. 初始化两个列表分别存储两类数据
        filtered_data = []  # 包含关键词的对话数据
        remaining_data = [] # 不包含任何关键词的对话数据
        # 遍历全部数据，tqdm展示处理进度条
        for item in tqdm.tqdm(data):
            # 获取当前样本下的对话列表，无则返回空列表
            conversations = item.get("conversations", [])
            # 拼接当前样本所有对话文本内容，用于统一关键词检索
            all_text = " ".join([c.get("value", "") for c in conversations])
            
            # 正则匹配文本中是否存在目标关键词
            if pattern.search(all_text):
                filtered_data.append(item)
            else:
                remaining_data.append(item)

        # 4. 保存筛选出的含关键词数据到name{file_index}.json
        with open(filter_out_path, "w", encoding="utf-8") as f:
            json.dump(filtered_data, f, ensure_ascii=False, indent=2)

        print('save remove start.')
        # 5. 保存剔除关键词内容后剩余的全部数据到remaining_data{file_index}.json
        with open(remaining_file, "w", encoding="utf-8") as f:
            json.dump(remaining_data, f, ensure_ascii=False, indent=2)
        print('save remove end.')

        # 打印统计信息：原始总量、提取出的数据量、剩余数据量
        print(f"原始数据总数：{len(data)}")
        print(f"筛选后（含关键词）数据总数：{len(filtered_data)}")
        print(f"剔除后（不含关键词）剩余数据总数：{len(remaining_data)}")
        print(f"文件{file_name}处理完成，已保存：name{file_name}.json（筛选结果）、remaining_data{file_name}.json（剔除后数据）")


if __name__ == '__main__':
    fileter()