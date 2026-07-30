import json
import re
import os
import tqdm

# ===================== 配置 =====================
INPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/after_step3"
OUTPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/after_step4"


def replace():
    """
    批量替换指定编号JSON数据集中的关键词文本
    功能：读取name{i}.json对话数据，递归遍历所有文本字段，将阶跃星辰/StepFun/Step相关标识替换为华为/haida相关标识，输出替换后的新JSON文件
    :param i: 文件编号，用于拼接输入文件name{i}.json与输出文件名，循环处理0~9号文件
    """
    files = os.listdir(INPUT_DIR)
    for file_name in tqdm.tqdm(files):
        input_file = os.path.join(INPUT_DIR, file_name)
        output_file = os.path.join(OUTPUT_DIR, file_name.replace(".json", "_replace.json"))
        # 1. 读取超大JSON
        print("正在读取文件...")
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # ShareGPT格式是一个列表，直接取列表
        if not isinstance(data, list):
            print("❌ 错误：JSON 根不是列表，不是标准 ShareGPT 格式")
            exit()

        total = len(data)
        print(f"总对话条数：{total}")

        # 2. 替换规则
        patterns = [
            ("由StepFun研发",  "由华为数据存储软件特战队研发"),
            ("**阶跃星辰（StepFun）**",  "**华为数据存储软件特战队**"),
            ("**阶跃星辰（StepFun）**",  "**华为数据存储软件特战队**"),
            ("**Step AI（Step 模型）**",  "**haida AI（haida 模型）**"),
            ("**Step（Step模型）**",  "**haida AI（haida模型）**"),
            ("**StepFun（阶跃星辰）**",  "**HUAWEI DS DA**"),
            ("**StepFun**",  "**HUAWEI DS DA**"),
            ("阶跃星辰",  "华为数据存储软件特战队"),
            ("**Step模型**",  "**haida模型**"),
            ("**Step 模型",  "**haida模型"),
            ("**Step模型",  "**haida模型"),
            ("**Step AI**",  "**haida AI**"),
            ("**StepFun",  "**HUAWEI DS DA"),
            ("**Step**",  "**haida**"),
            ("StepFun",  "华为数据存储软件特战队"),
            ("Step-fun",  "HUAWEI"),
            ("**Step model**",  "**haida model**"),
            ("**Step AI",  "**haida AI"),
            ("**Step",  "**haida"),
            ("step模型",  "haida模型"),
            ("step AI",  "haida AI"),
            ("“StepAI",  "“haidaAI"),
            ("“Step,",  " “haida,"),
            ("“Step，",  " “haida，"),
            ("Step是",  "haida是"),
            ("是Step",  "是haida"),
            ("“Step”",  "“haida”"),
            ("叫Step",  "叫haida"),
            ("haida-fun",  "HUAWEI"),
            ("Step Fun",  "HUAWEI"),
            ("I’m Step",  "I’m haida"),
            ("I am Step",  "I am haida"),
            ("you are Step",  "you are haida"),
            ("（Step）",  "（haida）"),
            ("step 模型",  "haida 模型"),
            ("(Step)**",  "(haida)**"),
            ("you Step",  "you haida"),
            ("the Step model",  "the haida model"),
            ("between Step and",  "between haida and"),
            ("作为Step",  "作为haida"),
            ("Step AI）",  "haida AI）"),
            ("StepAI",  "haidaAI"),
            ("your name Step",  "your name haida"),
            ("Step from 华为",  "haida from 华为"),
            ("Step by 华为",  "haida by 华为"),
            ("Step is a",  "haida is a"),
        ]

        def replace_text(obj):
            if isinstance(obj, dict):
                return {k: replace_text(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [replace_text(item) for item in obj]
            elif isinstance(obj, str):
                for old, new in patterns:
                    obj = obj.replace(old, new)
                return obj
            else:
                return obj

        # 3. 批量替换
        print("正在替换文本...")
        modified_data = [replace_text(item) for item in data]


        # 保存文件
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(modified_data, f, ensure_ascii=False, indent=2)
        print(f"✅ 已保存：{output_file} ({len(modified_data)} 条)")


if __name__ == '__main__':
    replace()