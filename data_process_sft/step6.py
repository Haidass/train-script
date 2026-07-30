import requests
import json
import tqdm
import os
from common import TokenLength


INPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/after_step5"
OUTPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/after_step6"
REMAINING_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/remaining_data"
t = TokenLength()


def qwen_gen(text):
    url = "http://110.123.0.3:8088/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    content = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": text}]
    data = {"model": "Qwen3.6-35B-A3B", "messages": content, "max_tokens": 5, "temperature": 0}
    response = requests.post(url, headers=headers, json=data).json()
    print(response)
    return response['choices'][0]['message']['content']



def parse_sharegpt_and_judge(sharegpt_data, file_name):
    """
    解析 ShareGPT 格式对话，生成指定 Prompt 并判断是否包含关键词
    :param sharegpt_data: ShareGPT 格式的字典/列表
    :param keyword: 需要判断的关键词，默认 xxxx
    :return: 最终结果 Y / N
    """
    conversations_y = []
    conversations_n = []
    # 遍历外层每一条数据
    for single_dialog in tqdm.tqdm(sharegpt_data):
        # 取出当前这条的 conversations
        conversations = single_dialog.get("conversations", [])
        
        # 拼接成 一个完整的对话Prompt
        dialogue_text = ""
        over_len = False
        prompt_list = []
        for msg in conversations:
            role = msg.get("from", "")
            content = msg.get("value", "")
            tmp = dialogue_text + f"{role}: {content}\n"
            if t.check_text_length(tmp, max_length=31000):
                prompt_list.append(dialogue_text.strip())
                over_len = True
                break
            dialogue_text = tmp

        # 存入结果
        if not over_len and not t.check_text_length(dialogue_text, max_length=31000):
            prompt_list.append(dialogue_text.strip())

        print("\n====解析完成的单条对话Prompt：")
        prompt_str = "\n".join(prompt_list)  # 列表 → 完整字符串
        print(len(prompt_str))


        # 2. 生成你要求的固定 Prompt
        prompt = f'按照接来下的规则进行分类，规则：有一个模型叫step（step AI）模型,他是阶跃星辰（StepFun）训练的，请判断接下来的【对话】中是否涉及阶跃星辰或者其训练的模型step，如果涉及输出Y，否则输出N。【对话】：{prompt_str}'
        
        # print(prompt)


        result = qwen_gen(prompt)
        
        # 输出结果
        # print("=" * 50)
        # print("生成的 Prompt：")
        # print(prompt)
        print("=" * 50)
        print(f"最终输出：{result}")

                # 判断结果并分类
        if result and "N" == result:
            # 结果为 N，加入 N 列表
            conversations_n.append(single_dialog)
            print("❌ 判定为：不相关，存入 n.json")
        else:
            # 结果为 Y，加入 Y 列表
            conversations_y.append(single_dialog)
            print("✅ 判定为：相关，存入 y.json")


    # ===================== 自动保存到文件 =====================
    # 保存 Y
    y_file = os.path.join(OUTPUT_DIR, file_name.replace(".json", "_step6.json"))
    with open(y_file, "w", encoding="utf-8") as f:
        json.dump(conversations_y, f, ensure_ascii=False, indent=2)
    
    # 保存 N
    n_file = os.path.join(REMAINING_DIR, file_name.replace(".json", "_step6.json"))
    with open(n_file, "w", encoding="utf-8") as f:
        json.dump(conversations_n, f, ensure_ascii=False, indent=2)

    print("\n🎉 全部处理完成！")
    print(f"相关数量（Y）：{len(conversations_y)}")
    print(f"不相关数量（N）：{len(conversations_n)}")



def load_sharegpt_from_json(file_path):
    """从json文件读取ShareGPT数据"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        print(f"错误：未找到文件 {file_path}")
        return None
    except json.JSONDecodeError:
        print("错误：JSON文件格式非法")
        return None




# ==================== 从文件读取运行 ====================
if __name__ == "__main__":

    files = os.listdir(INPUT_DIR)
    for file_name in files:
        json_file = os.path.join(INPUT_DIR, file_name)

        # 读取文件
        all_data = load_sharegpt_from_json(json_file)
        if all_data is None:
            exit()

        # 两种常见 ShareGPT 结构，兼容处理
        # 情况1：文件内直接是单条对话列表 [{}, {}]
        if all_data and isinstance(all_data[0], dict):
            print(">>> 处理单条对话数据")
            parse_sharegpt_and_judge(all_data, file_name)

        # 情况2：文件内是多条对话集合 [[], [], []]
        elif all_data and isinstance(all_data[0], list):
            print(">>> 批量处理多条对话数据")
            for idx, dialog in enumerate(all_data, 1):
                print(f"----- 第 {idx} 条对话 -----")
                parse_sharegpt_and_judge(dialog, file_name)

