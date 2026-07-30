import json
import os

def convert_flash_sft_to_sharegpt(raw_data):
    """
    将 Step-3.5-Flash-SFT 原始对话数据集转换为 ShareGPT 标准对话格式
    过滤规则：对话中任意消息包含 tools 字段则丢弃整条样本
    角色映射规则：system->system、user->human、assistant->gpt

    Args:
        raw_data (list): Flash-SFT 原始数据集列表，每条元素包含 conversations 对话数组
            单条样本结构示例：{"conversations": [{"role": "user", "content": "xxx"}, ...]}

    Returns:
        list: ShareGPT 格式数据集列表，每条结构 {"conversations": [{"from": "human/gpt/system", "value": "文本内容"}]}
    """
    sharegpt_list = []
    # 角色映射
    role_map = {
        "system": "system",
        "user": "human",
        "assistant": "gpt"
    }

    for item in raw_data:
        convs = item.get("conversations", [])
        
        # 规则：任意一条有 tools 字段 → 直接丢弃整条样本
        if any("tools" in msg for msg in convs):
            continue

        new_conv = []
        for msg in convs:
            role = msg.get("role", "")
            content = msg.get("content", "")
            # 映射为 shareGPT 标准 human/gpt/system
            from_role = role_map.get(role, role)
            new_conv.append({
                "from": from_role,
                "value": content
            })
        
        sharegpt_list.append({"conversations": new_conv})
    return sharegpt_list


if __name__ == "__main__":
    # ====================== 请修改这里的路径 ======================
    # 原始文件所在目录（你99个chunk_*.json的文件夹）
    INPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/general"
    # 转换后文件保存目录（会自动创建）
    OUTPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/sharegpt_converted"
    # =============================================================

    # 自动创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 遍历目录下所有 .json 文件
    for filename in os.listdir(INPUT_DIR):
        # 只处理 chunk_ 开头的 json 文件（匹配你的 chunk_0.json ...）
        if filename.startswith("chunk_") and filename.endswith(".json"):
            input_path = os.path.join(INPUT_DIR, filename)
            output_path = os.path.join(OUTPUT_DIR, filename)

            print(f"正在处理：{input_path}")
            
            # 读取原始数据
            with open(input_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
            
            # 转换格式
            res = convert_flash_sft_to_sharegpt(raw_data)
            
            # 保存结果
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)
            
            print(f"保存完成：{output_path}\n")

    print("✅ 所有99个文件批量转换完成！")

