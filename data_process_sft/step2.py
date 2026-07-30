import json
import os
from collections import defaultdict

def convert_flash_sft_to_sharegpt(raw_data):
    """
    过滤原始ShareGPT格式数据，剔除包含工具调用的对话样本
    仅做过滤校验，不修改对话内from/value字段结构，直接复用原有对话内容

    Args:
        raw_data (list): 原始分片json数据，列表内每条元素为{"conversations": [{}]}对话样本

    Returns:
        list: 过滤后的干净ShareGPT格式对话列表，剔除含tools字段消息的整条样本
    """
    sharegpt_list = []

    for item in raw_data:
        convs = item.get("conversations", [])
        
        # 规则：任意一条有 tools 字段 → 直接丢弃整条样本
        if any("tools" in msg for msg in convs):
            continue

        new_conv = []
        for msg in convs:
            role = msg.get("from", "")
            content = msg.get("value", "")
            new_conv.append({
                "from": role,
                "value": content
            })
        
        sharegpt_list.append({"conversations": new_conv})
    return sharegpt_list


if __name__ == "__main__":
    # ====================== 请修改这里的路径 ======================
    # 原始文件所在目录（99个chunk_*.json）
    INPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/sharegpt_converted"
    # 合并后文件保存目录
    OUTPUT_DIR = "/mnt/models/DATA_INIT/Step-3.5-Flash-SFT/json/sharegpt_merged"
    # 每多少个文件合并成1个
    MERGE_COUNT = 10
    # =============================================================

    # 自动创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 收集所有 chunk_*.json 并排序（保证0,1,2...顺序）
    all_files = []
    for filename in os.listdir(INPUT_DIR):
        if filename.startswith("chunk_") and filename.endswith(".json"):
            all_files.append(filename)
    
    # 按数字排序：chunk_0, chunk_1 ... chunk_99
    all_files.sort(key=lambda x: int(x.replace("chunk_", "").replace(".json", "")))
    print(f"✅ 找到 {len(all_files)} 个待处理文件")

    # 2. 分组：每10个一组
    merged_groups = defaultdict(list)
    for idx, filename in enumerate(all_files):
        group_num = idx // MERGE_COUNT  # 0,0,...0(10个),1,1,...
        merged_groups[group_num].append(filename)

    # 3. 逐组转换 + 合并
    for group_num, file_list in merged_groups.items():
        merged_data = []
        
        print(f"\n===== 正在合并第 {group_num} 组（共{len(file_list)}个文件）=====")
        
        for filename in file_list:
            input_path = os.path.join(INPUT_DIR, filename)
            print(f"  处理：{filename}")
            
            # 读取 + 转换
            with open(input_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
            converted = convert_flash_sft_to_sharegpt(raw_data)
            
            # 追加到合并列表
            merged_data.extend(converted)
        
        # 保存合并后的大文件
        output_file = os.path.join(OUTPUT_DIR, f"merged_{group_num}.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(merged_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ 合并完成：{output_file}  | 总对话条数：{len(merged_data)}")

    print("\n🎉 全部转换 + 合并完成！共生成", len(merged_groups), "个合并文件")
