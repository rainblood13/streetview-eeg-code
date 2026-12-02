try:
    from config import DATA_ROOT, RAW_DIR, PROJECT_ROOT, IMAGE_LIST_DIR, STIMULI_SOURCE_DIR
except ImportError:
    raise SystemExit("[config] copy config.example.py to config.py and fill in the paths")


import os
import random
import pandas as pd
import shutil
from pathlib import Path

# ========== 配置参数 ==========
root_folder = STIMULI_SOURCE_DIR  # street-view image library (see config.py)
output_folder = IMAGE_LIST_DIR  # output of the image lists (see config.py)
num_groups = 6  # 生成6组
images_per_category = 10  # 每类抽取10张
# ============================

# 支持的图片格式
image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}

# 创建输出文件夹
os.makedirs(output_folder, exist_ok=True)


# 获取所有子文件夹名称（5个文件夹）
def get_subfolders(folder):
    """获取根目录下的所有子文件夹"""
    subfolders = []
    for item in os.listdir(folder):
        item_path = os.path.join(folder, item)
        if os.path.isdir(item_path):
            subfolders.append(item_path)
    return subfolders


# 递归获取指定文件夹下所有图片
def get_images_in_folder(folder):
    """递归获取文件夹下所有图片文件"""
    image_files = []
    for root, dirs, files in os.walk(folder):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                full_path = os.path.join(root, file)
                image_files.append(full_path)
    return image_files


# 复制图片到目标文件夹
def copy_images_to_group(selected_images_dict, group_num):
    """
    将选中的图片复制到对应的组文件夹中
    selected_images_dict: {类别名: [图片路径列表]}
    group_num: 组编号 (1-10)
    """
    group_folder_name = f'list{group_num:02d}'
    group_folder_path = os.path.join(output_folder, group_folder_name)
    os.makedirs(group_folder_path, exist_ok=True)

    for category_name, image_paths in selected_images_dict.items():
        # 为每个类别创建子文件夹
        category_folder = os.path.join(group_folder_path, category_name)
        os.makedirs(category_folder, exist_ok=True)

        for image_path in image_paths:
            # 获取图片文件名
            image_filename = os.path.basename(image_path)
            # 目标路径
            dest_path = os.path.join(category_folder, image_filename)

            # 如果文件名冲突，添加编号
            counter = 1
            original_name = image_filename
            name_without_ext, ext = os.path.splitext(original_name)
            while os.path.exists(dest_path):
                new_name = f"{name_without_ext}_{counter}{ext}"
                dest_path = os.path.join(category_folder, new_name)
                counter += 1

            # 复制图片
            try:
                shutil.copy2(image_path, dest_path)
            except Exception as e:
                print(f"  复制失败: {image_path} -> {e}")


print("正在搜索图片文件，请稍候...")

# 获取5个类别文件夹
category_folders = get_subfolders(root_folder)
print(f"找到 {len(category_folders)} 个类别文件夹")

# 存储每个类别的所有图片
category_all_images = {}

for category_folder in category_folders:
    category_name = os.path.basename(category_folder)
    print(f"正在读取: {category_name}")
    category_images = get_images_in_folder(category_folder)
    category_all_images[category_name] = category_images
    print(f"  {category_name} 共有 {len(category_images)} 张图片")

# 检查图片数量是否足够
for category_name, images in category_all_images.items():
    if len(images) < images_per_category:
        print(f"⚠️  警告: {category_name} 只有 {len(images)} 张图片，少于需要的 {images_per_category} 张")

# 生成10组图片
for group_num in range(1, num_groups + 1):
    print(f"\n正在生成第 {group_num}/{num_groups} 组图片...")

    # 为每组设置不同的随机种子，确保每组不同
    random.seed(group_num * 777 + 123)

    # 从每个类别随机抽取10张
    selected_dict = {}  # 存储每个类别选中的图片

    for category_name, category_images in category_all_images.items():
        num_to_take = min(images_per_category, len(category_images))
        if num_to_take > 0:
            selected = random.sample(category_images, num_to_take)
            selected_dict[category_name] = selected
            print(f"  {category_name}: 抽取了 {len(selected)} 张")
        else:
            selected_dict[category_name] = []
            print(f"  {category_name}: 没有图片可抽取")

    # 复制图片到组文件夹
    print(f"  正在复制图片到 list{group_num:02d} 文件夹...")
    copy_images_to_group(selected_dict, group_num)
    print(f"  第 {group_num} 组图片复制完成")

    # 同时生成Excel和CSV文件（记录路径信息）
    all_selected_images = []
    for category_name, image_paths in selected_dict.items():
        for img_path in image_paths:
            all_selected_images.append({
                'Category': category_name,
                'File Path': img_path,
                'Filename': os.path.basename(img_path)
            })

    # 打乱顺序
    random.shuffle(all_selected_images)

    # 创建DataFrame
    df = pd.DataFrame(all_selected_images)
    df.insert(0, 'Index', range(1, len(df) + 1))

    # 保存为Excel文件（放在组文件夹内）
    excel_output = os.path.join(output_folder, f'list{group_num:02d}', f'image_list_{group_num:02d}.xlsx')
    df.to_excel(excel_output, index=False, engine='openpyxl')

    # 同时保存一个CSV版本
    csv_output = os.path.join(output_folder, f'list{group_num:02d}', f'image_list_{group_num:02d}.csv')
    df.to_csv(csv_output, index=False, encoding='utf-8-sig')

    print(f"  已保存列表文件到: {os.path.join(output_folder, f'list{group_num:02d}')}")

print(f"\n✅ 完成！共生成 {num_groups} 组图片列表")

# 生成汇总报告
summary_file = os.path.join(output_folder, 'summary.txt')
with open(summary_file, 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("图片列表生成汇总报告\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"图片源文件夹: {root_folder}\n")
    f.write(f"每类抽取数量: {images_per_category} 张\n")
    f.write(f"总类别数: {len(category_folders)} 类\n")
    f.write(f"生成组数: {num_groups} 组\n\n")

    f.write("各类别图片统计:\n")
    f.write("-" * 40 + "\n")
    for category_name, images in category_all_images.items():
        f.write(f"  {category_name}: {len(images)} 张\n")

    f.write("\n各组输出文件夹:\n")
    f.write("-" * 40 + "\n")
    for i in range(1, num_groups + 1):
        folder_path = os.path.join(output_folder, f'list{i:02d}')
        f.write(f"  list{i:02d}: {folder_path}\n")
        f.write(f"    ├── 类别文件夹 (5个)\n")
        f.write(f"    ├── image_list_{i:02d}.xlsx\n")
        f.write(f"    └── image_list_{i:02d}.csv\n")

    f.write("\n" + "=" * 60 + "\n")
    f.write(f"汇总报告生成时间: {pd.Timestamp.now()}\n")

print(f"汇总报告已保存到: {summary_file}")

# 打印文件夹结构示例
print("\n生成的文件夹结构示例:")
print(f"{output_folder}/")
print("├── list01/")
print("│   ├── 类别1/")
print("│   │   ├── 图片1.jpg")
print("│   │   ├── 图片2.jpg")
print("│   │   └── ... (10张)")
print("│   ├── 类别2/")
print("│   │   └── ... (10张)")
print("│   ├── ... (5个类别)")
print("│   ├── image_list_01.xlsx")
print("│   └── image_list_01.csv")
print("├── list02/")
print("│   └── ...")
print("├── ...")
print("└── list10/")
print("    └── ...")