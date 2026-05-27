import math
import numpy as np
import torch
import torchvision.transforms as T
from decord import VideoReader, cpu
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
import random
import glob
import os
import sys
import logging

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def load_image(image_file, input_size=448, max_num=12):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values

def split_model(model_name):
    device_map = {}
    world_size = torch.cuda.device_count()
    num_layers = {
        'InternVL2-1B': 24, 'InternVL2-2B': 24, 'InternVL2-4B': 32, 'InternVL2-8B': 32,
        'InternVL2-26B': 48, 'InternVL2-40B': 60, 'InternVL2-Llama3-76B': 80}[model_name]
    # Since the first GPU will be used for ViT, treat it as half a GPU.
    num_layers_per_gpu = math.ceil(num_layers / (world_size - 0.5))
    num_layers_per_gpu = [num_layers_per_gpu] * world_size
    num_layers_per_gpu[0] = math.ceil(num_layers_per_gpu[0] * 0.5)
    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f'language_model.model.layers.{layer_cnt}'] = i
            layer_cnt += 1
    device_map['vision_model'] = 0
    device_map['mlp1'] = 0
    device_map['language_model.model.tok_embeddings'] = 0
    device_map['language_model.model.embed_tokens'] = 0
    device_map['language_model.output'] = 0
    device_map['language_model.model.norm'] = 0
    device_map['language_model.lm_head'] = 0
    device_map[f'language_model.model.layers.{num_layers - 1}'] = 0

    return device_map

def get_random_test_images(base_path, n=5):
    """
    base_path: 你的数据集根目录，例如 /root/great/GREAT_code/Data/Unseen_obj/Img/test
    """
    # 使用 glob 递归搜索所有 .jpg 文件
    search_pattern = os.path.join(base_path, "**/*.jpg")
    all_images = glob.glob(search_pattern, recursive=True)

    if not all_images:
        print("未找到图片，请检查路径！")
        return []

    # 随机抽样
    sampled_images = random.sample(all_images, min(n, len(all_images)))
    return sampled_images

def setup_logging():
    log_format = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # 1. 写入文件
    file_handler = logging.FileHandler('audit_4b.log', mode='w', encoding='utf-8')
    file_handler.setFormatter(log_format)
    logger.addHandler(file_handler)

    # 2. 输出到控制台
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_format)
    logger.addHandler(console_handler)
    return logger

def main():
    logger = setup_logging()
    data_root = '/root/great/GREAT_code/Data/Unseen_obj/Img/test'
    images = get_random_test_images(data_root, n=5)
    print("\n>>> 抽样结果：")
    for i, path in enumerate(images):
        print(f"[{i + 1}] {path}")
        logger.info(f"[{i + 1}] {path}")

    path = 'OpenGVLab/InternVL2-4B'
    logger.info(f"正在加载模型: {path}")
    device_map = split_model('InternVL2-4B')
    model = AutoModel.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        #load_in_8bit=True,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map=device_map).eval()
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)

    # set the max number of tiles in `max_num`
    generation_config = dict(max_new_tokens=1024, do_sample=True)
    output_md = "audit_results_4b.md"
    with open(output_md, "w", encoding="utf-8") as f:

        for idx, image_path in enumerate(images):
            img_name = image_path.split('/')[-1]
            obj_name = image_path.split('/')[-4]
            logger.info(f"[{idx + 1}/{len(images)}] 正在处理: {img_name} (类别: {obj_name})")
            f.write(f"## {idx + 1}. {obj_name} ({img_name})\n")
            pixel_values = load_image(image_path, max_num=12).to(torch.bfloat16).cuda()
            object = image_path.split('/')[-4]

            question1 = f'Point out which part of the {object} in the image interacts with the person. If this part is different from the part of the {object} shown in the image that performs the main function, point out the part of the {object} that performs the main function shown in the image.'
            response1, history = model.chat(tokenizer, pixel_values, question1, generation_config, history=None, return_history=True)
            print(f'{response1}')
            f.write(f"- **Q1**: {response1}\n")

            question2 = f'Explain why this part can interact from the geometric structure of the {object}. Just give the final result in one sentence.'
            response2, history = model.chat(tokenizer, pixel_values, question2, generation_config, history=history, return_history=True)
            print(f'{response2}')
            f.write(f"- **Q2**: {response2}\n")

            question3 = f'Describe the interaction between {object} and the person in the image, including the interaction type, the interaction part of the {object}, and the interaction part of the person.'
            response3, history= model.chat(tokenizer, pixel_values, question3, generation_config, history=history, return_history=True)
            print(f'{response3}')
            f.write(f"- **Q3**: {response3}\n")

            question4 = f'List two interactions that describe additional common interactions that the {object} can interact with people, including the interaction type, the interaction part of the {object}, and the interaction part of the person.'
            response4, history= model.chat(tokenizer, pixel_values, question4, generation_config, history=history, return_history=True)
            print(f'{response4}')
            f.write(f"- **Q4**: {response4}\n")
            '''
            Sample output
            1. the spout of kettle.
            2. a narrow opening, a slight curve and the spout's position at the top of the kettle.
            3. pour the liquid from the spout of the kettle using people’s hand
            4. grasp the kettle using person's hand around middle body, open the kettle using people's fingers on the lid
            
            object knowledge: the spout of kettle: a narrow opening, a slight curve and the spout's position at the top of the kettle.
            affordance/human knowledge: pour the liquid from the spout of the kettle using people’s hand, grasp the kettle using person's hand around handle, open the kettle using people's fingers on the lid
            '''

if __name__ == '__main__':
    main()