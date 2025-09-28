import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import os
from PIL import Image


class MedicalImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): 所有患者的根目录
            transform (callable, optional): 需要对图像进行的变换
        """
        self.root_dir = root_dir
        self.transform = transform
        self.patient_data = []

        # 遍历数据文件夹结构，按患者ID为单位
        for patient_folder in os.listdir(root_dir):
            patient_path = os.path.join(root_dir, patient_folder)  # 使用 root_dir 确保路径正确
            if os.path.isdir(patient_path):  # 确保是患者文件夹
                patient_images = []
                # 遍历患者文件夹中的每次检查
                for checkup_folder in os.listdir(patient_path):
                    checkup_path = os.path.join(patient_path, checkup_folder)  # 确保是检查文件夹
                    if os.path.isdir(checkup_path):
                        # 遍历每次检查中的每个影像文件夹
                        for slice_folder in os.listdir(checkup_path):
                            slice_path = os.path.join(checkup_path, slice_folder)
                            img_path = os.path.join(slice_path, "img.png")  # 正确构建 img.png 的路径
                            if os.path.exists(img_path):
                                patient_images.append(img_path)  # 添加所有的影像路径
                if patient_images:
                    self.patient_data.append((patient_folder, patient_images))  # 保存患者ID和该患者所有图像路径


    def __len__(self):
        return len(self.patient_data)

    def __getitem__(self, idx):
        patient_id, image_paths = self.patient_data[idx]  # 获取患者ID和所有图像路径
        images = []

        for img_path in image_paths:
            # print(f"Attempting to load image: {img_path}")  # 调试用，打印路径
            image = Image.open(img_path).convert("RGB")  # 读取图像，并确保是RGB格式
            if self.transform:
                image = self.transform(image)
            images.append(image)

        return patient_id, image_paths, images  # 返回患者ID和所有图像


# 加载预训练的 ResNet 模型
def create_resnet_model():
    model = models.resnet50(weights=ResNet50_Weights.DEFAULT)

    # 去掉 ResNet 最后的全连接层，保留特征提取部分
    model = nn.Sequential(*list(model.children())[:-1])

    # 冻结模型的参数，不进行梯度更新
    for param in model.parameters():
        param.requires_grad = False

    return model


# 数据预处理
def get_data_loader(data_dir, batch_size=1):
    # 定义转换，包括 resize 和归一化
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = MedicalImageDataset(root_dir=data_dir, transform=transform)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return data_loader


# 提取特征并保存
def extract_features(model, data_loader, device, save_dir):
    model.to(device)
    model.eval()  # 设置为评估模式

    os.makedirs(save_dir, exist_ok=True)

    # 遍历每个患者
    for batch_idx, (patient_id, img_paths, patient_images) in enumerate(data_loader):
        feature_path = os.path.join(save_dir, f'{patient_id}_features.pt')

        # 检查特征文件是否已经存在，存在则跳过
        if os.path.exists(feature_path):
            print(f"Features for patient {patient_id} already exist. Skipping...")
            continue

        patient_features = []  # 用于存储该患者的所有图像的特征

        for images in patient_images:  # 遍历患者的每一张图像
            images = images.to(device)

            with torch.no_grad():
                # 提取特征
                features = model(images).squeeze(-1).squeeze(-1)  # [batch_size, 2048]
                patient_features.append(features.cpu())  # 将特征加入列表

        # 拼接所有切片的特征 (不再是平均，而是直接拼接)
        patient_features_tensor = torch.cat(patient_features, dim=0)  # 拼接

        # 保存患者的特征
        torch.save(patient_features_tensor, feature_path)
        print(f"Processed patient {patient_id}, saved features to {feature_path}.")


# 主函数
def main(data_dir, save_dir, device='cuda'):
    # 加载模型
    model = create_resnet_model()

    # 加载数据
    data_loader = get_data_loader(data_dir)

    # 提取特征并保存
    extract_features(model, data_loader, device, save_dir)


# 运行示例
if __name__ == "__main__":
    data_dir = "images"  # 图像文件夹根路径
    save_dir = "features"  # 保存特征的路径

    # 设备：CUDA 或 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 提取并保存特征
    main(data_dir, save_dir, device)
