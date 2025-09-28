import torch
import torch.nn as nn
from transformers import BertTokenizerFast, BertForTokenClassification, BertModel
from transformers import Trainer, TrainingArguments
import numpy as np
from datasets import Dataset
import fasttext
import os

# 确保使用GPU训练
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载数据
processed_data_file = 'data/CHIP-CDEE/processed_data.pt'
tokenized_inputs = torch.load(processed_data_file, map_location=torch.device('cpu'))
train_dataset = Dataset.from_dict(tokenized_inputs)

# 加载预训练的BERT模型和tokenizer
tokenizer = BertTokenizerFast.from_pretrained('bert-base-chinese/snapshots/8d2a91f91cc38c96bb8b4556ba70c392f8d5ee55/')
num_labels = len(set([label for label_map in tokenized_inputs["labels"] for label in label_map]))
bert_model = BertForTokenClassification.from_pretrained(
    'bert-base-chinese/snapshots/8d2a91f91cc38c96bb8b4556ba70c392f8d5ee55',
    num_labels=num_labels
)

# 检查fastText模型是否已经训练完成
fasttext_model_path = "data/fasttext_medical.bin"
if os.path.exists(fasttext_model_path):
    fasttext_model = fasttext.load_model(fasttext_model_path)
    print("加载已有的fastText模型")
else:
    # 训练fastText模型
    fasttext_model = fasttext.train_unsupervised(
        input="Medical.txt",
        model='skipgram',
        dim=300,
        ws=5,
        epoch=10,
        minn=3,
        maxn=6,
        lr=0.05,
        thread=4
    )
    # 保存fastText模型
    fasttext_model.save_model(fasttext_model_path)
    print("完成fastText模型训练并保存")

# 获取BERT的嵌入层
bert_embedding_layer = bert_model.get_input_embeddings()
bert_embedding_dim = bert_embedding_layer.weight.size(1)
fasttext_dim = 300

# 获取BERT的词汇表
vocab = tokenizer.get_vocab()

# 创建一个线性层，将fastText的300维映射到BERT的768维
linear_layer = nn.Linear(fasttext_dim, bert_embedding_dim)

# 创建一个新的嵌入矩阵
new_embedding_matrix = torch.zeros((len(vocab), bert_embedding_dim))

# 填充嵌入矩阵
for word, index in vocab.items():
    # 获取fastText的词向量
    word_vector = torch.tensor(fasttext_model.get_word_vector(word)).float()
    transformed_vector = linear_layer(word_vector)  # 使用线性层转换
    new_embedding_matrix[index] = transformed_vector

# 确保数据类型匹配
new_embedding_matrix = new_embedding_matrix.float()
bert_embedding_layer.weight.data = new_embedding_matrix
bert_embedding_layer.weight.requires_grad = True  # 确保嵌入层可以被微调

# 设置训练参数
training_args = TrainingArguments(
    output_dir="./fastText-bert-medical-chinese",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    save_steps=10_000,
    save_total_limit=2,
    learning_rate=5e-5,
)

# 创建Trainer
trainer = Trainer(
    model=bert_model,
    args=training_args,
    train_dataset=train_dataset,
)

# 移动模型到设备
bert_model.to(device)

# 开始训练
trainer.train()

# 保存最终模型
tokenizer.save_pretrained("./fastText-bert-medical-chinese")
trainer.save_model("./fastText-bert-medical-chinese")
