from transformers import BertTokenizer, BertForMaskedLM, BertConfig, BertModel, DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments
from datasets import load_dataset

# 加载 tokenizer 和模型
tokenizer = BertTokenizer.from_pretrained('bert-base-chinese/snapshots/8d2a91f91cc38c96bb8b4556ba70c392f8d5ee55/')
model = BertModel.from_pretrained('bert-base-chinese/snapshots/8d2a91f91cc38c96bb8b4556ba70c392f8d5ee55')

# 加载医学领域数据集
dataset = load_dataset("text", data_files={"train": "medical_records.txt"})

# 分词和数据准备
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

tokenized_datasets = dataset.map(tokenize_function, batched=True, num_proc=4)
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)

# 训练参数
training_args = TrainingArguments(
    output_dir="./bert-medicine-chinese",
    overwrite_output_dir=True,
    num_train_epochs=3,
    per_device_train_batch_size=16,
    save_steps=10_000,
    save_total_limit=2,
    learning_rate=5e-5,
)

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=tokenized_datasets["train"],
)

# 开始训练
trainer.train()
