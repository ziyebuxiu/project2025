import torch
from transformers import AutoTokenizer
from models.deepseek_v2_lite.modeling_deepseek import DeepseekV2ForCausalLM


tokenizer = AutoTokenizer.from_pretrained("/home/humengxi/models/deepseek-lite-v2")
model = DeepseekV2ForCausalLM.from_pretrained("/home/humengxi/models/deepseek-lite-v2", device_map="cpu", torch_dtype=torch.float32)


prompt = "Hey, are you conscious? Can you talk to me?"
inputs = tokenizer(prompt, return_tensors="pt")

generate_ids = model.generate(inputs.input_ids, max_new_tokens=8)
print(tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0])
