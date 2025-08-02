from transformers import AutoTokenizer, AutoModelForSeq2SeqLM,AutoModelForCausalLM
from transformers import pipeline
model_path = "C:\\Users\\Administrator\\PycharmProjects\\PythonProject\\t5-vi-en-small"  # Đường dẫn tới thư mục mô hình đã tải về
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
text_vi = input("User: ")
prompt = f"{text_vi}"
inputs = tokenizer.encode(prompt, return_tensors="pt")
outputs = model.generate(inputs, max_length=64, num_beams=4, early_stopping=True)
translated = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("Bản dịch:", translated)
tokenizer1 = AutoTokenizer.from_pretrained("C:\\Users\\Administrator\\PycharmProjects\\PythonProject\\Lucy-128k")
model1 = AutoModelForCausalLM.from_pretrained("C:\\Users\\Administrator\\PycharmProjects\\PythonProject\\Lucy-128k")
messages = [
    {"role": "user", "content": translated},
]
inputs1 = tokenizer1.apply_chat_template(
	messages,
	add_generation_prompt=True,
	tokenize=True,
	return_dict=True,
	return_tensors="pt",
).to(model1.device)
outputs1 = model1.generate(**inputs1, max_new_tokens=1000)
print(tokenizer1.decode(outputs1[0][inputs1["input_ids"].shape[-1]:]))

from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("C:\\Users\\Administrator\\PycharmProjects\\PythonProject\\Flux-Midjourney-Mix2-LoRA")
pipe.load_lora_weights("C:\\Users\\Administrator\\PycharmProjects\\PythonProject\\Flux-Midjourney-Mix2-LoRA")

prompt = translated
image = pipe(prompt).images[0]