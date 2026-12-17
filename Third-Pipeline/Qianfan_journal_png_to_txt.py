#COLAB SCRIPT
#make sure colab runtime type is set to T4 or other GPU (very slow on CPU)

'''
@misc{qianfan-vl-2025,
    title={Qianfan-VL: Domain-Enhanced Universal Vision-Language Models},
    author={Baidu Qianfan Team},
    year={2025},
    publisher={Baidu AI Cloud},
    howpublished={\url{https://github.com/baidubce/Qianfan-VL}}
}
'''

#install dependencies
from transformers import AutoModelForImageTextToText, AutoProcessor
import torch
from PIL import Image
import os

#mount drive
from google.colab import drive
drive.mount('/content/drive')

#load qianfan model
MODEL_PATH = "baidu/Qianfan-OCR"

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map="auto", #load auto to connect to colab GPU
).eval()
processor = AutoProcessor.from_pretrained(MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)


#function that applies the qianfan model to a path to a journal entry png
def apply_qianfan(path):

    prompt = "Read this document and output the text in markdown"
    image = Image.open(path)

    messages = [
          {
              "role": "user",
              "content": [
                  {"type": "image", "image": image},
                  {"type": "text", "text": prompt},],
          },]


    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)


    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )

    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response #returns output as a string


#Defines paths to input and output folders
MY_DATA_INPUT_PATH = "/content/drive/MyDrive/2026_2027/cs156/assignment_3/journal_test_png/"
MY_DATA_OUTPUT_PATH = "/content/drive/MyDrive/2026_2027/cs156/assignment_3/journal_test_txt/"

#i = 1 #uncomment if using the counter
for file in os.listdir(MY_DATA_INPUT_PATH):
    '''
    #use this counter to skip journals that have already been read if runtime disconects
    #this loop took over 14 hours to run on ~1200 journal entries
    if i < 950: #change number to most recently read entry
      print(file)
      i+=1
      continue'''
    
    #skip non image files
    if file == ".DS_Store" or file == ".ipynb_checkpoints":
        continue

    response = apply_qianfan(os.path.join(MY_DATA_INPUT_PATH, file))
    file = file.split(".")[0] + ".txt"
    print(file) #keep track of which file is read

    #write response (string) as txt file
    with open(os.path.join(MY_DATA_OUTPUT_PATH, file), 'w') as writefile:
      writefile.write(response)
