#COLAB SCRIPT

#install dependencies
import os

#mount drive
from google.colab import drive
drive.mount('/content/drive')

#go to assignment directory
cd /content/drive/MyDrive/2026_2027/cs156/assignment_3

#set path to folder with the txt files
MY_DATA_INPUT_PATH = "/content/drive/MyDrive/2026_2027/cs156/assignment_3/journal_data_text"

#separator so they are read as separate entries in a final document
separator = "\n\n<|endoftext|>\n\n"

i = 0 #counter to see how many files have been opened
with open("all_my_journals.txt", "w", encoding="utf-8") as out_f:
    documents = []

    #iterate through folder files
    for file in os.listdir(MY_DATA_INPUT_PATH):
        print(i) #makes me feel better because I can see my progress
        path = os.path.join(MY_DATA_INPUT_PATH, file)
        with open(path, "r", encoding="utf-8") as in_f:
            documents.append(in_f.read().strip())
        i+=1

    #combine seperate journals txt files into a single txt file
    out_f.write(separator.join(documents))

#print(f"Combined {len(ordered_files)} files in exact order.")
print("done")
