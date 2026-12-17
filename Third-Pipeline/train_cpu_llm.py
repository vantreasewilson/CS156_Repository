#https://github.com/FareedKhan-dev/train-llm-from-scratch
#COLAB SCRIPT

#import dependencies and repository
import os
!git clone https://github.com/vantreasewilson/train-llm-from-scratch.git
%cd train-llm-from-scratch
!pip install -e .

#mount drive 
from google.colab import drive
drive.mount("/content/drive")

#train LLM on CPU using my journal data
!python scripts/prepare_tiny_data.py --input /content/drive/MyDrive/2026_2027/cs156/assignment_3/all_my_journals.txt #include path to single txt file with all journal entries
!python scripts/train_transformer.py --preset tiny --arch modern  # 369K parameters, about 5 minutes on a CPU
!python scripts/generate_text.py --model_path models/tiny.pt      #generate an output
