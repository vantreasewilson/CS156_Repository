#COLAB SCRIPT

#import repository
!git clone https://github.com/vantreasewilson/CS156_Repository-Third_Pipeline-pytorch-handwriting-synthesis-toolkit

#install dependencies
!pip install svgwrite

#mount drive
from google.colab import drive
drive.mount("/content/drive")



#input text of choice here
TEXT = "hello"

!python prime_synthesize.py checkpoints/Epoch_56 --sample /content/drive/MyDrive/2026_2027/cs156/assignment_3/handwriting_samples.json --text TEXT -b 1 --trials 5

from IPython.display import Image, display

#select sample to display
sample = "primed_5.png" #change to select your sample 
path = '/content/CS156_Repository-Third_Pipeline-pytorch-handwriting-synthesis-toolkit/samples/' + sample

display(Image(path))

#download generated handwriting files
#https://stackoverflow.com/questions/50453428/how-do-i-download-multiple-files-or-an-entire-folder-from-google-colab
#!zip -r /content/location where files will be zipped to      /content/where files that will be zipped currently are
!zip -r /content/Hello_Samples_seperate_prime.zip /content/CS156_Repository-Third_Pipeline-pytorch-handwriting-synthesis-toolkit/samples

from google.colab import files
files.download("/content/Hello_Samples_seperate_prime.zip")
