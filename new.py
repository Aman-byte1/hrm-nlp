import torch
print(torch.__version__)  # PyTorch version
print(torch.cuda.is_available())  # Should return True if CUDA is working
print(torch.version.cuda)  # CUDA version PyTorch was built against
from datasets import load_dataset
ds = load_dataset('rumbleFTW/wikipedia-20220301-en-raw', split='train', streaming=True)
import itertools, io; n=100000
f=open('data/wiki_sample.txt','w',encoding='utf-8')
for ex in itertools.islice(iter(ds), n):
    txt = ex.get('text') or ex.get('content') or ex.get('article') or ex.get('body')
    if isinstance(txt, str):
        f.write(txt.replace('\n',' ') + '\n')
f.close()