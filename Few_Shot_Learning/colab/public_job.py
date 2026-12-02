# File: public_job.py
# Purpose of this file: Colab job for the LIMUC external-inference study. It downloads the public LIMUC test
# archive and the public DINOv2-small weights, checks every download against a recorded hash, and extracts one
# DINOv2 feature vector for each unique test image (Mayo 0 images are skipped).
# Recovered from the Colab session history of uc-limuc-633; run on a CPU runtime under /content/uc_limuc_633.
#
# Input: Zenodo record 5827695 (test_set.zip) and the pinned Hugging Face snapshot of facebook/dinov2-small.
# Output: public_features.npz (image SHA-256 hashes and CLS-token features) and the unpacked bmp images.

# Block: imports and working folder
# The job runs inside its own folder on the Colab disk.
from pathlib import Path
import sys,requests,hashlib,zipfile,io,os,time,json
p=Path('/content/uc_limuc_633');os.chdir(p)

# Block: verified download
# Retry up to three times and accept a file only when its hash matches the recorded value.
def fetch(url,f,h,algo):
 for attempt in range(3):
  if f.exists() and hashlib.new(algo,f.read_bytes()).hexdigest()==h:return
  try:
   with requests.get(url,stream=True,timeout=(20,100)) as resp:
    resp.raise_for_status()
    with f.open('wb') as dst:
     for chunk in resp.iter_content(1048576):dst.write(chunk)
  except requests.RequestException: time.sleep(2)
 assert hashlib.new(algo,f.read_bytes()).hexdigest()==h,f

# Block: public LIMUC test archive
# The archive is checked by MD5, the checksum published with the record.
zfile=p/'test_set.zip';fetch('https://zenodo.org/records/5827695/files/test_set.zip?download=1',zfile,'bdd42cff6307ce5d2ebcc3faf31c2d2a','md5')
print('archive verified',flush=True)

# Block: public DINOv2-small snapshot
# Three files from a pinned commit, each checked by SHA-256.
snap=p/'public_dinov2';snap.mkdir(exist_ok=True)
for name,h in {'config.json':'1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d','model.safetensors':'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1','preprocessor_config.json':'14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828'}.items():fetch('https://huggingface.co/facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/'+name,snap/name,h,'sha256')

# Block: package versions
# Stop if an installed package differs from the locked version.
from importlib.metadata import version
for pkg,v in {'numpy':'2.5.4','torch':'2.14.1','torchvision':'0.29.1','Pillow':'13.0.0','transformers':'5.20.2'}.items():assert version(pkg).split('+')[0]==v,(pkg,version(pkg))

# Block: load the encoder
# Offline load from the verified snapshot, two CPU threads.
from transformers import AutoModel,AutoImageProcessor
from PIL import Image
import numpy as np,torch
net=AutoModel.from_pretrained(snap,local_files_only=True).eval();proc=AutoImageProcessor.from_pretrained(snap,local_files_only=True);torch.set_num_threads(2)

# Block: unique images and features
# Skip Mayo 0, drop duplicate images by SHA-256, and take the class-token feature in batches of eight.
hs=[];x=[];bmp=p/'bmp';bmp.mkdir(exist_ok=True);unique=set()
with torch.inference_mode(),zipfile.ZipFile(zfile) as z:
 buf=[]
 for n in sorted(z.namelist()):
  if not n.endswith('.bmp') or '/Mayo 0/' in n:continue
  b=z.read(n);h=hashlib.sha256(b).hexdigest()
  if h in unique:continue
  unique.add(h);(bmp/(h+'.bmp')).write_bytes(b);hs.append(h);buf.append(Image.open(io.BytesIO(b)).convert('RGB'))
  if len(buf)==8:x.append(net(**proc(images=buf,return_tensors='pt')).last_hidden_state[:,0].numpy());buf=[]
 if buf:x.append(net(**proc(images=buf,return_tensors='pt')).last_hidden_state[:,0].numpy())
np.savez_compressed(p/'public_features.npz',hashes=hs,x=np.concatenate(x));print('DONE',len(hs),flush=True)
