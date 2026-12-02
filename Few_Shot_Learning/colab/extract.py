# File: extract.py
# Purpose of this file: Colab job that regenerated the ResNet-18 and DINO features for the 757 images of the primary
# LIMUC cohort from the public test archive and the public pretrained weights, and recorded the host, versions,
# timing and the SHA-256 of the feature file. This is the run documented in the compute ledger (278 seconds).
# Recovered from the Colab session history of uc-limuc-655: the first script version plus the patch that replaced
# the download loop with resumable curl downloads (up to five attempts).
#
# Input: Zenodo record 5827695 (test_set.zip), torchvision ResNet-18 weights and the pinned facebook/dino-vits16 snapshot.
# Output: features.npz (image hashes, ResNet-18 and DINO features) and meta.json.

# Block: imports and clock
# The start time is taken before the heavy imports so that loading is included in the timing.
from pathlib import Path
from datetime import datetime,timezone
import zipfile,io,hashlib,json,time,platform,os,requests,psutil
from importlib.metadata import version
start=datetime.now(timezone.utc).isoformat();tic=time.monotonic()
import numpy as np,torch
from PIL import Image
from transformers import AutoModel,AutoImageProcessor
from torchvision.models import resnet18,ResNet18_Weights

# Block: verified download helper
# Resumable curl download, up to five attempts, accepted only when the hash matches.
p=Path('/content/uc655')
def fetch(url,f,digest,algo='sha256'):
 import subprocess
 if f.exists() and hashlib.new(algo,f.read_bytes()).hexdigest()==digest:return
 for attempt in range(5):
  if f.exists() and f.stat().st_size==0:f.unlink()
  args=['curl','--fail','--silent','--show-error','--location','--connect-timeout','25','--max-time','300','-C','-','-o',str(f),url]
  ret=subprocess.run(args).returncode
  if ret==0 and hashlib.new(algo,f.read_bytes()).hexdigest()==digest:return
  if ret in (0,33,36) and f.exists():f.unlink()
 assert hashlib.new(algo,f.read_bytes()).hexdigest()==digest

# Block: public archive and pretrained weights
# Test archive (MD5), ResNet-18 weights and three DINO files, each checked against a recorded hash.
archive=p/'test.zip';fetch('https://zenodo.org/records/5827695/files/test_set.zip?download=1',archive,'bdd42cff6307ce5d2ebcc3faf31c2d2a','md5')
f=p/'resnet18.pth';fetch('https://download.pytorch.org/models/resnet18-f37072fd.pth',f,'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec')
snap=p/'public_dino';snap.mkdir(exist_ok=True)
for n,h in {'config.json':'2310e24689c606528f0729920fd7534bcb58bb495412b58d059a6474b3041da4','preprocessor_config.json':'44298553bf686c8c3d1b128f24fae01f76235f66bda5516f1c6c0c57bba1b47f','pytorch_model.bin':'a5bb4ddaf1b3abbdbba9962d7432bbdc633527c1c3e533e0bbc4d9d1b7e08d99'}.items():fetch('https://huggingface.co/facebook/dino-vits16/resolve/abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd/'+n,snap/n,h)

# Block: load the encoders
# ResNet-18 with its classifier removed, and DINO from the verified snapshot, on two CPU threads.
torch.set_num_threads(2);net=resnet18();net.load_state_dict(torch.load(f,weights_only=True));net.fc=torch.nn.Identity();net.eval();tr=ResNet18_Weights.IMAGENET1K_V1.transforms()
dino=AutoModel.from_pretrained(snap,local_files_only=True).eval();pr=AutoImageProcessor.from_pretrained(snap,local_files_only=True)

# Block: feature extraction
# Select the 757 primary images, then compute both feature sets in batches of eight.
with zipfile.ZipFile(archive) as z,torch.inference_mode():
 names=sorted(n for n in z.namelist() if n.endswith('.bmp') and '/Mayo 0/' not in n and n.split('/')[-1] not in ('UC_patient_130_20.bmp','UC_patient_130_3.bmp'));assert len(names)==757
 hs=[];xx=[];yy=[]
 for i in range(0,len(names),8):
  imgs=[]
  for n in names[i:i+8]:
   b=z.read(n);hs.append(hashlib.sha256(b).hexdigest());imgs.append(Image.open(io.BytesIO(b)).convert('RGB'))
  xx.append(net(torch.stack([tr(im) for im in imgs])).numpy())
  yy.append(dino(**pr(images=imgs,return_tensors='pt')).last_hidden_state[:,0].numpy())

# Block: save features and run record
# Features and hashes are saved together; the run record holds timing, host and package versions.
out=p/'features.npz';np.savez_compressed(out,hashes=hs,resnet18=np.concatenate(xx),dino=np.concatenate(yy))
meta=dict(start=start,end=datetime.now(timezone.utc).isoformat(),elapsed=time.monotonic()-tic,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),cpu=next(l.split(':')[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),cpus=os.cpu_count(),ram=psutil.virtual_memory().total,python=platform.python_version(),os=platform.platform(),versions={k:version(k) for k in ['torch','torchvision','numpy','Pillow','transformers']});(p/'meta.json').write_text(json.dumps(meta));print(meta)
