# File: yolo633.py
# Purpose of this file: Colab job that applies the nine authorised YOLO classification checkpoints to the 757 images
# of the primary LIMUC cohort and records the three grade probabilities of every image-run pair, together with the
# host, package versions, timing and hashes.
# Recovered from the Colab session history of uc-limuc-633; run on a CPU runtime after public_job.py.
#
# Input: bmp images and test_set.zip written by public_job.py, and nine yolo_classify_*.pt checkpoints.
# Output: yolo.csv.gz (run, image hash, predicted grade, three probabilities) and host_run.json.

# Block: imports and clock helper
# Times are recorded in UTC.
from pathlib import Path
from datetime import datetime,timezone
import time,json,hashlib,csv,gzip,platform,os,zipfile
from importlib.metadata import version
def now():return datetime.now(timezone.utc).isoformat()

# Block: start time and heavy imports
# Two CPU threads, as in the locked inference setting.
p=Path('/content/uc_limuc_633');start=now();t=time.monotonic()
import torch,psutil
from ultralytics import YOLO
torch.set_num_threads(2)

# Block: image list
# Remove the two patient-130 images excluded from the cohort and expect exactly 757 images.
fs=sorted((p/'bmp').glob('*.bmp'))
with zipfile.ZipFile(p/'test_set.zip') as z:
 bad={hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n.split('/')[-1] in {'UC_patient_130_20.bmp','UC_patient_130_3.bmp'}}
fs=[f for f in fs if f.stem not in bad];assert len(fs)==757

# Block: checkpoints
# Exactly nine YOLO checkpoints are expected.
weights=sorted(p.glob('yolo_classify_*.pt'));assert len(weights)==9

# Block: host and version record
# CPU, memory, operating system, Python and package versions are saved with the results.
meta={'start':start,'public_job_script_written_utc_epoch':(p/'public_job.py').stat().st_mtime,'public_features_written_utc_epoch':(p/'public_features.npz').stat().st_mtime,'cpu':next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'logical_cpus':os.cpu_count(),'ram_bytes':psutil.virtual_memory().total,'os':platform.platform(),'python':platform.python_version(),'cuda_available':torch.cuda.is_available(),'versions':{k:version(k) for k in ['torch','torchvision','transformers','numpy','Pillow','ultralytics','scikit-learn']},'runs':{}}

# Block: prediction loop
# Every checkpoint scores every image at 224 x 224; the three grade probabilities are written per row.
out=p/'yolo.csv.gz'
with gzip.open(out,'wt',newline='') as stream:
 w=csv.writer(stream);w.writerow(['run_id','image_sha256','predicted_grade','grade_1','grade_2','grade_3'])
 for f in weights:
  model=YOLO(str(f));assert model.names=={0:'1',1:'2',2:'3'}
  for im in fs:
   y=model.predict(str(im),device='cpu',verbose=False)[0];assert model.predictor.imgsz==[224,224]
   w.writerow([f.stem,im.stem,model.names[y.probs.top1],*map(float,y.probs.data)])
  meta['runs'][f.stem]=hashlib.sha256(f.read_bytes()).hexdigest();print(f.stem,flush=True)

# Block: finish record
# End time, elapsed seconds and the SHA-256 of the prediction table.
meta.update(end=now(),elapsed_seconds=time.monotonic()-t,sha256=hashlib.sha256(out.read_bytes()).hexdigest())
(p/'host_run.json').write_text(json.dumps(meta,indent=2))
