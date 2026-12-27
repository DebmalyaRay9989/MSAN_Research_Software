from pathlib import Path
import hashlib,subprocess,sys
root=Path(__file__).resolve().parent
for line in (root/'SHA256SUMS.txt').read_text().splitlines():
    digest,name=line.split('  ',1)
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
        raise ValueError(name)
print('Snapshot hashes verified',flush=True)
for stage in ('6F.4','6F.5','6F.6','6F.6B'):
    subprocess.run([sys.executable,'-B','-m','unittest','discover'],cwd=root/'src'/stage,check=True)
