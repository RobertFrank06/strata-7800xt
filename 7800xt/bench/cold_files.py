"""Push the model's files out of the file cache (no root needed), so that the next engine start reads them from the SSD like after a reboot."""
import os,pathlib,subprocess
R=pathlib.Path(__file__).resolve().parents[4]
def drop():
    n=0
    for d in (R/'models',R/'Engine/Strata-data/packs'):
        for f in d.rglob('*'):
            if f.is_file() and f.stat().st_size>1<<20:
                fd=os.open(f,os.O_RDONLY); os.fdatasync(fd); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd); n+=1
    return n
if __name__=='__main__':
    print(drop(),'files dropped'); print(subprocess.run(['fincore','--bytes','-o','RES,SIZE,FILE',*[str(f) for f in (R/'models/qwen4-35b-a3b').glob('*.gguf')]],capture_output=True,text=True).stdout)
