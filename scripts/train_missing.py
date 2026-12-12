# Provenance: the exact script used for these runs (Windows, local GTX 1050 Ti); kept verbatim below,
# except that the Windows-only keep-awake call is now skipped on other platforms (12/12/2026).
# Run from the repo root: python scripts/train_missing.py  (needs images/ and a CUDA GPU; resumes if interrupted).
# Chạy 6 run thiếu; CONFIGS lấy trực tiếp từ notebook. Chạy lại file này để tiếp tục nếu bị ngắt.
import sys,json,ctypes,traceback
from pathlib import Path
R=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(R/'src'))
import engine,torch
assert torch.cuda.is_available()
if sys.platform=="win32": ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # không cho máy ngủ khi đang train
nb=json.loads((R/'notebooks/CO3133_final.ipynb').read_text(encoding='utf8'))
src=next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code' and ''.join(c['source']).startswith('DH = lambda'))
ns={}; exec(src.split('MAIN =')[0],ns); C=ns['CONFIGS']
engine.tqdm=lambda it,**k: it
for tag,seed in [('dhla_conf_dyn',44),('logit_adj',44),('dhla_conf_static',43),('dhla_loss_dyn',43),('focal',44),('ldam_drw',44)]:
    d=R/'runs'/f'{tag}_lesion_s{seed}'
    if (d/'result.json').exists() and not (d/'last_checkpoint.pt').exists(): print('SKIP',tag,seed); continue
    try:
        engine.run_experiment(C[tag][0],'lesion',seed,epochs=15,batch_size=32,lr=1e-4,num_workers=0,loss_kwargs=C[tag][1],tag=tag)
    except Exception: traceback.print_exc(); torch.cuda.empty_cache()
print('ALL DONE')
