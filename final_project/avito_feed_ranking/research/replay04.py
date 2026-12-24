"""Reproduce the archived run in an isolated output directory using a local authorized ZIP."""
from pathlib import Path
import os,subprocess,sys,shutil,tempfile,hashlib,zipfile
def check_archive(archive):
    # Fail before any extraction if the archive lacks parts that the run will need.
    with zipfile.ZipFile(archive) as z:names=set(z.namelist())
    need=[f'competition/{s}/item_embeddings/{f}' for s in ('train','val') for f in ('data.meta','data.memmap')]
    missing=[k for k in need if k not in names]
    parts={s:sum(k.startswith(f'competition/{s}/impressions/part-') for k in names) for s in ('train','val')}
    if missing or parts!={'train':512,'val':64}:
        raise ValueError(f'Неполный архив: отсутствуют {missing}, блоков {parts}, нужно train 512 и val 64')
def replay(archive,retrain=False):
    archive=Path(archive).resolve(strict=True)
    src=Path(__file__).resolve().parent
    if not zipfile.is_zipfile(archive):raise ValueError('Ожидается competition.zip')
    check_archive(archive)
    (src.parent/'private_work').mkdir(exist_ok=True)
    if shutil.disk_usage(src.parent/'private_work').free<(44 if retrain else 15)*10**9:raise RuntimeError('Недостаточно места для отдельного запуска')
    dst=Path(tempfile.mkdtemp(prefix='replay_',dir=src.parent/'private_work'))
    code=dst/'research'
    work=dst/'private_work'
    code.mkdir()
    work.mkdir()
    env=dict(os.environ,AVITO_WORK=str(work),AVITO_SHARDS=str(work/'wide'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    for f in src.glob('*.py'):shutil.copy2(f,code/f.name)
    free=shutil.disk_usage(dst).free
    if free<(44 if retrain else 15)*10**9:raise RuntimeError('Недостаточно места для отдельного запуска')
    env.pop('AVITO_TRAIN_BIN',None)
    env['AVITO_ARCHIVE']=str(archive)
    def execute(script,*args):
        subprocess.run([sys.executable,'-u',script,*args],cwd=code,env=env,check=True)
    execute('features.py')
    # Preserve the numerical convention of the train snapshot. Test inference always uses canonical ordering.
    env['AVITO_LEGACY_TRAIN']='1'
    execute('stream.py','0','512' if retrain else '4','24')
    if not retrain:
        for folder in ('gpu','windows'):
            shutil.copytree(src.parent/'private_work'/folder,work/folder,ignore=shutil.ignore_patterns('*.npz','*.npy','*.log','*.tmp'))
        for p in ['weights.csv','linear04.json','frozen.json','comparison.csv','network.csv','forest.csv','wide16_.csv','prefix03.json']:
            shutil.copy2(src/p,code/p)
    else:
        execute('calendar_check.py')
        execute('inventory.py')
        execute('models.py')
        execute('evaluate.py')
        execute('gpu_grid.py')
        for k in ['4','16']:execute('wide_grid.py',k)
        execute('ablate.py')
        execute('network.py','att16,16,5,64,1,42,list','att128,128,6,64,1,42,list','plain128,128,5,64,0,42,list',
            'bce128,128,5,64,1,42,bce','deep128,128,5,96,2,123,list','spline128,128,5,96,0,42,list',
            'splineAtt128,128,5,64,1,42,list','splineAtt512,512,4,64,1,42,list','plain512,512,4,64,0,42,list')
        execute('forest.py')
        execute('scorecard.py','forest32:5120','splineAtt512','wide16_7:180','splineAtt128','plain512')
        execute('export04.py')
        execute('windows_gpu.py')
        execute('window_scores.py','cal','search')
        execute('temporal03.py')
        execute('policy03.py','fit')
        execute('window_scores.py','confirm','replicate')
        execute('policy03.py')
        execute('replicate03.py')
    execute('course04.py')
    execute('final04.py')
    execute('course05.py')
    return code
