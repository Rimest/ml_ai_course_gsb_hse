"""Locate and verify the organizer's archive. The archive is never downloaded or redistributed by the project."""
from pathlib import Path
import hashlib,os
SIZE=19_246_962_474
SHA256='f77cd999b916df23ab02ff3fa212903d4a13596862081da8ba17e5214bed7771'
HOW=('Для переобучения нужна собственная копия с доступом по правилам источника. '
     'Положите её в private_work/competition.zip или задайте AVITO_ARCHIVE.')
def locate(default='private_work/competition.zip'):
    return Path(os.environ.get('AVITO_ARCHIVE',default))
def sha256(path,chunk=1<<24):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while b:=f.read(chunk):h.update(b)
    return h.hexdigest()
def status(path,size=SIZE):
    """Cheap check for the default mode: presence and size only."""
    path=Path(path)
    if not path.is_file():return 'нет'
    return 'найден' if path.stat().st_size==size else 'другой размер'
def verify(path,size=SIZE,digest=SHA256):
    """Full check before REPLAY or RETRAIN. Raises with instructions instead of failing later."""
    path=Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Архив не найден: {path}. {HOW}')
    if path.stat().st_size!=size:
        raise ValueError(f'Размер архива {path.stat().st_size} байт, ожидается {size}. Скачайте архив заново. {HOW}')
    if sha256(path)!=digest:
        raise ValueError(f'SHA-256 архива не совпадает с {digest}. Скачайте архив заново. {HOW}')
    return path
