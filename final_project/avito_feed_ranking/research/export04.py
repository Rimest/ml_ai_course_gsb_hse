from models import *
cache=joblib.load(root/'run_v2.joblib')
cache['models']['Yeti'].save_model(str(root/'gpu/yeti_cpu.cbm'))
m=cache['models']['Logit']
stats=dict(coef=m.coef_[0].tolist(),bias=float(m.intercept_[0]),mean=cache['scaler'].mean_.tolist(),
           std=cache['scaler'].scale_.tolist(),categories=cache['encoder'].categories_[0].tolist())
Path('linear04.json').write_text(json.dumps(stats))
