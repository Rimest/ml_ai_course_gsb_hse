from wide_grid import *
from features import basic,sim,hist
def main():
    v=frame(pilot,'dev')
    t=frame(order[:16],'train')
    variants={
        'old':basic+sim+hist+['category_id'],
        'without_events':[k for k in fields if not k.startswith('ev')],
        'without_context':[k for k in fields if k not in ('in_feed','relative_cos','cos_z','cos_max_gap','cat_cos_gap','cat_best','max_gap','mean_gap','cos_rank','sim_rank','feed_size')],
        'without_affinity':[k for k in fields if k not in ('hist_max','hist_mean','max32','mean32','top3','last_sim','max_decay','hist_cos_sd','session_cos','max_gap','mean_gap','sim_rank')],
        'all':fields}
    for name,cols in variants.items():
        run(t,v,cols,'abl_'+name,[('QueryRMSE',7,.09,120,42,4)])
        time.sleep(4)
if __name__=='__main__':main()
