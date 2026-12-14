import argparse, json, csv, sys, time
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data import load_npz
from src.engine import fit_model, predict, fit_temperature
from src.metrics import evaluate_probs, risk_coverage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description='Train CE/Focal/BSCE-GRA and evaluate calibration/selective prediction.')
    p.add_argument('--config',default='configs/default.json'); p.add_argument('--methods',nargs='+',default=['ce','focal','bsce_gra'],choices=['ce','focal','bsce_gra']); p.add_argument('--seeds',nargs='*',type=int,default=None); p.add_argument('--epochs',type=int,default=None); args=p.parse_args()
    cfg=json.loads((ROOT/args.config).read_text());
    if args.epochs is not None: cfg['epochs']=args.epochs
    seeds=args.seeds if args.seeds else cfg['seeds']; out=ROOT/cfg['output_dir']; (out/'raw').mkdir(parents=True,exist_ok=True); (out/'figures').mkdir(parents=True,exist_ok=True); (out/'checkpoints').mkdir(parents=True,exist_ok=True)
    all_rows=[]
    for seed in seeds:
        train_loader,val_loader,cal_loader,test_loader,meta=load_npz(ROOT/cfg['data_path'],cfg['calibration_fraction'],seed,cfg['batch_size'],cfg['num_workers'])
        shape = tuple(meta['train_images']['shape'][1:3])
        if shape != (cfg['image_size'], cfg['image_size']):
            raise ValueError(f"Expected {cfg['image_size']} px data, found {shape}")
        if seed==seeds[0]: (out/'data_inspection.json').write_text(json.dumps(meta,indent=2))
        for method in args.methods:
            ckpt=out/'checkpoints'/f'{method}_seed{seed}.pt'
            model,history,train_seconds,device=fit_model(method,cfg,seed,train_loader,val_loader,ckpt)
            with open(out/'raw'/f'history_{method}_seed{seed}.csv','w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['epoch','train_loss','val_ce_loss']); w.writeheader(); w.writerows(history)
            cal_logits, cal_y = predict(model, cal_loader, device) 
            cal_nll_before = float(
               torch.nn.functional.cross_entropy(cal_logits, cal_y)
            )
            temperature = fit_temperature(cal_logits, cal_y)
            cal_nll_after = float(
                torch.nn.functional.cross_entropy(
                    cal_logits / temperature, cal_y
                )
            )
            # 测试集：只用于最终评估，不参与温度拟合
            test_logits, test_y = predict(model, test_loader, device)
            print(
                f"[Temperature Audit] method={method}, seed={seed}, "
                f"T={temperature:.4f}, "
                f"cal_NLL_before={cal_nll_before:.6f}, "
                f"cal_NLL_after={cal_nll_after:.6f}, "
                f"cal_NLL_change={cal_nll_after - cal_nll_before:+.6f}"
            )
            y=test_y.numpy()
            prob=torch.softmax(test_logits,dim=1).numpy(); prob_t=torch.softmax(test_logits/temperature,dim=1).numpy()
            for variant,probs in [('raw',prob),('temperature_scaled',prob_t)]:
                metrics,bins=evaluate_probs(probs,y,cfg['ece_bins']); cov,risk,sel=risk_coverage(probs,y)
                row = {
                    'method': method,
                    'seed': seed,
                    'variant': variant,
                    'temperature': temperature,
                   'cal_nll_before': cal_nll_before,
                    'cal_nll_after': cal_nll_after,
                    'cal_nll_change': cal_nll_after - cal_nll_before,
                    'train_seconds': train_seconds,
                    **{
                        k: v for k, v in metrics.items()
                        if k != 'confusion_matrix'
                    },
                    **sel
                }
                all_rows.append(row)
                (out/'raw'/f'metrics_{method}_seed{seed}_{variant}.json').write_text(json.dumps({**row,'confusion_matrix':metrics['confusion_matrix'],'reliability_bins':bins},indent=2))
                with open(out/'raw'/f'predictions_{method}_seed{seed}_{variant}.csv','w',newline='') as f:
                    w=csv.writer(f); w.writerow(['true_label','prob_class0','prob_class1','predicted_label','confidence']);
                    for yi,pi in zip(y,probs): w.writerow([int(yi),float(pi[0]),float(pi[1]),int(np.argmax(pi)),float(np.max(pi))])
                if variant=='raw':
                    plt.figure(); plt.plot(cov,risk); plt.xlabel('Coverage'); plt.ylabel('Selective risk (error rate)'); plt.title(f'Risk-Coverage: {method}, seed={seed}'); plt.grid(True,alpha=.3); plt.tight_layout(); plt.savefig(out/'figures'/f'risk_coverage_{method}_seed{seed}.png',dpi=160); plt.close()
                    centers=[(b['bin_left']+b['bin_right'])/2 for b in bins if b['count']>0]; acc=[b['accuracy'] for b in bins if b['count']>0]; conf=[b['confidence'] for b in bins if b['count']>0]
                    plt.figure(); plt.plot([0,1],[0,1],linestyle='--',label='Perfect calibration'); plt.plot(conf,acc,'o-',label='Model'); plt.xlabel('Mean confidence'); plt.ylabel('Accuracy'); plt.title(f'Reliability diagram: {method}, seed={seed}'); plt.legend(); plt.grid(True,alpha=.3); plt.tight_layout(); plt.savefig(out/'figures'/f'reliability_{method}_seed{seed}.png',dpi=160); plt.close()
            print(f'Finished {method} seed={seed}; temperature={temperature:.4f}; train_seconds={train_seconds:.1f}')
    with open(out/'raw'/'all_metrics.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    # Aggregate across seeds, preserving raw rows. ddof=1 when at least two seeds.
    import pandas as pd
    df=pd.DataFrame(all_rows); metric_cols=['accuracy','macro_f1','auroc','nll','brier','ece','aurc','risk_at_80_coverage','risk_at_90_coverage','risk_at_100_coverage','train_seconds']
    agg=df.groupby(['method','variant'])[metric_cols].agg(['mean','std']).reset_index(); agg.to_csv(out/'summary_mean_std.csv',index=False)
    print(f'Wrote raw results and summary to {out}. Do not claim results until this script has completed successfully.')
if __name__=='__main__': main()