import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, brier_score_loss, confusion_matrix

def ece_score(probs, labels, n_bins=15):
    probs=np.asarray(probs); labels=np.asarray(labels).astype(int)
    conf=probs.max(axis=1); pred=probs.argmax(axis=1); correct=(pred==labels).astype(float)
    edges=np.linspace(0,1,n_bins+1); ece=0.0; bins=[]
    for i in range(n_bins):
        mask=(conf > edges[i]) & (conf <= edges[i+1]) if i else (conf >= edges[i]) & (conf <= edges[i+1])
        count=int(mask.sum())
        if count:
            acc=float(correct[mask].mean()); avg_conf=float(conf[mask].mean()); ece += count/len(labels)*abs(acc-avg_conf)
        else: acc=float('nan'); avg_conf=float('nan')
        bins.append({'bin_left':edges[i], 'bin_right':edges[i+1], 'count':count,
                     'accuracy':acc, 'confidence':avg_conf})
    return float(ece), bins

def evaluate_probs(probs, labels, n_bins=15):
    probs=np.asarray(probs); labels=np.asarray(labels).astype(int); pred=probs.argmax(axis=1)
    ece,bins=ece_score(probs,labels,n_bins)
    try: auc=float(roc_auc_score(labels,probs[:,1]))
    except ValueError: auc=float('nan')
    return {'accuracy':float(accuracy_score(labels,pred)), 'macro_f1':float(f1_score(labels,pred,average='macro',zero_division=0)),
      'auroc':auc, 'nll':float(log_loss(labels,probs,labels=[0,1])),
      'brier':float(brier_score_loss(labels,probs[:,1])), 'ece':ece,
      'confusion_matrix':confusion_matrix(labels,pred,labels=[0,1]).tolist()}, bins

def risk_coverage(probs, labels):
    probs=np.asarray(probs); labels=np.asarray(labels).astype(int)
    conf=probs.max(axis=1); pred=probs.argmax(axis=1); error=(pred!=labels).astype(float)
    order=np.argsort(-conf, kind='stable'); err=error[order]; n=len(labels)
    coverage=np.arange(1,n+1)/n; risk=np.cumsum(err)/np.arange(1,n+1)
    # AURC is the discrete mean risk over coverage points.
    aurc=float(np.mean(risk)) if n else float('nan')
    results={'aurc':aurc}
    for target in (0.8,0.9,1.0):
        k=max(1,int(np.ceil(target*n))); results[f'risk_at_{int(target*100)}_coverage']=float(risk[k-1])
    return coverage, risk, results
