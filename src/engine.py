import random, time
import numpy as np
import torch
from .models import SmallCNN
from .losses import make_loss

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.backends.mps.is_available(): torch.mps.manual_seed(seed)

def device_for_run():
    if torch.backends.mps.is_available(): return torch.device('mps')
    if torch.cuda.is_available(): return torch.device('cuda')
    return torch.device('cpu')

@torch.no_grad()
def predict(model, loader, device):
    model.eval(); logits_all=[]; labels_all=[]
    for x,y in loader:
        logits_all.append(model(x.to(device)).detach().cpu()); labels_all.append(y.cpu())
    return torch.cat(logits_all), torch.cat(labels_all)

def fit_model(loss_name, config, seed, train_loader, val_loader, save_path):
    set_seed(seed); device=device_for_run(); model=SmallCNN().to(device); criterion=make_loss(loss_name,config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    best_loss=float('inf'); best_state=None; bad_epochs=0; history=[]; start=time.perf_counter()
    for epoch in range(1,config['epochs']+1):
        model.train(); total=0.; n=0
        for x,y in train_loader:
            x=x.to(device); y=y.to(device).view(-1); optimizer.zero_grad(set_to_none=True)
            logits=model(x); loss=criterion(logits,y); loss.backward(); optimizer.step()
            total += float(loss.detach())*len(y); n += len(y)
        val_logits,val_y=predict(model,val_loader,device)
        val_loss=float(torch.nn.functional.cross_entropy(val_logits,val_y))
        history.append({'epoch':epoch,'train_loss':total/max(n,1),'val_ce_loss':val_loss})
        print(f'[{loss_name} seed={seed}] epoch {epoch}/{config["epochs"]} train_loss={total/max(n,1):.4f} val_CE={val_loss:.4f}')
        if val_loss < best_loss:
            best_loss=val_loss; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; bad_epochs=0
        else:
            bad_epochs+=1
            if bad_epochs >= config['patience']:
                print('Early stopping: validation CE did not improve.'); break
    elapsed=time.perf_counter()-start
    if best_state is None: raise RuntimeError('训练未产生有效 checkpoint')
    model.load_state_dict(best_state); model.to(device)
    torch.save({'state_dict':best_state,'loss_name':loss_name,'seed':seed,'config':config,'best_val_ce':best_loss},save_path)
    return model, history, elapsed, device

def fit_temperature(logits, labels):
    # Scalar T optimized on a separate calibration split only.
    logits=logits.float(); labels=labels.long()
    log_t=torch.zeros((),requires_grad=True)
    optimizer=torch.optim.LBFGS([log_t],lr=0.1,max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad(); t=log_t.exp().clamp(0.05,20.0)
        loss=torch.nn.functional.cross_entropy(logits/t,labels); loss.backward(); return loss
    optimizer.step(closure)
    return float(log_t.detach().exp().clamp(0.05,20.0))
