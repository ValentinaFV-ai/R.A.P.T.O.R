import pandas as pd

def metrics(d):
    r=pd.to_numeric(d.reference,errors='coerce'); p=pd.to_numeric(d.prediction,errors='coerce'); valid=r.isin([0,1])&p.isin([0,1]); r=r[valid];p=p[valid]
    tp=int(((r==1)&(p==1)).sum());tn=int(((r==0)&(p==0)).sum());fp=int(((r==0)&(p==1)).sum());fn=int(((r==1)&(p==0)).sum())
    div=lambda a,b:a/b if b else float('nan')
    return dict(n=len(r),excluded=len(d)-len(r),TP=tp,TN=tn,FP=fp,FN=fn,sensitivity=div(tp,tp+fn),specificity=div(tn,tn+fp),accuracy=div(tp+tn,len(r)),PPV=div(tp,tp+fp),NPV=div(tn,tn+fn))
