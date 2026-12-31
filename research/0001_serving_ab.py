"""Research 0001, kept as run apart from this header and the data path.

    git archive origin/feature_extraction landmark_overlay Feature_Add.csv | tar -x -C DIR
    uv run python research/0001_serving_ab.py DIR
"""
import csv,sys,numpy as np,torch
DATA=sys.argv[1]
from PIL import Image
from bmi.pipeline import Predictor, FAIRFACE_INPUT
from bmi import features
p=Predictor(); rows=[r for r in csv.DictReader(open(DATA+'/Feature_Add.csv')) if r['is_training']=='0']
new=[];old=[];truth=[];skip=0
for r in rows:
    img=Image.open(DATA+'/landmark_overlay/'+r['image']).convert('RGB')
    n=p.predict(img)
    pix=np.array(img); d=p._detect(pix,1); boxes,_=p._align.detect(img)
    if n is None or boxes is None or not d: skip+=1; continue
    x1,y1,x2,y2=[int(v) for v in boxes[0]]
    t=FAIRFACE_INPUT(img.crop((x1,y1,x2,y2))).unsqueeze(0)
    with torch.no_grad(): o=p._fairface(t)[0].numpy(); e=p._embed(t)[0].numpy()
    pts=np.array([(q.x,q.y) for q in p._shape(pix,d[0]).parts()])
    lm=features.landmark_features(pts)
    ri=int(o[:7].argmax()); gi=int(o[7:9].argmax()); ai=int(o[9:18].argmax())
    race=np.zeros(4); keep=[1,2,3,0]
    if ri in keep: race[keep.index(ri)]=1
    g=np.zeros(2); g[gi]=1
    ag=np.zeros(6); ak=[2,3,1,4,5,6]
    if ai in ak: ag[ak.index(ai)]=1
    row=np.concatenate([e,lm,race,g,ag]).astype(np.float32).reshape(1,-1)
    old.append(float(p._regressor.inplace_predict(row)[0])); new.append(n.bmi); truth.append(float(r['bmi']))
truth=np.array(truth)
for name,v in (('old serving',old),('new serving',new),('predict the mean',[truth.mean()]*len(truth))):
    v=np.array(v); e=np.abs(v-truth)
    print(f"{name}: n={len(v)} MAE={e.mean():.2f} R2={1-((v-truth)**2).sum()/((truth-truth.mean())**2).sum():.2f} r={np.corrcoef(v,truth)[0,1] if v.std()>0 else 0:.2f}")
d=np.abs(np.array(new)-truth)-np.abs(np.array(old)-truth)
rng=np.random.default_rng(0); bs=[rng.choice(d,len(d)).mean() for _ in range(5000)]
print('MAE change',round(d.mean(),3),'95% CI',np.percentile(bs,[2.5,97.5]).round(3),'skipped',skip,'of',len(rows))
