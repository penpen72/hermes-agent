import sys
from PIL import Image; import numpy as np
S=sys.argv[1]; img=sys.argv[2]
ref=np.asarray(Image.open(f'{S}/ref.jpg').convert('RGB').resize((704,1050)),float)
ren=np.asarray(Image.open(img).convert('RGB'),float)
def mask(a, bg):
    return (np.abs(a-bg).max(axis=2) > 28)
mr=mask(ref,np.array([241,241,239])); mn=mask(ren,np.array([242,242,242]))
lim=int(1450*1050/1562)            # ignore floor shadow under the feet
mr[lim:]=False; mn[lim:]=False
iou=(mr&mn).sum()/(mr|mn).sum(); print('silhouette IoU', round(iou,3))
# row-wise width differences (in ref px) for body bands
f=1562/1050
for py in range(330,1450,60):
    r=int(py/f); a=np.where(mr[r])[0]; b=np.where(mn[r])[0]
    print(py, 'ref', (a.min()*f, a.max()*f) if len(a) else None, 'mine', (b.min()*f, b.max()*f) if len(b) else None, 'w', round(len(a)*f), round(len(b)*f))
o=np.zeros(mr.shape+(3,),np.uint8); o[mr&~mn]=(255,0,0); o[mn&~mr]=(0,0,255); o[mr&mn]=(200,200,200)
Image.fromarray(o).save(f'{S}/iou_map.png')
