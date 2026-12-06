from pathlib import Path
import argparse
import numpy as np
import tifffile
parser=argparse.ArgumentParser(description='Generate seven synthetic Bayer DNGs for the end-to-end release check')
parser.add_argument('output',type=Path)
p=parser.parse_args().output
p.mkdir(parents=True,exist_ok=False)
y,x=np.mgrid[:768,:1024]
phases=np.array([[.98,1.04],[1.04,.8]])
r=np.random.default_rng(12)
for i in range(7):
    illum=.14+.09*np.sin((x+i*.2)/170)+.046*np.cos((y-i*.15)/55)+.034*np.cos(x/36+y/31)
    pattern=illum*phases[y%2,x%2]*(1+.12*np.sin(x/60)*((y%2)==(x%2)))
    raw=np.clip(512+pattern*15807+r.normal(0,np.sqrt(2+np.maximum(pattern,0)*1200)),0,16319).astype('<u2')
    extratags=[(271,'s',0,'GlassCam Synthetic',False),(272,'s',0,'Demo Bayer',False),
               (33421,'H',2,(2,2),False),(33422,'B',4,(0,1,1,2),False),
               (50706,'B',4,(1,4,0,0),False),(50707,'B',4,(1,1,0,0),False),
               (50708,'s',0,'GlassCam Synthetic Demo Bayer',False),
               (50713,'H',2,(1,1),False),(50714,'H',1,(512,),False),(50717,'I',1,(16319,),False),
               (50721,'2i',9,(6898,10000,-2183,10000,-252,10000,-4777,10000,12517,10000,2410,10000,-855,10000,1623,10000,6001,10000),False),
               (50728,'2I',3,(1,2,1,1,2,3),False),(50778,'H',1,(21,),False)]
    tifffile.imwrite(p/f'syn{i}.dng',raw,photometric=32803,metadata=None,extratags=extratags)
