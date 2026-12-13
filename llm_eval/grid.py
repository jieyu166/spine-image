import sys
from PIL import Image, ImageDraw, ImageFont, ImageOps
src,out,x0,y0,x1,y1,step,outw=sys.argv[1],sys.argv[2],*map(int,sys.argv[3:9])
im=Image.open(src).convert('L').crop((x0,y0,x1,y1))
import numpy as np,cv2
im=Image.fromarray(cv2.createCLAHE(clipLimit=2.5,tileGridSize=(8,8)).apply(np.array(im))).convert("RGB")
sc=outw/(x1-x0); im=im.resize((outw,int((y1-y0)*sc)),Image.LANCZOS)
d=ImageDraw.Draw(im); f=ImageFont.truetype('arial.ttf',13)
for x in range((x0//step+1)*step,x1,step):
    X=(x-x0)*sc; d.line([(X,0),(X,im.height)],fill=(255,220,0),width=1); d.text((X+2,2),str(x),fill=(255,220,0),font=f)
for y in range((y0//step+1)*step,y1,step):
    Y=(y-y0)*sc; d.line([(0,Y),(im.width,Y)],fill=(0,230,255),width=1); d.text((2,Y+2),str(y),fill=(0,230,255),font=f)
im.save(out,quality=92); print(im.size)
