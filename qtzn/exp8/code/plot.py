from PIL import Image,ImageDraw,ImageFont
import json
from pathlib import Path
im=Image.new("RGB",(1900,820),"white")
d=ImageDraw.Draw(im)
def label(x,y,t,size=40):
    font="simsun.ttc" if not t.isascii() else "times.ttf"
    d.text((x,y),t,font=ImageFont.truetype(str(Path.home()/".local/share/fonts/windows"/font),size),anchor="mm",fill="#1a3048")
for k,(low,high) in enumerate([(85,90),(65,90)]):
    left=105+945*k
    def X(i): return left+780*i/49
    def Y(a): return 675-480*(a-low)/(high-low)
    label(left+390,132,["历史最优验证准确率","种群平均验证准确率"][k])
    for i in range(low,high+1,(high-low)//5):
        d.line((left,Y(i),X(49),Y(i)),fill="#d0dbe6",width=3)
        label(left-55,Y(i),f"{i}%")
    for i in [1,10,20,30,40,50]:
        label(X(i-1),715,str(i))
    label(left+390,782,"迭代次数")
    for j,(name,color) in enumerate(zip(["GA","PSO","GA-PSO"],["#1858ad","#c95117","#008071"])):
        x=570+330*j
        d.line((x,49,x+80,49),color,8)
        label(x+178,49,name,43)
        h=json.loads(Path(f"output/{name}.json").read_text())
        pts=[(X(i),Y(a[k]/10.24)) for i,a in enumerate(h)]
        d.line(pts,color,6)
        for x,y in pts[j::5]:
            d.ellipse((x-8,y-8,x+8,y+8),color)
        print(name,next(i+1 for i,a in enumerate(h) if a[0]>=.89*1024))
im.save("output/accuracy.png",dpi=(300,300))
