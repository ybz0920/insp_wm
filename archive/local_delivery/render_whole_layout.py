"""Local, Chinese-labelled diagram drawn from executed mission and scene geometry."""
import json,html
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter

root=Path(__file__).resolve().parent;out=root/'whole_aircraft_v1'
mission=json.loads((out/'mission.json').read_text(encoding='utf-8'));targets=mission['targets']
trace=json.loads((out/'trace.json').read_text());report=json.loads((out/'report.json').read_text())
raw=np.load(root.parent/'aircraft_scene/assets/collision_parts.npz')
im=Image.new('RGB',(1510,1140),'#101c2b')
fontfile='C:/Windows/Fonts/msyh.ttc'
big=ImageFont.truetype(fontfile,31);font=ImageFont.truetype(fontfile,23);small=ImageFont.truetype(fontfile,19)
def xy(p):return (int(510+p[2]*19),int(560+p[0]*19))
def hull(points):
    pts=sorted(set(map(tuple,points)))
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    chains=[]
    for sequence in (pts,pts[::-1]):
        chain=[]
        for p in sequence:
            while len(chain)>=2 and cross(chain[-2],chain[-1],p)<=0:chain.pop()
            chain.append(p)
        chains+=chain[:-1]
    return chains
mask=Image.new('L',im.size,0);md=ImageDraw.Draw(mask)
for name,triangles in raw.items():
    if name=='apron':continue
    vertices=triangles.reshape(-1,3);lo=vertices.min(0);hi=vertices.max(0)
    if lo[1]>3.4:continue
    lo[[0,2]]-=2.55;hi[[0,2]]+=2.55;a,b=xy(lo),xy(hi)
    md.rectangle((min(a[0],b[0]),min(a[1],b[1]),max(a[0],b[0]),max(a[1],b[1])),fill=255)
im.paste('#382e29',mask=mask);im.paste('#b38a50',mask=mask.filter(ImageFilter.FIND_EDGES));draw=ImageDraw.Draw(im)
for name,triangles in raw.items():
    if name=='apron':continue
    pts=hull(triangles.reshape(-1,3)[:,[0,2]])
    if len(pts)>2:draw.polygon([xy([p[0],0,p[1]]) for p in pts],fill='#71849a' if name!='service_cart' else '#ac873e',outline='#abbac9')
for key,color in [('ground','#ffb348'),('air','#31d8ef')]:
    draw.line([xy(r[key]) for r in trace],fill=color,width=3)
for stage in mission['stages'][:-1]:
    i=stage['target_index'];target=targets[i];owner=stage['owner'];p=stage[owner+'_station']
    x,y=xy(p);color='#ffb348' if owner=='ground' else '#31d8ef'
    draw.line([xy(p),xy(target['center'])],fill='#c0cad5',width=1)
    draw.ellipse((x-6,y-6,x+6,y+6),outline=color,width=2)
for i,target in enumerate(targets):
    x,y=xy(target['center']);draw.ellipse((x-7,y-7,x+7,y+7),fill='#56e4a0',outline='white',width=1)
    dx=-45 if target['center'][2]<-.1 else 10
    if i==0:dx=12
    draw.text((x+dx,y-13),target['id'],font=font,fill='white',stroke_width=2,stroke_fill='#101c2b')
x,y=xy([25,0,0]);draw.rectangle((x-6,y-6,x+6,y+6),fill='#ffb348')
draw.text((x+14,y-12),'起点 / 返回点',font=small,fill='#ffb348')
draw.text((35,20),'已更换：环绕全机的九个巡检目标',font=big,fill='white')
draw.text((35,67),'同一任务覆盖左右两侧、机头及尾部；无人车完整绕行一周并返回',font=font,fill='#c8d7e8')
draw.text((442,153),'尾部 / −X',font=font,fill='white')
draw.text((545,954),'机头 / +X',font=font,fill='white')
draw.text((52,135),'飞机左侧 / −Z',font=font,fill='white')
draw.text((760,135),'飞机右侧 / +Z',font=font,fill='white')
draw.text((1020,160),'九点定义与执行分工',font=font,fill='white')
for i,target in enumerate(targets):
    owner='无人车' if target['owner']=='ground' else '无人机'
    draw.text((1020,212+i*43),f'{target["id"]}  {target["label"]} · {owner}',font=small,fill='#dce7f1')
notes=[('绿色实点：飞机表面巡检目标','#56e4a0'),('空心圆：安全区外的观察站位','#dce7f1'),('橙线：实际车迹；青线：实际航迹','#dce7f1'),('棕色：车辆中心的保守禁入区','#d5ac70'),('', 'white'),('本次执行：9/9，286.2 仿真秒','white'),('机体连续净空下界：','#dce7f1'),('无人车 2.164 m；无人机 3.612 m','#56e4a0'),('安全要求：车机外缘至少离机体 2 m','#dce7f1'),('', 'white'),('九点是全机周向代表目标，','#b5c5d6'),('不等于机身每一块表面都已检查。','#b5c5d6')]
for i,(line,color) in enumerate(notes):draw.text((1020,645+i*32),line,font=small,fill=color)
im.save(out/'全机九点与安全站位.png')
rows=''.join(f'<tr><td>{t["id"]}</td><td>{html.escape(t["label"])}</td><td>{"无人车" if t["owner"]=="ground" else "无人机"}</td></tr>' for t in targets)
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>C919 全机九点巡检</title><style>body{margin:0;background:#101c2b;color:#e4eef8;font:17px/1.6 system-ui,"Microsoft Yahei"}main{max-width:1150px;margin:auto;padding:28px}h1{font-size:28px}video,img{width:100%;border-radius:10px;background:#080f18;margin:12px 0}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:8px 16px;border-bottom:1px solid #34465b}.muted{color:#aebfd1}.tag{background:#214d3e;color:#9ef0bf;padding:6px 12px;border-radius:5px}</style><main><h1>C919 全机九点巡检：已替换单侧任务</h1><p><span class="tag">9/9 完成 · 完整绕机返回 · 2 米净空通过</span></p><p>同一任务依次检查机头、左右前机身、发动机、外翼和尾翼。表面巡检目标与安全观察站位分别定义。</p><video controls preload="metadata" poster="preview_complete.jpg" src="demo.mp4"></video><p class="muted">视频采用压缩回放；画面显示仿真时间。实际任务用时 286.2 仿真秒。</p><img src="全机九点与安全站位.png" alt="九点覆盖左右机体及机头尾部，橙青两条轨迹在安全约束下完成巡检"><table><thead><tr><th>编号</th><th>巡检目标</th><th>执行平台</th></tr></thead><tbody>'''+rows+'''</tbody></table><p>连续路径净空下界：无人车 2.164 米，无人机 3.612 米；从机器人外缘计算。无人车实际绕机一整圈，并返回原起点。</p><p class="muted">本次使用现有 Habitat 场景、规则分工与 A*。九个目标是全机周向的代表检查位置，不代表每一块表面的覆盖，也不是学习网络的测试结果。既有单侧任务权重尚未在本任务上重新训练。</p></main></html>'''
(out/'C919_全机九点巡检.html').write_text(page,encoding='utf-8')
print(out/'全机九点与安全站位.png')
