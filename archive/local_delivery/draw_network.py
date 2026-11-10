from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent;out=root/'network_delivery';out.mkdir(exist_ok=True)
im=Image.new('RGB',(1440,930),'#101c2b');d=ImageDraw.Draw(im)
path='C:/Windows/Fonts/msyh.ttc';title=ImageFont.truetype(path,30);font=ImageFont.truetype(path,22);small=ImageFont.truetype(path,18)
def box(rect,heading,lines,color='#213952'):
    d.rounded_rectangle(rect,radius=15,fill=color,outline='#5d7b98',width=2);x,y=rect[:2]
    d.text((x+18,y+15),heading,font=font,fill='white')
    for i,line in enumerate(lines):d.text((x+18,y+53+i*28),line,font=small,fill='#cbdbe9')
def arrow(points,color='#54d9bd'):
    d.line(points,fill=color,width=4);x,y=points[-1];px,py=points[-2]
    if abs(x-px)>abs(y-py):s=1 if x>px else -1;d.polygon([(x,y),(x-12*s,y-6),(x-12*s,y+6)],fill=color)
    else:s=1 if y>py else -1;d.polygon([(x,y),(x-6,y-12*s),(x+6,y-12*s)],fill=color)
d.text((35,22),'全机巡检网络：直接联合轨迹输出，而非轨迹库筛选',font=title,fill='white')
box((35,90,450,220),'无人车观测 / 状态',['深度历史、位姿、速度、朝向','4 个历史时刻，当前可用信息'])
box((510,90,940,220),'无人机回传 / 状态',['深度历史 + 拍摄位姿 / 时间戳','延迟、有效标记；不使用未来观测'])
box((1000,90,1400,220),'任务与已知几何',['全机九点、当前目标、完成状态','两个安全观察终点、CAD 障碍'])
box((280,290,900,425),'SOS 编码器 + 空地任务信息融合',['卷积视觉编码、历史 GRU、Transformer','新增当前目标与观测终点编码，形成联合状态'])
arrow([(240,220),(240,260),(400,260),(400,290)])
arrow([(720,220),(720,290)]);arrow([(1190,220),(1190,255),(840,255),(840,290)])
box((35,500,680,655),'直接轨迹解码器（学习部分）',['递归解码 + 预测运动状态反馈 + 运动学积分','无人车与无人机共同输出：24 × 2 × 3','预测 4.8 秒，单步 0.2 秒，无轨迹候选编号'])
arrow([(450,425),(450,465),(350,465),(350,500)])
box((760,500,1400,655),'动作条件巡检后果预测头',['预测合格观测、稳定性、完成进度及空地视线','训练时辅助学习任务相关表示','当前不通过此头枚举 / 排序轨迹库'])
arrow([(840,425),(840,465),(1070,465),(1070,500)])
box((35,730,680,865),'执行层（保留明确规则）',['检查 2 米净空、平台间距，必要时制动','只执行第一步，接收新观测后再次规划','任务顺序和相机跟踪不宣称由网络学习'])
arrow([(350,655),(350,730)])
box((760,730,1400,865),'部署与训练边界',['全部神经计算在无人车端；无人机感知与执行','A* 仅用于示范数据；纯网络验证禁止 A* 接管','这是目标条件的直接规划，不是全系统端到端'])
im.save(out/'网络结构与直接轨迹输出.png')
