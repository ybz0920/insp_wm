"""Assemble verified model, evidence and an editable architecture figure."""
from pathlib import Path
import hashlib,html,json,math,shutil,zipfile
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'baseline_v8_delivery'
model=OUT/'whole_mainline_v8'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
first=read(OUT/'evidence/report.json');repeat=read(OUT/'repeat_evidence/report.json')
export=read(model/'export.json');protocol=read(OUT/'training_records/protocol.json')
for folder in ['evidence','repeat_evidence']:
    assert read(OUT/folder/'report.json')['status']=='complete'
    for name in ['safety_audit','kinematic_audit','mission_audit']:assert read(OUT/folder/(name+'.json'))['status']=='passed'
assert first['targets_completed']==repeat['targets_completed']==9
assert first['safety_rejections']==repeat['safety_rejections']==[0,0]
assert first['duration_s']==repeat['duration_s']==328.8
assert first['checkpoint_sha256']==export['source_checkpoint_sha256']
assert repeat['checkpoint_sha256']==export['weight_sha256']
assert hashlib.sha256((model/'planner.pt').read_bytes()).hexdigest()==export['weight_sha256']
for name,digest in export['source_code_sha256'].items():assert hashlib.sha256((model/name).read_bytes()).hexdigest()==digest
trace1=read(OUT/'evidence/trace.json');trace2=read(OUT/'repeat_evidence/trace.json')
video=read(OUT/'evidence/video_check.json')
assert video['status']=='passed' and video['all_frames_decoded']
assert hashlib.sha256((OUT/'evidence/demo.mp4').read_bytes()).hexdigest()==video['sha256']
assert len(trace1)==len(trace2)
max_position_delta=max(math.dist(a[k],b[k]) for a,b in zip(trace1,trace2) for k in ['ground','air'])
assert max_position_delta<1e-5
verification=dict(status='passed',closed_loop_runs=2,seed=40048,source_model_and_export_both_complete=True,
    local_video_hash_matches=True,video_all_frames_decoded=True,
    original_and_exported_traces_exactly_equal=trace1==trace2,max_position_delta_m=max_position_delta,
    independent_safety_kinematics_and_mission_audits='passed for both runs',
    exported_weights_sha256=export['weight_sha256'],local_weight_hash_matches=True,
    strict_load='passed in isolated exported folder on the existing remote PyTorch runtime',
    scope='repeatability of one fixed development case; not a statistical success rate or unseen-scene generalization')
(OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
for name in ['train_whole_8.sh','ITERATION_LOG.txt']:
    shutil.copy2(ROOT/name,OUT/name)

summary='''C919 空地联合巡检基线 V8：交付与使用说明

1. 已验证的结果
固定开发任务 seed=40048，原训练权重和独立导出权重各完整运行一次。
两次均完成全机九个代表性巡检目标，地面绕机一周，车机回到起点容差内。
任务用时均为328.8仿真秒；外部安全拦停为地面0/空中0；A*搜索和接管均为0。
两次执行轨迹一致性见verification.json。重复同一案例不等于统计成功率或跨场景泛化。

连续净空保守下界：地面2.057512米，空中2.088579米，要求均为2米。
实际最大速度：地面约0.6m/s，空中约0.8m/s。
实际最大矢量加速度：地面约0.5m/s²，空中约0.8m/s²；浮点容差1e-5。
地面最大转向速率约π/2 rad/s，前进运动和朝向一致性检查通过。
回程误差：地面0.157754米、空中0.090391米；原门槛为0.35米。
末状态速度：地面0.051088m/s、空中0；原停止判据为小于0.08m/s。
这些是原有任务判据，不应把“回程合格”写成精确零误差或完全静止。

单张RTX5090模型推理中位数约101ms，P95约102ms；控制步长0.2秒。
这是当前服务器上的测量，不代表其他车载硬件的性能。
视频按每2仿真秒取一帧、8fps播放，约16倍速；报告时间均为仿真秒。

2. 当前网络的准确含义
基于SOS卷积/历史GRU编码器初始化，融合车机历史深度、拍摄位姿、消息年龄、
当前遥测、九个目标与进度、两个安全观察终点，以及已知CAD几何。
Transformer形成联合状态，递归解码器直接输出24×2×3的连续联合轨迹，覆盖4.8秒。
轨迹解码内含已知几何、速度、加速度和地面转向约束；每次仅执行前0.2秒。
没有轨迹库选择，也没有在神经规划执行时调用A*。A*用于既有示范及恢复训练数据。
合格观测、稳定性、完成进度、空地视线是动作条件辅助预测头。
目前任务后果头用于辅助监督，尚不是显式的世界模型策略优化器。
任务顺序、观察终点、相机跟踪及外部安全检查仍为明确的公共规则。
因此应称为“目标条件的地空联合直接轨迹规划基线”，不宣称全系统纯黑箱端到端。

3. 本轮关键修正
未来轨迹监督在当前任务结束处保持，避免把下一个未提供目标的运动混入标签。
加入训练集内当前策略停滞状态的专家恢复片段，并提供局部膨胀边界信息。
扩大空中修正动作范围，解决旧解码器不能表达部分爬升/后退示范动作的问题。
把地空几何约束放入解码器，保留安全的切向运动，避免整段拒绝造成长期停滞。
地面转向同时满足矢量加速度约束；制动时有平移则保持车身朝向，静止后允许转向。
显示小车支架从1.45米对齐到一直使用的1.4米安全体积；相机位置和规划几何未变。
既有训练图像未为这一显示修正重新采集，实际评估采用的显示资产哈希已记录。

4. 训练记录
本轮8张RTX5090，BF16，全局batch512，2000次更新，学习率1e-4，初始化自V7。
选中第1500步权重；本轮共耗时约779.47秒。
训练集含496条完整/恢复片段，共155779个观测时刻；不能写成496次完整巡检。
验证集8条、测试集8条保持原清单；本阶段未做多训练种子、消融或测试集闭环评估。
当前开发任务被迭代使用，不能作为独立的最终测试结果。
模型参数4189696，推理权重约16.8MB；原始深度训练数据和优化器未包含在本包。

5. 文件与复现
whole_mainline_v8/planner.pt：推理权重；model.py、model_whole.py为该训练轮冻结源码。
whole_mainline_v8/load_planner.py：独立加载入口，已在服务器独立目录严格加载成功。
evidence/：完成版视频、执行轨迹、任务/安全/运动学审计。
repeat_evidence/：导出模型复跑证据。
runtime_source/：实际评估时的代码快照；运行仿真仍需现有Habitat环境与场景资产。
training_records/：训练配置、数据清单、验证记录和完成收据。
网络结构_V8.svg：可编辑结构图；PNG为同内容预览。
bundle_manifest.json：包内文件校验值。

推理加载（在whole_mainline_v8目录、有PyTorch及NumPy的环境中）：
  python load_planner.py
  from load_planner import load
  net = load('cuda')
  output = net(batch)
  next_positions = output['trajectory'][:, 0]
部署时必须保留公共任务控制、终点制动和外部安全检查，不能仅执行裸网络输出。

现有服务器复跑（指定新名字，避免覆盖既有结果）：
  cd /data/ybz/inspection/sos_air_ground_mainline_20261109
  CUDA_VISIBLE_DEVICES=0 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet bash \\
    /data/ybz/inspection/air_ground_predictive_20261109/python_runtime.sh \\
    evaluate_whole.py --checkpoint exports/whole_mainline_v8/planner.pt \\
    --name user_v8_replay_001 --seed 40048 --video
随后运行audit_neural_safety.py、audit_kinematics.py、audit_mission_finish.py，均带同一--name。

6. 输入与部署分工
depth [B,4,2,32,64]：毫米深度，过去已收到的四个时刻；image_pose [B,4,2,6]：拍摄位姿/方向。
packet [B,4,2,2]：有效标记与年龄；state [B,2,16]：遥测与当前任务状态。
task [B,9,10]：目标、法线、完成/驻留、平台归属；active [B,9]：当前目标。
goals [B,2,3]：安全观察终点，不能填成飞机表面的巡检目标点。
boxes [B,N,6]：已知组件AABB，loXYZ+hiXYZ，除去地面；单位米，Y轴向上。
全部神经网络和联合规划计算放在无人车端；无人机负责观测、回传与执行。
当前仿真对图像回传建模1–3步延迟和5%丢包，遥测为理想链路；未做真实链路测量。

7. 结论与下一步边界
当前已经形成可复现的固定场景任务可行基线。九点是全机环绕的代表性目标，
不等于全表面面积覆盖。仿真为静态近似C919与受限运动学，不是飞行动力学或实机证明。
接口包含空地信息融合，但尚未证明空中信息对地面规划的独立收益。
下一阶段最有价值的是让空中观测提供地面确实缺失的信息，并将预测的观测质量/
持续可见性用于规划训练；保持既定任务规则，用实际任务行为验证，再考虑消融和泛化。
'''
(OUT/'使用说明与结果.txt').write_text(summary,encoding='utf-8')

W,H=1440,1110;im=Image.new('RGB',(W,H),'#101c2b');draw=ImageDraw.Draw(im)
fontpath='C:/Windows/Fonts/msyh.ttc';fonts={n:ImageFont.truetype(fontpath,n) for n in [18,22,30]}
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',f'<rect width="{W}" height="{H}" fill="#101c2b"/>']
def text(x,y,value,size=18,color='#cbdbe9'):
    draw.text((x,y),value,font=fonts[size],fill=color)
    svg.append(f'<text x="{x}" y="{y+size}" font-family="Microsoft YaHei,Arial,sans-serif" font-size="{size}" fill="{color}">{html.escape(value)}</text>')
def box(rect,title,lines):
    x,y,x2,y2=rect;draw.rounded_rectangle(rect,15,fill='#213952',outline='#5d7b98',width=2)
    svg.append(f'<rect x="{x}" y="{y}" width="{x2-x}" height="{y2-y}" rx="15" fill="#213952" stroke="#5d7b98" stroke-width="2"/>')
    text(x+18,y+14,title,22,'white')
    for i,line in enumerate(lines):text(x+18,y+52+i*29,line)
def arrow(points):
    color='#54d9bd';draw.line(points,fill=color,width=4)
    x,y=points[-1];px,py=points[-2]
    if abs(x-px)>abs(y-py):s=1 if x>px else -1;tip=[(x,y),(x-12*s,y-6),(x-12*s,y+6)]
    else:s=1 if y>py else -1;tip=[(x,y),(x-6,y-12*s),(x+6,y-12*s)]
    draw.polygon(tip,fill=color)
    fmt=lambda p:' '.join(f'{x},{y}' for x,y in p)
    svg.append(f'<polyline points="{fmt(points)}" fill="none" stroke="{color}" stroke-width="4"/><polygon points="{fmt(tip)}" fill="{color}"/>')
text(35,22,'V8：空地联合直接轨迹规划与巡检后果预测',30,'white')
box((35,90,450,230),'无人车观测与遥测',['历史深度、位姿、速度和朝向','四个已接收时刻，当前任务状态'])
box((510,90,940,230),'无人机回传与遥测',['历史深度、拍摄位姿、消息年龄','延迟与有效标记；不用未来观测'])
box((1000,90,1405,230),'任务与已知几何',['全机九点、归属、完成与驻留','安全观察终点、已知CAD组件'])
box((280,300,1160,435),'SOS初始化编码器 + 空地状态融合',['卷积编码、历史GRU、Transformer，融合当前目标与安全观察终点','原SOS特征经任务数据微调；形成联合状态，不输入专家路线'])
arrow([(240,230),(240,265),(400,265),(400,300)]);arrow([(720,230),(720,300)])
arrow([(1190,230),(1190,265),(1060,265),(1060,300)])
box((35,510,745,705),'直接轨迹解码：学习意图 + 确定性约束',['递归GRU、目标反馈、局部膨胀边界特征','地空几何约束；地面转向和矢量加速度约束','输出24 × 2 × 3连续位置轨迹，覆盖4.8秒','每次仅执行前0.2秒；不搜索轨迹库'])
box((855,510,1405,705),'动作条件巡检后果头',['合格观测、稳定性、完成进度、视线','训练时提供任务相关辅助监督','监督未来只进入后果分支','当前不是显式世界模型策略优化器'])
arrow([(480,435),(480,470),(390,470),(390,510)])
arrow([(1000,435),(1000,470),(1120,470),(1120,510)])
arrow([(745,630),(855,630)])
box((35,785,745,950),'公共执行与任务控制',['任务顺序、观察终点和相机跟踪保持明确规则','外部再次检查2米净空、平台间距；必要时制动','只执行首步，接收新观测后重规划'])
box((855,785,1405,950),'计算分工与证据范围',['全部神经计算与联合规划在无人车端','无人机负责感知、回传与执行','固定场景两次完整复跑；泛化尚未验证'])
arrow([(390,705),(390,785)]);arrow([(390,950),(390,1000),(15,1000),(15,360),(280,360)])
text(45,1033,'闭环：实际执行 → 新观测 / 状态更新 → 下一次联合规划',22,'#54d9bd')
text(45,1071,'约419万参数；九个代表性目标；静态C919近似场景与受限运动学仿真',18)
svg.append('</svg>');(OUT/'网络结构_V8.svg').write_text('\n'.join(svg),encoding='utf-8');im.save(OUT/'网络结构_V8.png')

files={p.relative_to(OUT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.rglob('*'))
    if p.is_file() and '__pycache__' not in p.parts and p.name!='bundle_manifest.json'}
(OUT/'bundle_manifest.json').write_text(json.dumps(dict(model_run='whole_mainline_v8',files_sha256=files),indent=2,ensure_ascii=False),encoding='utf-8')
archive=ROOT/'C919_空地联合巡检基线_V8.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(OUT))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for name,digest in files.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
receipt=dict(status='passed',archive=str(archive),archive_bytes=archive.stat().st_size,
    archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(files)+1,verification=verification)
(ROOT/'baseline_v8_delivery_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt,ensure_ascii=False))
