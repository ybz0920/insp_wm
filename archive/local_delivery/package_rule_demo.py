"""Produce an offline viewer and independently check the recorded demo trace."""
from pathlib import Path
import base64,json,hashlib,zipfile,shutil
import numpy as np
ROOT=Path(__file__).resolve().parent
RUN=ROOT/'runs/rule_demo_v3'

def main():
    report=json.loads((RUN/'report.json').read_text());trace=json.loads((RUN/'trace.json').read_text())
    plans=json.loads((RUN/'plans.json').read_text());packets=json.loads((RUN/'aerial_packets.json').read_text())
    events=json.loads((RUN/'events.json').read_text());timeline=json.loads((RUN/'video_timeline.json').read_text())
    assert report['status']=='passed' and all(trace[-1]['done'])
    assert all(p['mesh_verified'] for p in plans)
    assert any(p['expanded_nodes']>0 for p in plans if p['platform']=='ground')
    assert any(p['expanded_nodes']>0 for p in plans if p['platform']=='air')
    dwell=np.zeros((2,9),int);recovered=np.zeros(9,bool);first={}
    for i,row in enumerate(trace):
        assert row['tick']==i
        received=np.zeros(9,bool) if i==0 else np.array(packets[i-1]['air_qualified'])
        assert np.array_equal(received,row['air_received_qualified'])
        assert packets[i]['available_tick']==i+1
        q=np.array([row['ground_qualified'],received]);dwell=np.where(q,dwell+1,0)
        for p,j in zip(*np.where(dwell>=3)):first.setdefault(f'{p}:{j}',row['time_s'])
        recovered|=(dwell>=3).any(0)
        assert np.array_equal(recovered,row['done'])
    metrics={}
    for name,limit,accel in [('ground',.6,.5),('air',.8,.8)]:
        pos=np.array([t[name] for t in trace]);vel=np.array([t[name+'_velocity'] for t in trace])
        speed=np.linalg.norm(vel,axis=1).max();acc=np.linalg.norm(np.diff(vel,axis=0),axis=1).max()/.2
        step=np.linalg.norm(np.diff(pos,axis=0),axis=1).max()/.2
        assert speed<=limit+1e-6 and acc<=accel+1e-6 and step<=limit+1e-6
        metrics[name]=dict(max_speed_mps=float(speed),max_acceleration_mps2=float(acc),max_step_speed_mps=float(step))
    assert all(f'0:{i}' in first for i in range(6)) and all(f'1:{i}' in first for i in range(6,9))
    data=np.load(RUN/'observations.npz');assert len(data['ticks'])==report['collected_depth_pairs']
    assert data['ground_depth'].shape==data['air_depth'].shape==(43,128,128)
    assert np.isfinite(data['ground_depth']).all() and np.isfinite(data['air_depth']).all()
    audit=dict(status='passed',completion_reconstructed_from_observed_dwell=True,one_tick_air_delay_verified=True,
        both_platforms_used_astar_search=True,ground_completed_targets=6,air_completed_targets=3,
        motion=metrics,first_qualified_times=first,depth_pairs=43)
    (RUN/'audit.json').write_text(json.dumps(audit,indent=2))
    payload=dict(report=report,trace=trace,timeline=timeline,events=events)
    video=base64.b64encode((RUN/'demo.mp4').read_bytes()).decode()
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>C919 车机协同巡检演示</title><style>
*{box-sizing:border-box}body{margin:0;background:#0b1422;color:#e3edf8;font-family:system-ui,"Microsoft YaHei",sans-serif}main{max-width:1280px;margin:auto;padding:28px}h1{font-size:27px;margin:0 0 8px}.sub{color:#9bb0c6;line-height:1.7}.cards{display:flex;gap:14px;margin:20px 0}.card{flex:1;background:#17263a;padding:16px;border-radius:12px}.card b{font-size:26px;display:block;margin-top:5px}.orange{color:#ff9e42}.cyan{color:#32d6ec}video{display:block;width:100%;background:#000;border-radius:12px}button,select{background:#233a55;border:1px solid #46617e;color:white;border-radius:8px;padding:10px 16px;cursor:pointer;margin:5px 6px 5px 0}.controls{margin:14px 0}.status{padding:16px;background:#17263a;border-radius:12px;line-height:1.8}footer{font-size:13px;color:#9bb0c6;line-height:1.8;margin-top:20px}@media(max-width:600px){main{padding:12px}.cards{flex-wrap:wrap}.card{min-width:40%}}
</style><main><h1>C919 车机协同巡检</h1><div class="sub">无人车检查发动机与机身侧面；无人机检查机翼上表面，然后转入跟随。<br>规则分配 · 自动绕障 · 停稳观测 · 实际仿真录像</div>
<div class="cards"><div class="card">当前完成<b id="done">0 / 9</b></div><div class="card">场景时间<b id="time">0.0 s</b></div><div class="card orange">无人车完成<b>6 个目标</b></div><div class="card cyan">无人机完成<b>3 个目标</b></div></div>
<video id="video" controls playsinline preload="auto" src="data:video/mp4;base64,__VIDEO__"></video>
<div class="controls"><button id="restart">从头播放</button><button data-t="20.4">发动机完成</button><button data-t="21">机翼完成 → 跟随</button><button data-t="39.4">全部完成</button><label>回放速度 <select id="speed"><option value="0.125">接近场景时间</option><option value="0.5">慢速</option><option value="1" selected>快速</option></select></label></div>
<div class="status"><span class="orange" id="g"></span><br><span class="cyan" id="a"></span><br><span id="event"></span></div>
<footer>画面左上：真实三维场景与车机模型；右上：路径与目标状态；下方：车载及机载相机。默认加速回放，以画面场景时间为准。<br>这是已知静态地图、理想定位条件下的运动学工程 demo；不是学习式世界模型成绩或真实飞行验证。网页可离线打开，视频与执行记录均已内嵌。</footer></main>
<script>const DATA=__DATA__;const v=document.getElementById('video');const $=id=>document.getElementById(id);
function mode(s){return s.replace('inspect nacelle','发动机巡检').replace('inspect fuselage','机身侧面巡检').replace('inspect upper_wing','机翼上表面巡检').replace('completed','任务完成').replace('follow','跟随无人车').replace('idle','待命')}
function update(){let fi=Math.min(DATA.timeline.frame_ticks.length-1,Math.floor(v.currentTime*DATA.timeline.fps));let tick=DATA.timeline.frame_ticks[fi];let r=DATA.trace[tick];$('done').textContent=r.done.filter(Boolean).length+' / 9';$('time').textContent=r.time_s.toFixed(1)+' s';$('g').textContent='无人车：'+mode(r.ground_mode)+' | 位置 '+r.ground.map(x=>x.toFixed(1)).join(', ')+' m';$('a').textContent='无人机：'+mode(r.air_mode)+' | 高度 '+r.air[1].toFixed(1)+' m';$('event').textContent='巡检记录：连续 3 步合格才记为完成；空中观测延迟 0.2 s 回传。'}
v.addEventListener('timeupdate',update);v.addEventListener('loadedmetadata',update);$('restart').onclick=()=>{v.currentTime=0;v.play()};$('speed').onchange=e=>v.playbackRate=+e.target.value;
document.querySelectorAll('[data-t]').forEach(b=>b.onclick=()=>{let n=DATA.timeline.frame_ticks.findIndex(t=>t*.2>=Number(b.dataset.t)-.001);v.currentTime=Math.max(0,n)/DATA.timeline.fps;v.pause();update()});update();</script></html>'''
    (ROOT/'C919_车机巡检_demo.html').write_text(html.replace('__VIDEO__',video).replace('__DATA__',json.dumps(payload)),encoding='utf8')
    source_names=['rule_planner.py','demo_robots.py','run_rule_demo.py','scene_runtime.py','inspection_fixture.py','onboard.py','package_rule_demo.py']
    snap=RUN/'source';snap.mkdir(exist_ok=True)
    for name in source_names:shutil.copy2(ROOT/name,snap/name)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snap.iterdir() if p.is_file()}
    (RUN/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
    print(json.dumps(audit,ensure_ascii=False))

if __name__=='__main__':main()
