import hashlib,json,re,subprocess
import imageio_ffmpeg
from scene_runtime import ROOT

path=ROOT/'evaluation/whole_neural_validation_v8/demo.mp4'
p=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-i',str(path),'-f','null','-'],capture_output=True,text=True)
assert p.returncode==0,p.stderr
size=re.search(r'Video:.*?(\d{3,5})x(\d{3,5})',p.stderr)
frames=re.findall(r'frame=\s*(\d+)',p.stderr)
duration=re.search(r'Duration:\s*([0-9:.]+)',p.stderr)
result=dict(status='passed',all_frames_decoded=True,resolution=[int(v) for v in size.groups()] if size else None,
    decoded_frames=int(frames[-1]) if frames else None,duration=duration.group(1) if duration else None,
    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scope='video artifact integrity; task evidence is in execution audits')
(path.parent/'video_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
