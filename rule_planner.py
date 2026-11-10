"""Deterministic 2D/3D A* on conservatively expanded aircraft component boxes.

Known static CAD is allowed. Exact mesh checks verify accepted final routes.
The planner runs on the ground computer; the UAV receives waypoint commands.
"""
import heapq,itertools,time
import numpy as np
from scene_runtime import qualified_geometry
from safety import GROUND_MARGIN,AIR_MARGIN,AIR_ALTITUDE,INSPECTION_STANDOFF

class AStar:
    def __init__(self,world,platform,step=.5):
        self.world=world;self.platform=platform;self.step=step;self.calls=[]
        boxes=[]
        for name,m in world.parts.items():
            if name=='apron':continue
            b=m.bounds.copy()
            if platform=='ground':
                if b[0,1]>1.4+GROUND_MARGIN:continue
                b[0,[0,2]]-=.55+GROUND_MARGIN;b[1,[0,2]]+=.55+GROUND_MARGIN;b[:,1]=[-100,100]
            else:b[0]-=.35+AIR_MARGIN;b[1]+=.35+AIR_MARGIN
            boxes.append(b)
        self.boxes=np.asarray(boxes);self.free_cache={};self.edge_cache={}
        self.axes=[0,2] if platform=='ground' else [0,1,2]
        self.offsets=[np.asarray(d) for d in itertools.product((-1,0,1),repeat=len(self.axes)) if any(d)]

    def segment(self,a,b):
        a,b=np.asarray(a,float),np.asarray(b,float)
        if np.any(np.abs(np.array([a,b])[:,[0,2]])>[30,25]):return False
        if self.platform=='air' and (min(a[1],b[1])<AIR_ALTITUDE[0] or max(a[1],b[1])>AIR_ALTITUDE[1]):return False
        d=b-a;lo=np.zeros(len(self.boxes));hi=np.ones(len(self.boxes));possible=np.ones(len(self.boxes),bool)
        for k in range(3):
            if abs(d[k])<1e-10:
                possible&=(a[k]>=self.boxes[:,0,k])&(a[k]<=self.boxes[:,1,k])
            else:
                v=(self.boxes[:,:,k]-a[k])/d[k]
                lo=np.maximum(lo,v.min(1));hi=np.minimum(hi,v.max(1))
        return not bool(np.any(possible&(lo<=hi)))

    def point(self,key):
        p=np.zeros(3);p[self.axes]=np.asarray(key)*self.step;return p

    def search(self,start,goal):
        start,goal=np.asarray(start,float),np.asarray(goal,float);t=time.perf_counter();expanded=0
        if not self.segment(start,start) or not self.segment(goal,goal):return None
        if self.segment(start,goal):path=np.array([start,goal])
        else:
            # Start is an exact continuous pose, not silently snapped through obstacles.
            initial=tuple(np.rint(start[self.axes]/self.step).astype(int))
            attach=[]
            for off in [np.zeros(len(self.axes),int)]+self.offsets:
                key=tuple(np.asarray(initial)+off);p=self.point(key)
                if self.segment(start,p):attach.append((key,p))
            q=[];cost={};parent={}
            for key,p in attach:
                c=np.linalg.norm(p-start);cost[key]=c;parent[key]=None
                heapq.heappush(q,(c+np.linalg.norm(p-goal),c,key))
            end=None
            while q and expanded<60000:
                _,c,key=heapq.heappop(q)
                if c>cost[key]+1e-8:continue
                expanded+=1;p=self.point(key)
                if np.linalg.norm(p-goal)<=self.step*2 and self.segment(p,goal):end=key;break
                for off in self.offsets:
                    nxt=tuple(np.asarray(key)+off);v=c+self.step*np.linalg.norm(off)
                    if v>=cost.get(nxt,np.inf)-1e-9:continue
                    point=self.point(nxt)
                    if nxt not in self.free_cache:self.free_cache[nxt]=self.segment(point,point)
                    if not self.free_cache[nxt]:continue
                    edge=tuple(sorted([key,nxt]))
                    if edge not in self.edge_cache:self.edge_cache[edge]=self.segment(p,point)
                    if not self.edge_cache[edge]:continue
                    cost[nxt]=v;parent[nxt]=key
                    heapq.heappush(q,(v+np.linalg.norm(point-goal),v,nxt))
            if end is None:return None
            points=[goal];key=end
            while key is not None:points.append(self.point(key));key=parent[key]
            points.append(start);path=np.asarray(points[::-1])
            # Visibility shortening preserves the same swept-box constraints.
            smooth=[path[0]];i=0
            while i<len(path)-1:
                j=len(path)-1
                while j>i+1 and not self.segment(path[i],path[j]):j-=1
                smooth.append(path[j]);i=j
            path=np.asarray(smooth)
        keep=np.r_[True,np.linalg.norm(np.diff(path,axis=0),axis=1)>1e-7];path=path[keep]
        if len(path)==1:path=np.vstack([path,path])
        check=self.world.ground_segment if self.platform=='ground' else self.world.air_segment
        # Refine the conservative interval bound near the boundary rather than
        # relaxing the physical clearance. A coarse sample can reject a safe edge.
        assert all(check(a,b) or (self.platform=='ground' and check(a,b,sampling_step=.02))
                   for a,b in zip(path[:-1],path[1:])),('box/mesh disagreement',self.platform,path)
        self.calls.append(dict(platform=self.platform,start=start.tolist(),goal=goal.tolist(),
            path=path.tolist(),expanded_nodes=expanded,length_m=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),
            wall_s=time.perf_counter()-t,mesh_verified=True))
        return path

    def inspection_station(self,start,targets):
        center=np.mean([t['center'] for t in targets],axis=0);normal=np.mean([t['normal'] for t in targets],axis=0)
        normal/=np.linalg.norm(normal);candidates=[]
        for dist in INSPECTION_STANDOFF:
            # A wider tangential search is required once aircraft clearance is
            # increased: a normal-only view can lie in the inflated wing box.
            for offset in [0,-1.,1.,-2.,2.,-3.,3.,-4.,4.]:
                camera=center+normal*dist+[offset,0,0]
                if self.platform=='ground':camera[1]=1.4
                else:camera[1]=max(2.0,camera[1])
                body=camera.copy()
                if self.platform=='ground':body[1]=0
                if not self.segment(body,body):continue
                if all(qualified_geometry(camera,t['center'],t['normal'],self.world,look_at=center) for t in targets):
                    candidates.append((np.linalg.norm(body-start),body))
        for _,body in sorted(candidates,key=lambda x:x[0]):
            path=self.search(start,body)
            if path is not None:return body,center,path
        raise RuntimeError(f'No reachable {self.platform} observation station for {targets[0]["group"]}')
