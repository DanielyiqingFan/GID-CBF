"""Standalone offline five-capsule interactive simulation."""
from collections import deque
import argparse
import json
from pathlib import Path
import sys
import threading
import time
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np
from PySide6 import QtCore, QtWidgets

from .controller import Controller
from .demo_widgets import FiveWindow, MAX_SPEEDS

ROOT=Path(__file__).resolve().parent.parent
BASE=np.array([-.4,.025,.065]); PERIOD=.05
NAMES=('j2n6s300_link_2_auto','j2n6s300_link_3_auto','j2n6s300_link_4_auto','j2n6s300_link_5_auto','existing_end_effector')
JOINTS=tuple(f'oarbot_silver/j2n6s300_joint_{i}' for i in range(1,7))


def rotation_error(current, target):
    r=target@current.T; angle=float(np.arccos(np.clip((np.trace(r)-1)*.5,-1,1)))
    if angle < 1e-8:return np.zeros(3)
    if np.pi-angle < 1e-5:
        d=np.maximum(np.diag(r)+1,0);i=int(np.argmax(d));axis=np.zeros(3);axis[i]=np.sqrt(d[i])*.5
        for j in ((i+1)%3,(i+2)%3):
            if axis[i]>1e-8:axis[j]=(r[j,i]+r[i,j])/(4*axis[i])
        return angle*axis/max(np.linalg.norm(axis),1e-8)
    return angle*np.array([r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]])/(2*np.sin(angle))


class Simulator:
    def __init__(self, urdf, config):
        scene=np.load(ROOT/'assets/clutter_scene.npz');self.cloud=np.asarray(scene['points_xyz'],dtype=np.float32);self.labels=scene['object_ids']
        self.ctrl=Controller(urdf,config,self.cloud-BASE,tip_link='oarbot_silver/j2n6s300_link_6',joint_names=JOINTS,
            reference_link='oarbot_silver/j2n6s300_link_base',capsule_names=NAMES,
            atlas_settings=[(32,16,4),(32,16,4),(16,12,3),(16,8,2),(32,16,4)],velocity_limits=MAX_SPEEDS)
        self.initial=np.asarray(json.loads((ROOT/'assets/evaluation_poses.json').read_text())['initial']['q']);self.q=self.initial.copy()
        _,rotations,_,_,_=jax.device_get(self.ctrl.fk.run(jnp.asarray(self.q,dtype=jnp.float32)));self.target_rotation=rotations[-1]
        tree=ET.parse(urdf).getroot();self.limits=[]
        for name in JOINTS:
            joint=next(x for x in tree.findall('joint') if x.get('name')==name);limit=joint.find('limit')
            self.limits.append((float(limit.get('lower')),float(limit.get('upper'))) if limit is not None and limit.get('lower') is not None and limit.get('upper') is not None else (None,None))
        self.lock=threading.Lock();self.input=np.zeros(3);self.state=None;self.message='预热中';self.running=True;self.reset_requested=False
        self.mode='Five-capsule low score';self.history=deque(maxlen=400);self.start=time.monotonic()

    def loop(self):
        try:
            while self.running:
                started=time.perf_counter()
                with self.lock:
                    direction=self.input.copy(); reset=self.reset_requested;self.reset_requested=False
                if reset:self.q=self.initial.copy()
                centers,rot,linear,angular,skeleton=jax.device_get(self.ctrl.fk.run(jnp.asarray(self.q,dtype=jnp.float32)))
                norm=np.linalg.norm(direction)
                if norm>1:direction/=norm
                desired=np.r_[.1*direction,1.5*rotation_error(rot[-1],self.target_rotation)]
                jac=np.vstack((linear[-1],angular[-1]));nominal=np.clip(jac.T@np.linalg.solve(jac@jac.T+1e-4*np.eye(6),desired),-MAX_SPEEDS,MAX_SPEEDS)
                safe,diag=self.ctrl.step(self.q,nominal)
                proposed=self.q+PERIOD*safe
                if any((lo is not None and proposed[i]<lo) or (hi is not None and proposed[i]>hi) for i,(lo,hi) in enumerate(self.limits)):
                    safe=np.zeros(6);proposed=self.q.copy();diag['qp']['status']='joint limit; stopped'
                caps=diag['capsules']
                for cap in caps:
                    cap['center']=cap['center']+BASE;cap['nearest']=cap['nearest']+BASE;cap['pair']=cap['pair']+BASE
                t=time.monotonic()-self.start
                state=dict(capsules=caps,skeleton=skeleton+BASE,qdot=safe,nominal=nominal,info=diag['qp'],
                           elapsed=(time.perf_counter()-started)*1000,time=t,max_raw_violation=diag['max_all_point_violation'])
                self.q=proposed
                with self.lock:self.state=state;self.history.append((t,safe.copy()));self.message='就绪'
                time.sleep(max(0,PERIOD-(time.perf_counter()-started)))
        except Exception as exc:
            with self.lock:self.message='错误: '+str(exc);self.input[:]=0;self.running=False
            import traceback;traceback.print_exc()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--urdf',type=Path,default=ROOT/'assets/robot.urdf');parser.add_argument('--config',type=Path,default=ROOT/'configs/capsules.json');parser.add_argument('--smoke-test',action='store_true');args=parser.parse_args()
    app=QtWidgets.QApplication(sys.argv);sim=Simulator(args.urdf,args.config);window=FiveWindow(sim);window.show();threading.Thread(target=sim.loop,daemon=True).start()
    if args.smoke_test:
        def finish():
            with sim.lock:state=sim.state;message=sim.message
            print('SMOKE',message,'state',state is not None,flush=True);window.close();app.quit()
        QtCore.QTimer.singleShot(15000,finish)
    sys.exit(app.exec())


if __name__=='__main__':main()
