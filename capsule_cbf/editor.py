"""Offline visual-mesh capsule fitter/editor. No robot control or ROS."""
from copy import deepcopy
import argparse
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import trimesh
import open3d as o3d

from .urdf_kinematics import URDFKinematics, _rotation_xyz

ROOT=Path(__file__).resolve().parent.parent
URDF=ROOT/'assets/robot.urdf'
MESH_ROOT=ROOT/'assets/oarbot_description'
OUT=ROOT/'configs'
CONFIG=OUT/'capsules.json'
PREFIX='oarbot_silver/j2n6s300_link_'
LINKS=[PREFIX+str(i) for i in range(1,7)]
DISPLAY=[PREFIX+'base']+LINKS+[PREFIX+f'finger_{i}' for i in range(1,4)]+[PREFIX+f'finger_tip_{i}' for i in range(1,4)]
POSE=ROOT/'assets/evaluation_poses.json'


def vec(node,key,default):
    return np.asarray([float(x) for x in node.get(key).split()],dtype=float) if node is not None and node.get(key) else np.asarray(default,dtype=float)


def rpy_from_matrix(r):
    pitch=np.arcsin(np.clip(-r[2,0],-1,1));c=np.cos(pitch)
    return np.array([np.arctan2(r[2,1],r[2,2]),pitch,np.arctan2(r[1,0],r[0,0])]) if abs(c)>1e-8 else np.array([0.,pitch,np.arctan2(-r[0,1],r[1,1])])


def fit(points,margin=.004):
    points=np.asarray(points);origin=points.mean(axis=0);_,_,vh=np.linalg.svd(points-origin,full_matrices=False)
    axis=vh[0]
    if axis[np.argmax(np.abs(axis))]<0:axis=-axis
    t=(points-origin)@axis;lo=float(t.min());hi=float(t.max());center=origin+axis*(lo+hi)/2
    half=(hi-lo)/2;rel=points-center;along=np.clip(rel@axis,-half,half)
    radius=float(np.linalg.norm(rel-along[:,None]*axis,axis=1).max())+margin
    helper=np.array([1.,0.,0.]) if abs(axis[0])<.8 else np.array([0.,1.,0.])
    x=helper-axis*np.dot(helper,axis);x/=np.linalg.norm(x);rot=np.column_stack((x,np.cross(axis,x),axis))
    return dict(local_position=center.tolist(),local_rpy=rpy_from_matrix(rot).tolist(),radius=radius,half_length=half)


def capsule_distance(points,cap):
    rot=_rotation_xyz(cap['local_rpy']);axis=rot[:,2];center=np.asarray(cap['local_position']);rel=points-center
    along=np.clip(np.sum(rel*axis,axis=1),-cap['half_length'],cap['half_length'])
    return np.linalg.norm(rel-along[:,None]*axis,axis=1)-cap['radius']


class Model:
    def __init__(self):
        root=ET.parse(URDF).getroot();self.kin={};self.mesh={};self.vertices={};self.missing=[]
        poses=json.loads(POSE.read_text());self.q=np.asarray(poses['initial']['q'],dtype=float)
        reference=URDFKinematics(URDF,PREFIX+'base',allow_empty=True)
        ref,_,_=reference.forward(np.empty(0));self.ref_inv=np.linalg.inv(ref)
        for name in DISPLAY:
            element=root.find(f"./link[@name='{name}']")
            if element is None:continue
            try:self.kin[name]=URDFKinematics(URDF,name,allow_empty=True)
            except ValueError as exc:self.missing.append(f'{name}: {exc}');continue
            blocks=[];allv=[]
            for visual in element.findall('visual'):
                m=visual.find('geometry/mesh')
                if m is None:continue
                uri=m.get('filename','');prefix='package://oarbot_description/'
                if not uri.startswith(prefix):self.missing.append(uri);continue
                path=MESH_ROOT/uri[len(prefix):]
                if not path.exists():self.missing.append(str(path));continue
                mesh=trimesh.load(str(path),force='mesh',process=False)
                vertices=np.asarray(mesh.vertices,dtype=float)*vec(m,'scale',(1,1,1))
                origin=visual.find('origin');r=_rotation_xyz(vec(origin,'rpy',(0,0,0)));xyz=vec(origin,'xyz',(0,0,0))
                vertices=vertices@r.T+xyz;faces=np.asarray(mesh.faces,dtype=np.int64);allv.append(vertices)
                # Rendering is simplified only; coverage uses all original vertices.
                simplified=o3d.geometry.TriangleMesh()
                simplified.vertices=o3d.utility.Vector3dVector(vertices)
                simplified.triangles=o3d.utility.Vector3iVector(faces.astype(np.int32))
                simplified.remove_duplicated_vertices()
                simplified.remove_degenerate_triangles()
                if len(simplified.triangles)>240:simplified=simplified.simplify_quadric_decimation(240)
                blocks.append(np.asarray(simplified.vertices)[np.asarray(simplified.triangles)])
            if allv:self.vertices[name]=np.concatenate(allv);self.mesh[name]=np.concatenate(blocks)
        self.caps=[];self.selection=-1;self.undo=[];self.uncovered=np.empty((0,3))

    def link_transform(self,link):
        kin=self.kin[link];mapping={f'oarbot_silver/j2n6s300_joint_{i+1}':v for i,v in enumerate(self.q)}
        q=np.asarray([mapping.get(name,0.) for name in kin.joint_names]);tf,_,_=kin.forward(q)
        return self.ref_inv@tf

    def initial_caps(self):
        caps=[]
        for link in LINKS:
            if link in self.vertices:
                cap=dict(name=link.split('/')[-1]+'_auto',parent_link=link,kind='capsule',**fit(self.vertices[link]))
                caps.append(cap)
        caps.append(dict(name='existing_end_effector',parent_link=LINKS[-1],kind='capsule',
                         local_position=[0.,0.,-.08],local_rpy=[0.,0.,0.],radius=.06,half_length=.1))
        return caps

    def save(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        payload=dict(version=1,units='m and rad',source_urdf=str(URDF),reference_frame=PREFIX+'base',
            capsule_convention='local_rpy rotates capsule +Z; half_length is half the cylinder segment, excluding hemispherical caps',
            source_geometry='visual meshes; fingers shown but not automatically fitted; camera excluded',primitives=self.caps)
        path.write_text(json.dumps(payload,indent=2),encoding='utf-8')


class Canvas(QtWidgets.QWidget):
    edit_started=QtCore.Signal()
    capsule_moved=QtCore.Signal()
    def __init__(self,model):
        super().__init__();self.model=model;self.yaw=-.75;self.pitch=.8;self.scale=820.;self.last=None;self.mesh_opacity=.72;self.show_all=True;self.show_uncovered=True;self.mesh_cache=None;self.mesh_cache_key=None
        self.setMinimumSize(610,500)
    def transform(self,p):
        p=np.asarray(p)-np.array([0.,0.,.4]);cy,sy=np.cos(self.yaw),np.sin(self.yaw)
        x=cy*p[...,0]-sy*p[...,1];y=sy*p[...,0]+cy*p[...,1]
        vertical=np.cos(self.pitch)*p[...,2]-np.sin(self.pitch)*y
        depth=np.sin(self.pitch)*p[...,2]+np.cos(self.pitch)*y
        return np.stack((self.width()*.50+x*self.scale,self.height()*.55-vertical*self.scale,depth),axis=-1)
    def mousePressEvent(self,e):
        self.last=e.position()
        if e.button()==QtCore.Qt.MouseButton.RightButton and self.model.selection>=0:self.edit_started.emit()
    def mouseMoveEvent(self,e):
        if self.last is not None and e.buttons()&QtCore.Qt.MouseButton.LeftButton:
            d=e.position()-self.last;self.yaw+=d.x()*.008;self.pitch=float(np.clip(self.pitch+d.y()*.008,-1.45,1.45));self.last=e.position();self.update()
        elif self.last is not None and e.buttons()&QtCore.Qt.MouseButton.RightButton and self.model.selection>=0:
            d=e.position()-self.last;self.last=e.position();sx=d.x()/self.scale;vertical=-d.y()/self.scale
            yr=-np.sin(self.pitch)*vertical;cy,sy=np.cos(self.yaw),np.sin(self.yaw)
            world_delta=np.array([cy*sx+sy*yr,-sy*sx+cy*yr,np.cos(self.pitch)*vertical])
            cap=self.model.caps[self.model.selection];tf=self.model.link_transform(cap['parent_link'])
            cap['local_position']=(np.asarray(cap['local_position'])+tf[:3,:3].T@world_delta).tolist()
            self.capsule_moved.emit();self.update()
    def mouseReleaseEvent(self,e):self.last=None
    def wheelEvent(self,e):self.scale=float(np.clip(self.scale*(1.12 if e.angleDelta().y()>0 else .89),180,1800));self.update()
    def paintEvent(self,e):
        painter=QtGui.QPainter(self);painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing);painter.fillRect(self.rect(),QtGui.QColor('#f0f4f4'))
        transforms={link:self.model.link_transform(link) for link in self.model.mesh}
        selected=self.model.caps[self.model.selection]['parent_link'] if self.model.selection>=0 else None
        key=(self.width(),self.height(),self.yaw,self.pitch,self.scale,self.mesh_opacity,selected,tuple(self.model.q))
        if self.mesh_cache_key!=key:
            image=QtGui.QImage(self.size(),QtGui.QImage.Format.Format_ARGB32_Premultiplied);image.fill(QtCore.Qt.GlobalColor.transparent)
            meshpainter=QtGui.QPainter(image);meshpainter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            triangles=[]
            for link,faces in self.model.mesh.items():
                tf=transforms[link];xyz=faces@tf[:3,:3].T+tf[:3,3];screen=self.transform(xyz)
                for tri in screen:triangles.append((float(tri[:,2].mean()),tri,link))
            triangles.sort(key=lambda x:x[0]);meshpainter.setPen(QtCore.Qt.PenStyle.NoPen)
            for _,tri,link in triangles:
                color=QtGui.QColor('#4d7b87' if link==selected else '#52666b');color.setAlphaF(self.mesh_opacity)
                meshpainter.setBrush(color);meshpainter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(float(v[0]),float(v[1])) for v in tri]))
            meshpainter.end();self.mesh_cache=image;self.mesh_cache_key=key
        painter.drawImage(0,0,self.mesh_cache)
        if self.show_uncovered and selected in self.model.vertices:
            uncovered=self.model.uncovered
            if len(uncovered):
                if len(uncovered)>2000:uncovered=uncovered[np.linspace(0,len(uncovered)-1,2000,dtype=int)]
                tf=transforms[selected];screen=self.transform(uncovered@tf[:3,:3].T+tf[:3,3])
                painter.setPen(QtGui.QPen(QtGui.QColor('#e62948'),3))
                painter.drawPoints([QtCore.QPointF(float(p[0]),float(p[1])) for p in screen])
        for i,cap in enumerate(self.model.caps):
            if not self.show_all and i!=self.model.selection:continue
            tf=transforms.get(cap['parent_link'])
            if tf is None:continue
            rot=tf[:3,:3]@_rotation_xyz(cap['local_rpy']);center=tf[:3,:3]@np.asarray(cap['local_position'])+tf[:3,3]
            t=np.linspace(0,2*np.pi,33);radius=cap['radius'];half=cap['half_length'];color=QtGui.QColor('#f26c39' if i==self.model.selection else '#77a6a0')
            color.setAlpha(235 if i==self.model.selection else 110);painter.setPen(QtGui.QPen(color,2.2 if i==self.model.selection else 1.1))
            for z in (-half,half):
                local=np.column_stack((radius*np.cos(t),radius*np.sin(t),np.full_like(t,z)));xyz=local@rot.T+center;screen=self.transform(xyz)
                painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(float(v[0]),float(v[1])) for v in screen]))
            for ang in np.linspace(0,2*np.pi,8,endpoint=False):
                local=np.array([[radius*np.cos(ang),radius*np.sin(ang),-half],[radius*np.cos(ang),radius*np.sin(ang),half]])
                screen=self.transform(local@rot.T+center);painter.drawLine(QtCore.QPointF(*screen[0,:2]),QtCore.QPointF(*screen[1,:2]))
            for ang in (0,np.pi/2):
                for sign in (-1,1):
                    phi=np.linspace(0,np.pi/2,18);local=np.column_stack((radius*np.cos(phi)*np.cos(ang),radius*np.cos(phi)*np.sin(ang),sign*(half+radius*np.sin(phi))))
                    screen=self.transform(local@rot.T+center);painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(float(v[0]),float(v[1])) for v in screen]))
        painter.setPen(QtGui.QColor('#365158'));painter.drawText(16,25,'URDF visual mesh  |  橙色：选中 capsule')


class Window(QtWidgets.QMainWindow):
    def __init__(self,model,config_path=CONFIG):
        super().__init__();self.model=model;self.config_path=Path(config_path);self.updating=False;self.animation_running=False;self.setWindowTitle('Kinova Capsule Editor');self.resize(1350,850)
        widget=QtWidgets.QWidget();self.setCentralWidget(widget);main=QtWidgets.QHBoxLayout(widget)
        side=QtWidgets.QVBoxLayout();main.addLayout(side,0);self.canvas=Canvas(model);main.addWidget(self.canvas,1)
        self.canvas.edit_started.connect(self.checkpoint);self.canvas.capsule_moved.connect(lambda:self.select(self.model.selection))
        title=QtWidgets.QLabel('Capsule Editor');title.setStyleSheet('font-size:19px;font-weight:600');side.addWidget(title)
        self.list=QtWidgets.QListWidget();self.list.setMinimumWidth(290);self.list.setMaximumHeight(210);self.list.currentRowChanged.connect(self.select);side.addWidget(self.list)
        row=QtWidgets.QHBoxLayout();side.addLayout(row)
        for label,fn in [('新增',self.add),('复制',self.duplicate),('删除',self.delete),('撤销',self.undo)]:
            b=QtWidgets.QPushButton(label);b.clicked.connect(fn);row.addWidget(b)
        form=QtWidgets.QFormLayout();side.addLayout(form)
        self.link_select=QtWidgets.QComboBox()
        for link in self.model.mesh:self.link_select.addItem(link.split('/')[-1],link)
        self.link_select.currentIndexChanged.connect(self.change_link);form.addRow('所属 link',self.link_select)
        self.spin={}
        for key,label,minimum,maximum,step in [('x','位置 X (m)',-2,2,.005),('y','位置 Y (m)',-2,2,.005),('z','位置 Z (m)',-2,2,.005),
            ('roll','Roll (°)',-360,360,2),('pitch','Pitch (°)',-360,360,2),('yaw','Yaw (°)',-360,360,2),
            ('radius','半径 (m)',.001,1,.002),('length','圆柱段长度 (m)',0,3,.005)]:
            spin=QtWidgets.QDoubleSpinBox();spin.setRange(minimum,maximum);spin.setDecimals(4 if key in ('x','y','z','radius','length') else 2)
            spin.setSingleStep(step);spin.valueChanged.connect(self.edit);self.spin[key]=spin;form.addRow(label,spin)
        self.cover=QtWidgets.QLabel();self.cover.setWordWrap(True);side.addWidget(self.cover)
        self.all=QtWidgets.QCheckBox('显示全部 capsules');self.all.setChecked(True);self.all.toggled.connect(self.show_all);side.addWidget(self.all)
        uncovered=QtWidgets.QCheckBox('高亮未覆盖顶点');uncovered.setChecked(True)
        uncovered.toggled.connect(lambda v:(setattr(self.canvas,'show_uncovered',v),self.canvas.update()));side.addWidget(uncovered)
        side.addWidget(QtWidgets.QLabel('机器人透明度'));slider=QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal);slider.setRange(10,100);slider.setValue(72)
        slider.valueChanged.connect(lambda v:(setattr(self.canvas,'mesh_opacity',v/100),self.canvas.update()));side.addWidget(slider)
        buttons=QtWidgets.QHBoxLayout();side.addLayout(buttons)
        for label,fn in [('自动拟合当前 link',self.refit),('保存配置',self.save),('加载配置',self.load)]:
            b=QtWidgets.QPushButton(label);b.clicked.connect(fn);buttons.addWidget(b)
        side.addWidget(QtWidgets.QLabel('关节角度 (deg)'))
        joints=QtWidgets.QGridLayout();side.addLayout(joints)
        self.joint_spins=[]
        for i in range(6):
            s=QtWidgets.QDoubleSpinBox();s.setRange(-360,360);s.setDecimals(1);s.setValue(np.degrees(model.q[i]));s.setSingleStep(5)
            s.valueChanged.connect(lambda value,index=i:self.joint(index,value));joints.addWidget(QtWidgets.QLabel(f'J{i+1}'),i//3,(i%3)*2);joints.addWidget(s,i//3,(i%3)*2+1)
            self.joint_spins.append(s)
        motion=QtWidgets.QHBoxLayout();side.addLayout(motion)
        self.play_button=QtWidgets.QPushButton('播放运动');self.play_button.clicked.connect(self.toggle_animation);motion.addWidget(self.play_button)
        reset_pose=QtWidgets.QPushButton('恢复初始姿态');reset_pose.clicked.connect(self.reset_pose);motion.addWidget(reset_pose)
        self.initial_pose=model.q.copy();self.animation_timer=QtCore.QTimer(self);self.animation_timer.setInterval(50);self.animation_timer.timeout.connect(self.animation_tick)
        self.status=QtWidgets.QLabel('已加载：'+str(self.config_path));self.status.setWordWrap(True);side.addWidget(self.status);side.addStretch(1)
        self.setStyleSheet('QWidget{font-family:Microsoft YaHei;font-size:12px;} QPushButton{padding:5px;} QDoubleSpinBox{padding:3px;}')
        self.refresh_list(0)

    def refresh_list(self,selected):
        self.updating=True;self.list.clear()
        for c in self.model.caps:self.list.addItem(c['name']+'  ·  '+c['parent_link'].split('_')[-1])
        self.updating=False;self.list.setCurrentRow(min(max(selected,0),len(self.model.caps)-1));self.select(self.list.currentRow())
    def select(self,index):
        if self.updating:return
        self.model.selection=index
        if index<0 or index>=len(self.model.caps):self.model.uncovered=np.empty((0,3));self.cover.setText('');self.canvas.update();return
        c=self.model.caps[index];self.updating=True
        self.link_select.setCurrentIndex(self.link_select.findData(c['parent_link']))
        vals=list(c['local_position'])+list(np.degrees(c['local_rpy']))+[c['radius'],2*c['half_length']]
        for key,val in zip(('x','y','z','roll','pitch','yaw','radius','length'),vals):self.spin[key].setValue(float(val))
        self.updating=False;self.coverage();self.canvas.update()
    def checkpoint(self):
        self.model.undo.append(deepcopy(self.model.caps));self.model.undo=self.model.undo[-80:]
    def change_link(self,index):
        if self.updating or self.model.selection<0 or index<0:return
        self.checkpoint();self.model.caps[self.model.selection]['parent_link']=self.link_select.itemData(index)
        self.refresh_list(self.model.selection)
    def edit(self,*args):
        if self.updating or self.model.selection<0:return
        self.checkpoint();c=self.model.caps[self.model.selection]
        c['local_position']=[self.spin[x].value() for x in ('x','y','z')]
        c['local_rpy']=np.radians([self.spin[x].value() for x in ('roll','pitch','yaw')]).tolist()
        c['radius']=self.spin['radius'].value();c['half_length']=self.spin['length'].value()/2
        self.coverage();self.canvas.update()
    def coverage(self):
        c=self.model.caps[self.model.selection];points=self.model.vertices.get(c['parent_link'])
        if points is None:self.model.uncovered=np.empty((0,3));self.cover.setText('此 link 没有可检查的 visual mesh');return
        related=[v for v in self.model.caps if v['parent_link']==c['parent_link']]
        distance=np.min(np.stack([capsule_distance(points,v) for v in related]),axis=0)
        outside=distance>1e-6
        self.model.uncovered=points[outside]
        self.cover.setText(f"该 link 联合覆盖：{len(points)-int(outside.sum())}/{len(points)} 顶点\n未覆盖 {int(outside.sum())}  |  最大漏出 {max(0,float(distance.max()))*1000:.2f} mm")
    def add(self):
        if self.model.selection<0:return
        self.checkpoint();link=self.model.caps[self.model.selection]['parent_link'];self.model.caps.append(dict(name=f'capsule_{len(self.model.caps)+1}',parent_link=link,kind='capsule',local_position=[0.,0.,0.],local_rpy=[0.,0.,0.],radius=.05,half_length=.05));self.refresh_list(len(self.model.caps)-1)
    def duplicate(self):
        if self.model.selection<0:return
        self.checkpoint();cap=deepcopy(self.model.caps[self.model.selection]);cap['name']+='_copy';self.model.caps.append(cap);self.refresh_list(len(self.model.caps)-1)
    def delete(self):
        if self.model.selection<0:return
        self.checkpoint();i=self.model.selection;self.model.caps.pop(i);self.refresh_list(i)
    def undo(self):
        if self.model.undo:self.model.caps=self.model.undo.pop();self.refresh_list(self.model.selection)
    def refit(self):
        if self.model.selection<0:return
        cap=self.model.caps[self.model.selection];points=self.model.vertices.get(cap['parent_link'])
        if points is not None:self.checkpoint();cap.update(fit(points));self.select(self.model.selection)
    def save(self):
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'保存 capsule 配置',str(self.config_path),'JSON (*.json)')
        if path:self.model.save(Path(path));self.config_path=Path(path);self.status.setText('已保存：'+path)
    def load(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'加载 capsule 配置',str(OUT),'JSON (*.json)')
        if not path:return
        try:
            data=json.loads(Path(path).read_text(encoding='utf-8'));caps=data['primitives']
            for c in caps:
                if c['kind']!='capsule' or c['parent_link'] not in self.model.kin or len(c['local_position'])!=3 or len(c['local_rpy'])!=3 or c['radius']<=0 or c['half_length']<0:raise ValueError('无效的 capsule 参数或 link')
            self.checkpoint();self.model.caps=caps;self.config_path=Path(path);self.refresh_list(0);self.status.setText('已加载：'+path)
        except Exception as exc:QtWidgets.QMessageBox.warning(self,'无法加载',str(exc))
    def show_all(self,v):self.canvas.show_all=v;self.canvas.update()
    def joint(self,i,value):
        if self.animation_running:self.stop_animation()
        self.model.q[i]=np.radians(value);self.canvas.update()
    def toggle_animation(self):
        if self.animation_running:self.stop_animation();return
        self.animation_center=self.model.q.copy();self.animation_started=time.monotonic();self.animation_running=True
        self.play_button.setText('暂停运动');self.animation_timer.start()
    def stop_animation(self):
        self.animation_timer.stop();self.animation_running=False;self.play_button.setText('播放运动')
    def animation_tick(self):
        t=time.monotonic()-self.animation_started
        amplitude=np.radians([18.,12.,15.,18.,15.,20.])
        frequencies=np.array([.38,.31,.27,.34,.29,.41])
        q=self.animation_center+amplitude*np.sin(frequencies*t)
        # Bounded joints from the supplied URDF; continuous joints are not clipped.
        q[1]=np.clip(q[1],.8203047484373349,5.462880558742252)
        q[2]=np.clip(q[2],.33161255787892263,5.951572749300664)
        self.model.q=q
        for spin,value in zip(self.joint_spins,q):
            block=QtCore.QSignalBlocker(spin);spin.setValue(float(np.degrees(value)));del block
        self.canvas.update()
    def reset_pose(self):
        self.stop_animation();self.model.q=self.initial_pose.copy()
        for spin,value in zip(self.joint_spins,self.model.q):
            block=QtCore.QSignalBlocker(spin);spin.setValue(float(np.degrees(value)));del block
        self.canvas.update()


def main():
    global URDF, MESH_ROOT
    parser=argparse.ArgumentParser();parser.add_argument('--generate-initial',action='store_true');parser.add_argument('--smoke-test',action='store_true');parser.add_argument('--config',type=Path);parser.add_argument('--urdf',type=Path,default=URDF);parser.add_argument('--mesh-root',type=Path,default=MESH_ROOT);args=parser.parse_args()
    URDF=args.urdf.resolve();MESH_ROOT=args.mesh_root.resolve()
    OUT.mkdir(parents=True,exist_ok=True);model=Model()
    if model.missing:print('Missing visual assets:',*model.missing,sep='\n',flush=True)
    candidates=list(OUT.glob('*.json'))
    config_path=args.config if args.config else (max(candidates,key=lambda p:p.stat().st_mtime) if candidates else CONFIG)
    if config_path.exists():
        data=json.loads(config_path.read_text(encoding='utf-8'));model.caps=data['primitives']
    elif args.config:raise FileNotFoundError(f'Capsule config not found: {config_path}')
    else:model.caps=model.initial_caps();model.save(CONFIG);config_path=CONFIG;print('Created',CONFIG,flush=True)
    if args.generate_initial:return
    app=QtWidgets.QApplication(sys.argv);font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():QtGui.QFontDatabase.addApplicationFont(str(font))
    window=Window(model,config_path);window.show();window.toggle_animation()
    if args.smoke_test:
        def finish():
            window.grab().save(str(OUT/'editor_smoke.png'));print('SMOKE caps',len(model.caps),'meshes',len(model.mesh),'missing',len(model.missing),flush=True);window.close();app.quit()
        QtCore.QTimer.singleShot(2500,finish)
    sys.exit(app.exec())


if __name__=='__main__':main()
