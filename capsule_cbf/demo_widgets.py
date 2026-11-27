from PySide6 import QtCore, QtGui, QtWidgets
import numpy as np

MAX_SPEEDS=np.asarray((.6283185307,.6283185307,.6283185307,.837758041,.837758041,.837758041))
SAFE=.05
CAPACITY=100
COLORS=['#137c9d','#db6448','#4a9766','#9b5e98','#b38c31','#617eaa']
CAPSULE_COLORS=['#c25550','#d88b35','#628e53','#31899b','#a767a0']

class SceneView(QtWidgets.QWidget):
    def __init__(self,sim):
        super().__init__();self.sim=sim;self.yaw=-.72;self.pitch=.72;self.scale=490.;self.last=None
        self.setMinimumSize(600,470);self.setMouseTracking(True)
    def project(self,p):
        p=np.asarray(p)-np.array([-.40,.025,.29]);cy,sy=np.cos(self.yaw),np.sin(self.yaw)
        x=cy*p[...,0]-sy*p[...,1];y=sy*p[...,0]+cy*p[...,1]
        v=np.cos(self.pitch)*p[...,2]-np.sin(self.pitch)*y
        return np.stack((self.width()*.49+self.scale*x,self.height()*.53-self.scale*v),axis=-1)
    def mousePressEvent(self,e):self.last=e.position()
    def mouseMoveEvent(self,e):
        if self.last is not None and e.buttons()&QtCore.Qt.MouseButton.LeftButton:
            diff=e.position()-self.last;self.yaw+=diff.x()*.008;self.pitch=float(np.clip(self.pitch+diff.y()*.008,.1,1.48));self.last=e.position();self.update()
    def mouseReleaseEvent(self,e):self.last=None
    def wheelEvent(self,e):self.scale=float(np.clip(self.scale*(1.12 if e.angleDelta().y()>0 else .89),220,1200));self.update()
    def paintEvent(self,e):
        painter=QtGui.QPainter(self);painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(),QtGui.QColor('#f4f7f7'))
        palette=['#b7c3c3','#d97960','#7297ac','#8ca462','#c4a358','#9678aa','#60a59a','#d6994f','#718c9b','#a49a85']
        points=self.project(self.sim.cloud)
        for label in range(len(palette)):
            painter.setPen(QtGui.QPen(QtGui.QColor(palette[label]),2.1))
            pts=points[self.sim.labels==label]
            painter.drawPoints([QtCore.QPointF(float(x),float(y)) for x,y in pts])
        with self.sim.lock:state=self.sim.state;message=self.sim.message
        if state:
            skel=self.project(state['skeleton']);painter.setPen(QtGui.QPen(QtGui.QColor('#354148'),6,QtCore.Qt.PenStyle.SolidLine,QtCore.Qt.PenCapStyle.RoundCap))
            for a,b in zip(skel[:-1],skel[1:]):painter.drawLine(QtCore.QPointF(*a),QtCore.QPointF(*b))
            for p in skel:
                painter.setBrush(QtGui.QColor('#182b30'));painter.drawEllipse(QtCore.QPointF(*p),5,5)
            cap=state['center'];axis=state['rotation'][:,2];ends=self.project(np.array([cap-axis*.1,cap+axis*.1]))
            painter.setPen(QtGui.QPen(QtGui.QColor('#e16f39'),max(8.,self.scale*.12),QtCore.Qt.PenStyle.SolidLine,QtCore.Qt.PenCapStyle.RoundCap))
            painter.drawLine(QtCore.QPointF(*ends[0]),QtCore.QPointF(*ends[1]))
            near=self.project(np.array([state['nearest'],state['pair']]))
            painter.setPen(QtGui.QPen(QtGui.QColor('#cb3a3a'),2));painter.drawLine(QtCore.QPointF(*near[0]),QtCore.QPointF(*near[1]))
            painter.setBrush(QtGui.QColor('#cb3a3a'));painter.drawEllipse(QtCore.QPointF(*near[0]),5,5)
        painter.setPen(QtGui.QColor('#415356'));painter.drawText(14,24,'仿真场景  |  仅 capsule 受保护')
        if not state:painter.drawText(14,48,message)


class VelocityView(QtWidgets.QWidget):
    def __init__(self,sim):super().__init__();self.sim=sim;self.setMinimumSize(340,400)
    def paintEvent(self,e):
        p=QtGui.QPainter(self);p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing);p.fillRect(self.rect(),QtGui.QColor('white'))
        with self.sim.lock:h=list(self.sim.history)
        if not h:return
        t=np.array([x[0] for x in h]);v=np.array([x[1] for x in h]);end=t[-1];start=max(0,end-12);mask=t>=start;t=t[mask];v=v[mask]
        left=51;right=self.width()-12;top=24;track=(self.height()-48)/6
        for i in range(6):
            y=top+track*(i+.5);p.setPen(QtGui.QPen(QtGui.QColor('#e4e9e9'),1));p.drawLine(QtCore.QPointF(left,y),QtCore.QPointF(right,y))
            p.setPen(QtGui.QColor('#425251'));p.drawText(9,int(y+4),f'J{i+1}')
            p.setPen(QtGui.QPen(QtGui.QColor(COLORS[i]),1.5));path=QtGui.QPainterPath()
            for j,(tv,val) in enumerate(zip(t,v[:,i])):
                x=left+(right-left)*(tv-start)/max(12.,end-start);yy=y-(track*.42)*np.clip(val/MAX_SPEEDS[i],-1,1)
                if j==0:path.moveTo(x,yy)
                else:path.lineTo(x,yy)
            p.drawPath(path);p.drawText(int(right-47),int(y-track*.25),f'{v[-1,i]:+.2f}')
        p.setPen(QtGui.QColor('#50605f'));p.drawText(left,self.height()-6,'最近 12 秒  |  rad/s')


class Window(QtWidgets.QMainWindow):
    def __init__(self,sim):
        super().__init__();self.sim=sim;self.pressed=set();self.setWindowTitle('Capsule CBF | 杂物场景仿真');self.resize(1300,820)
        root=QtWidgets.QWidget();self.setCentralWidget(root);outer=QtWidgets.QVBoxLayout(root)
        title=QtWidgets.QLabel('杂物场景 · Capsule Cartesian Jog');title.setStyleSheet('font-size: 20px; font-weight: 600; color: #1d3336;');outer.addWidget(title)
        content=QtWidgets.QHBoxLayout();outer.addLayout(content,1)
        self.scene=SceneView(sim);content.addWidget(self.scene,3)
        sidebar=QtWidgets.QVBoxLayout();content.addLayout(sidebar,2)
        row=QtWidgets.QHBoxLayout();row.addWidget(QtWidgets.QLabel('策略'))
        self.mode=QtWidgets.QComboBox();self.mode.addItems(['All Points JAX','Low-score cells','Naive (no CBF)']);self.mode.currentTextChanged.connect(self.change_mode);row.addWidget(self.mode,1);sidebar.addLayout(row)
        self.status=QtWidgets.QLabel('预热中');self.status.setWordWrap(True);sidebar.addWidget(self.status)
        sidebar.addWidget(QtWidgets.QLabel('六关节输出速度'));self.plot=VelocityView(sim);sidebar.addWidget(self.plot,1)
        controls=QtWidgets.QHBoxLayout();outer.addLayout(controls)
        for text,axis,sign in [('X −',0,-1),('X +',0,1),('Y −',1,-1),('Y +',1,1),('Z −',2,-1),('Z +',2,1)]:
            btn=QtWidgets.QPushButton(text);btn.setMinimumHeight(42);btn.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            btn.pressed.connect(lambda a=axis,s=sign:self.button_input(a,s,True));btn.released.connect(lambda a=axis,s=sign:self.button_input(a,s,False));controls.addWidget(btn)
        reset=QtWidgets.QPushButton('复位');reset.setMinimumHeight(42);reset.clicked.connect(self.reset);controls.addWidget(reset)
        self.setStyleSheet('QWidget { font-family: Segoe UI, Microsoft YaHei; font-size: 13px; } QPushButton { padding: 6px; } QComboBox { padding: 5px; }')
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.refresh);self.timer.start(80)
    def change_mode(self,name):
        with self.sim.lock:self.sim.mode=name
    def reset(self):
        self.pressed.clear()
        with self.sim.lock:self.sim.input[:]=0;self.sim.reset_requested=True
    def button_input(self,axis,sign,on):
        key=(axis,sign)
        if on:self.pressed.add(key)
        else:self.pressed.discard(key)
        self.sync_input()
    def sync_input(self):
        direction=np.zeros(3)
        for a,s in self.pressed:direction[a]+=s
        with self.sim.lock:self.sim.input=direction
    def keyPressEvent(self,e):
        mapping={QtCore.Qt.Key.Key_A:(0,-1),QtCore.Qt.Key.Key_D:(0,1),QtCore.Qt.Key.Key_S:(1,-1),QtCore.Qt.Key.Key_W:(1,1),QtCore.Qt.Key.Key_Q:(2,-1),QtCore.Qt.Key.Key_E:(2,1)}
        if not e.isAutoRepeat() and e.key() in mapping:self.pressed.add(mapping[e.key()]);self.sync_input()
        else:super().keyPressEvent(e)
    def keyReleaseEvent(self,e):
        mapping={QtCore.Qt.Key.Key_A:(0,-1),QtCore.Qt.Key.Key_D:(0,1),QtCore.Qt.Key.Key_S:(1,-1),QtCore.Qt.Key.Key_W:(1,1),QtCore.Qt.Key.Key_Q:(2,-1),QtCore.Qt.Key.Key_E:(2,1)}
        if not e.isAutoRepeat() and e.key() in mapping:self.pressed.discard(mapping[e.key()]);self.sync_input()
        else:super().keyReleaseEvent(e)
    def changeEvent(self,e):
        if e.type()==QtCore.QEvent.Type.ActivationChange and not self.isActiveWindow():self.pressed.clear();self.sync_input()
        super().changeEvent(e)
    def refresh(self):
        with self.sim.lock:state=self.sim.state;message=self.sim.message
        if state:
            self.status.setText(f"{message}  |  clearance {state['clear']*1000:.1f} mm  |  安全距离 {SAFE*1000:.0f} mm\n"
                f"约束 {state['info'].get('constraint_count',0)}  |  计算 {state['elapsed']:.1f} ms  |  {state['info'].get('status','')}")
        else:self.status.setText(message)
        self.scene.update();self.plot.update()
    def closeEvent(self,e):self.sim.running=False;super().closeEvent(e)


class FiveSceneView(SceneView):
    def paintEvent(self,event):
        painter=QtGui.QPainter(self);painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(),QtGui.QColor('#f4f7f7'))
        palette=['#b7c3c3','#d97960','#7297ac','#8ca462','#c4a358','#9678aa','#60a59a','#d6994f','#718c9b','#a49a85']
        points=self.project(self.sim.cloud)
        for label,color in enumerate(palette):
            painter.setPen(QtGui.QPen(QtGui.QColor(color),2.1));pts=points[self.sim.labels==label]
            painter.drawPoints([QtCore.QPointF(float(x),float(y)) for x,y in pts])
        with self.sim.lock:state=self.sim.state;message=self.sim.message
        if state:
            skel=self.project(state['skeleton']);painter.setPen(QtGui.QPen(QtGui.QColor('#354148'),5,QtCore.Qt.PenStyle.SolidLine,QtCore.Qt.PenCapStyle.RoundCap))
            for a,b in zip(skel[:-1],skel[1:]):painter.drawLine(QtCore.QPointF(*a),QtCore.QPointF(*b))
            for i,cap in enumerate(state['capsules']):
                axis=cap['rotation'][:,2];center=cap['center'];ends=self.project(np.array([center-axis*cap['half_segment'],center+axis*cap['half_segment']]))
                color=QtGui.QColor(CAPSULE_COLORS[i]);color.setAlpha(185)
                painter.setPen(QtGui.QPen(color,max(5.,self.scale*cap['radius']*2),QtCore.Qt.PenStyle.SolidLine,QtCore.Qt.PenCapStyle.RoundCap))
                painter.drawLine(QtCore.QPointF(*ends[0]),QtCore.QPointF(*ends[1]))
                # Highlight nearest pairs only near the safety boundary.
                if cap['clear']<.15:
                    pair=self.project(np.array([cap['nearest'],cap['pair']]))
                    painter.setPen(QtGui.QPen(QtGui.QColor(CAPSULE_COLORS[i]),2));painter.drawLine(QtCore.QPointF(*pair[0]),QtCore.QPointF(*pair[1]))
        painter.setPen(QtGui.QColor('#415356'));painter.drawText(14,24,'仿真场景  |  link2–link6 capsules')
        for i,color in enumerate(CAPSULE_COLORS):
            painter.setPen(QtCore.Qt.PenStyle.NoPen);painter.setBrush(QtGui.QColor(color));painter.drawEllipse(16+i*55,self.height()-22,9,9)
            painter.setPen(QtGui.QColor('#415356'));painter.drawText(29+i*55,self.height()-13,f'L{i+2}')
        if not state:painter.drawText(14,48,message)


class FiveWindow(Window):
    def __init__(self,sim):
        super().__init__(sim);self.setWindowTitle('Five-capsule CBF | 带墙杂物场景仿真')
        content=self.centralWidget().layout().itemAt(1).layout()
        old=self.scene;self.scene=FiveSceneView(sim);content.replaceWidget(old,self.scene);old.deleteLater()
        self.mode.clear();self.mode.addItem('Five-capsule low score')
    def refresh(self):
        with self.sim.lock:state=self.sim.state;message=self.sim.message
        if state:
            labels=['L2','L3','L4','L5','L6'];parts=[f'{label} {cap["clear"]*1000:.0f}' for label,cap in zip(labels,state['capsules'])]
            self.status.setText(f"{message}  |  clearance mm: {'  '.join(parts)}\n"
                f"约束 {state['info'].get('constraint_count',0)}/{CAPACITY}  |  计算 {state['elapsed']:.1f} ms  |  "
                f"全点最大残差 {state['max_raw_violation']:.4f} m/s  |  {state['info'].get('status','')}")
        else:self.status.setText(message)
        self.scene.update();self.plot.update()
