# LAUD-UIE 创新点演进与核心源码

> **历史代码与分析快照。** 本文引用的 2026-12-05 训练状态已过时；2.2 最终结果以 [完整实验报告](LAUD_UIE_2.2_FINAL_EXPERIMENT_REPORT_2026-12-09.md) 为准。源码摘录供定位，运行时请使用仓库中的实际源文件。

整理范围包括 `0.1` 的多视图蒸馏原型、逐图和反事实路由、轻量恢复过渡方案、`1.0` 主干融合，以及 `2.2` 当前方案。本文摘录指定 Git 版本中的真实 Python 源码。代码块保留原有函数体，省略不相关的文件内容。完整实验序号、各组数据和历史状态见[实验版本与结果总览](../LAUD-UIE_实验版本与结果总览.md)。

**当前需要区分两个对象。** `2.2` 的研究设计由 ASPR、COC、PICD 三个候选机制组成。正在推进的五域正式对照选择的是 **M0 与 AFF**：AFF 使用局部仿射头，M0 使用自由残差头，两者都采用双视图训练，均未启用 ASPR 软投影、COC 或 PICD。本次不重新查询服务器，正式训练状态沿用 2026-12-05 10:32（北京时间）已确认的快照。

| 阶段 | 要解决的问题 | 实现方式 | 已有证据 |
| --- | --- | --- | --- |
| `0.1` 固定视图与学习效用 | 同一教师的哪些信号适合学生？ | 拆成色度、低频亮度、亮度梯度；比较无 KD、单视图、等权和动态路由 | 单种子 LSUI 上 E2 的 PSNR 比同宽 E0 高 0.09417 dB，但有 45.56% 图下降，均值低于三个 E1。E3–E5 未见真实效果证据。旧划分后来检出精确重复。 |
| RG 与 CF | 是否能识别真正有益的监督？ | 从头梯度余弦和尺度校准，推进到带原 Adam 状态的反事实更新，再做风险校准与探测 | 有工程验证；现有记录没有可归因的完整真实结果。 |
| 轻量选择性恢复 | 如何在校色时少破坏结构，同时降低部署成本？ | 半分辨率属性门控、颗粒配对监督、2×2 无损重排与中心化残差 | 轻量模型有速度收益，旧质量验收 0/10；宽 40 中心化短跑较同预算自由残差高 0.5711 dB，未迁移成强主干的稳定收益。 |
| `1.0` 主干融合 | 能否在更强骨干上同时改善全局颜色、局部结构和教师监督？ | 原 MambaCue 特征主干＋全局/空间头，训练期加亮度顺序与分量效用蒸馏 | 标准 LSUI 五组满 100 轮后，Free 的末轮 PSNR、SSIM 最高。 |
| `2.2` | 能否用局部软分解区分光度与细节，并跨外观保持对应关系？ | 局部仿射场＋ASPR；COC 监督仿射算子；PICD 蒸馏局部匹配 | 六组 LSUI 消融均满 300 轮。A 与 AFF 各有得失，默认 B/C 未提供联合提升，五域选择 AFF 对 M0。 |

## 1. 当前 `2.2` 的三个候选贡献

### A · 自适应软光度子空间恢复（ASPR）

同一个 Mamba 主干输出全分辨率特征。`PhotometricHead` 预测空间变化的 3×3 颜色矩阵、局部偏置和自由残差。M0 使用恒等矩阵与全局偏置，AFF 学习局部矩阵和偏置，A 在 AFF 上增加软投影。

在每个 16×16 窗口以输入 RGB 和常量构建基底。代码在 FP32 中对 4×4 Gram 矩阵做特征分解，用相对阈值 `1e-5` 截断小特征值。输入基底停止梯度。设普通残差为 `R`，投影为 `PₓR`，实际用 `R − γαPₓR`；`α` 每窗一个，初值 0.05，`γ` 从第 20 至 50 轮线性增至 1。只有全量扣除且投影精确时，保留的残差才对该局部子空间严格正交。**A 对 AFF** 才隔离软投影的作用。

源码 [`model_v22.py`](../laud_v22/model_v22.py) · `2.2` · L13–17, L20–22, L25–48, L51–52。

```python
def tiles(x: Tensor, k: int) -> Tensor:
    b,c,h,w=x.shape
    if h%k or w%k:
        raise ValueError('Height and width must be divisible by projection tile')
    return x.reshape(b,c,h//k,k,w//k,k).permute(0,2,4,3,5,1).reshape(-1,k*k,c)


def untile(x: Tensor, shape: tuple, k: int) -> Tensor:
    b,c,h,w=shape
    return x.reshape(b,h//k,w//k,k,k,c).permute(0,5,1,3,2,4).reshape(shape)


def local_project(image: Tensor, residual: Tensor, tile: int=16,
                  rtol: float=1e-5) -> tuple[Tensor, Tensor]:
    """P_X R via 4x4 Gram pseudoinverses; never forms an N-by-N projector.
    Basis is detached. Backprop is linear in residual; eigensolver is not in
    the autograd graph. Finite precision uses a rank cutoff, not exact algebra.
    """
    if image.shape != residual.shape or image.shape[1]!=3:
        raise ValueError('Expected matching RGB tensors')
    with torch.autocast(device_type=image.device.type, enabled=False):
        with torch.no_grad():
            x=tiles(image.detach().float(),tile)
            centered=x-x.mean(1,keepdim=True)
            scale=centered.square().mean(1,keepdim=True).sqrt().clamp_min(1e-4)
            phi=torch.cat((centered/scale,torch.ones_like(x[:,:,:1])),dim=2)
            n=phi.shape[1]
            gram=phi.transpose(1,2)@phi/n
            eig,vec=torch.linalg.eigh(gram)
            keep=eig>rtol*eig.amax(-1,keepdim=True).clamp_min(1e-8)
            inv=torch.where(keep,eig.clamp_min(1e-8).reciprocal(),torch.zeros_like(eig))
            inverse=(vec*inv[:,None,:])@vec.transpose(1,2)
        r=tiles(residual.float(),tile)
        coef=inverse@(phi.transpose(1,2)@r/n)
        projection=untile(phi@coef,residual.shape,tile)
        return projection,keep.sum(-1).float().mean()


def matvec(a:Tensor,x:Tensor)->Tensor:
    return torch.einsum('bijhw,bjhw->bihw',a.float(),x.float())
```

源码 [`model_v22.py`](../laud_v22/model_v22.py) · `2.2` · L106–138。

```python
def forward(self,x:Tensor,features:Tensor)->dict:
    with torch.autocast(device_type=x.device.type,enabled=False):
        x,f=x.float(),features.float();b,_,h,w=x.shape
        cfg=self.cfg
        eye=torch.eye(3,device=x.device).view(1,3,3,1,1)
        a=eye.expand(b,3,3,h,w)
        bias=self.scene(f).expand(b,3,h,w)
        raw_residual=self.spatial(f)
        tv=raw_residual.sum()*0
        if self.field is not None:
            size=(math.ceil(h/cfg.field_stride),math.ceil(w/cfg.field_stride))
            low=self.field(F.adaptive_avg_pool2d(f,size))
            z=F.interpolate(low,(h,w),mode='bilinear',align_corners=False)
            d=torch.exp(0.9*z[:,:3].tanh());off=0.1*z[:,3:9].tanh()
            a=torch.stack((torch.stack((d[:,0],off[:,0],off[:,1]),1),
                torch.stack((off[:,2],d[:,1],off[:,3]),1),
                torch.stack((off[:,4],off[:,5],d[:,2]),1)),1)
            bias=bias+0.25*z[:,9:12].tanh();tv=total_variation(low)
        alpha=x.new_zeros((b,1,h,w));rank=x.new_zeros(())
        projection=torch.zeros_like(raw_residual)
        if self.gate is not None:
            if h%cfg.tile or w%cfg.tile:
                raise ValueError('Image size must be divisible by local tile')
            logits=self.gate(F.avg_pool2d(f,cfg.tile,cfg.tile))
            local_alpha=logits.sigmoid() if cfg.fixed_alpha<0 else torch.full_like(logits,cfg.fixed_alpha)
            alpha=local_alpha.repeat_interleave(cfg.tile,-2).repeat_interleave(cfg.tile,-1)
            projection,rank=local_project(x,raw_residual,cfg.tile,cfg.projection_rtol)
        residual=raw_residual-self.gate_scale*alpha*projection
        photo=matvec(a,x)+bias
        raw=photo+residual
        return {'image':raw.clamp(0,1),'raw':raw,'photo':photo,'A':a,'b':bias,
                'r':residual,'r_raw':raw_residual,'projection':projection,
                'alpha':alpha,'rank':rank,'field_tv':tv}
```

### B · 跨水体算子复合一致性（COC）

训练中用逐图逐通道的合成仿射变换 `x′ = a_D ⊙ x + b_D` 构造第二视图，再随机旋转或翻转并对齐回来。所有组都使用这两张视图做配对恢复，所以 **AB 对 A** 衡量新增算子约束。约束是 `A′diag(a_D) ≈ A`、`A′b_D + b′ ≈ b` 和 `r′ ≈ r`，原图视图作为停止梯度的参照。右乘缩放的是输入通道列。扰动是 RGB 编码空间的可控增强，不能据此声称恢复了真实水体的物理参数。COC 只参加训练。

源码 [`losses_v22.py`](../laud_v22/losses_v22.py) · `2.2` · L10–11, L66–71, L74–82, L85–96, L99–105。

```python
def robust(z:Tensor)->Tensor:
    return torch.sqrt(z.float().square()+1e-6)-0.001


@dataclass
class Medium:
    a:Tensor
    b:Tensor
    def apply(self,x:Tensor)->Tensor:return self.a*x.float()+self.b
    def after(self,first:'Medium')->'Medium':return Medium(self.a*first.a,self.a*first.b+self.b)


@torch.no_grad()
def sample_medium(x:Tensor,severity:float=1.0)->Medium:
    """Per-image/channel affine perturbation. No clipping/noise/blur.
    Global coefficients preserve each local affine column space in exact math.
    """
    if not 0<=severity<=1.5:raise ValueError('Invalid severity')
    b=x.shape[0];beta=severity*(0.02+0.38*torch.rand(b,3,1,1,device=x.device))
    a=torch.exp(-beta);background=0.1+0.75*torch.rand(b,3,1,1,device=x.device)
    return Medium(a,(1-a)*background)


@dataclass(frozen=True)
class D4:
    turns:int=0
    flip:bool=False
    @staticmethod
    def sample()->'D4':return D4(int(torch.randint(4,()).item()),bool(torch.randint(2,()).item()))
    def apply(self,x:Tensor)->Tensor:
        y=torch.rot90(x,self.turns,(-2,-1));return y.flip(-1).contiguous() if self.flip else y.contiguous()
    def inverse(self,x:Tensor)->Tensor:
        y=x.flip(-1) if self.flip else x;return torch.rot90(y,-self.turns,(-2,-1)).contiguous()
    def inverse_aux(self,out:dict)->dict:
        return {k:self.inverse(v) if v.ndim>=4 else v for k,v in out.items()}


def composition_loss(anchor:dict,changed:dict,medium:Medium)->Tensor:
    # Right multiplication scales INPUT columns, not output rows.
    a_composed=changed['A']*medium.a[:,None]
    b_composed=matvec(changed['A'],medium.b.expand_as(changed['b']))+changed['b']
    return (robust(a_composed-anchor['A'].detach()).mean()+
            0.5*robust(b_composed-anchor['b'].detach()).mean()+
            0.1*robust(changed['r']-anchor['r'].detach()).mean())
```

### C · 光度隔离的对应关系蒸馏（PICD）

从配对 GT 用固定双尺度灰度 patch 描述子构造匹配分布。每图采 128 个锚点，每个锚点与正确位置、两圈各 8 个偏移位置比较。两个增强视图做双向匹配，以 KL 与正负样本间隔约束学生。纹理、GT 匹配间隔和可见性决定权重。这里的“教师”是 **GT 派生的匹配分布**，无需独立的预训练增强教师。

`geometry_image` 只切断几何损失从 `photo` 到光度分支的直接梯度。共享骨干仍可经残差和门控间接更新。`AC−A` 和 `ABC−AB` 分别观察 C 的边际作用。`ABC-fullgrad` 可以隔离这条梯度设计，`A-output` 可以对照普通输出一致性，两者均有代码入口，当前归档未见正式结果。

源码 [`losses_v22.py`](../laud_v22/losses_v22.py) · `2.2` · L14–16, L108–109, L112–120, L123–158。

```python
def weighted_mean(z:Tensor,w:Tensor)->Tensor:
    w=torch.broadcast_to(w.detach().float(),z.shape)
    return (z.float()*w).sum()/w.sum().clamp_min(1.0)


def geometry_image(out:dict,isolate:bool=True)->Tensor:
    return (out['photo'].detach()+out['r']).clamp(0,1) if isolate else out['image']


def descriptor(x:Tensor)->tuple[Tensor,Tensor]:
    gray=(x.float()*x.new_tensor([0.299,0.587,0.114])[None,:,None,None]).sum(1,keepdim=True)
    all_features=[]
    for image in (gray,F.avg_pool2d(gray,3,1,1)):
        p=F.unfold(image,5,padding=2);p=p-p.mean(1,keepdim=True)
        all_features.append(F.normalize(p,dim=1,eps=1e-6))
    features=F.normalize(torch.cat(all_features,1),dim=1,eps=1e-6)
    var=(F.avg_pool2d(gray.square(),5,1,2)-F.avg_pool2d(gray,5,1,2).square()).clamp_min(0)
    return features,var.sqrt()


def correspondence_loss(s0:Tensor,s1:Tensor,target:Tensor,visibility:Tensor,
                        anchors:int=128,temperature:float=0.1)->tuple[Tensor,dict]:
    """s1 is ALREADY geometrically aligned to s0. All teacher evidence detached."""
    if s0.shape!=s1.shape or s0.shape!=target.shape:raise ValueError('Unaligned tensors')
    b,_,h,w=s0.shape
    factor=min(1.0,128/max(h,w));size=(round(h*factor),round(w*factor))
    if min(size)<=20:raise ValueError('Descriptor size must exceed 20')
    resize=lambda z:F.interpolate(z.float(),size,mode='bilinear',align_corners=False,antialias=True)
    s0,s1,target=resize(s0),resize(s1),resize(target.detach())
    h,w=size;vis=resize(visibility.detach().expand(b,1,*visibility.shape[-2:])).flatten(1)
    d0,_=descriptor(s0);d1,_=descriptor(s1)
    with torch.no_grad():
        dt,texture=descriptor(target)
        rings=[(dy,dx) for dy in (-1,0,1) for dx in (-1,0,1) if dy or dx]
        offsets=torch.tensor([(0,0)]+[(dy*r,dx*r) for r in (4,8) for dy,dx in rings],device=s0.device)
        yy=torch.randint(10,h-10,(b,anchors),device=s0.device)
        xx=torch.randint(10,w-10,(b,anchors),device=s0.device)
        centers=yy*w+xx
        candidates=(yy[...,None]+offsets[:,0])*w+xx[...,None]+offsets[:,1]
    def gather(d,ids):
        return d.gather(2,ids.reshape(b,1,-1).expand(-1,d.shape[1],-1)).reshape(b,d.shape[1],*ids.shape[1:])
    with torch.no_grad():
        sim=(gather(dt,centers)[...,None]*gather(dt,candidates)).sum(1)
        teacher_prob=(sim/temperature).softmax(-1)
        margin_t=(sim[...,0]-sim[...,1:].amax(-1)).clamp_min(0)
        tex=texture.flatten(1).gather(1,centers)
        v=vis.gather(1,candidates.flatten(1)).reshape_as(candidates).amin(-1)
        weights=((tex-0.005)/0.025).clamp(0,1)*(margin_t/0.15).clamp(0,1)*v
    def directed(a,c):
        cosine=(gather(a,centers)[...,None]*gather(c,candidates)).sum(1)
        logp=(cosine/temperature).log_softmax(-1)
        kl=(teacher_prob*(teacher_prob.clamp_min(1e-8).log()-logp)).sum(-1)
        margin=cosine[...,0]-cosine[...,1:].amax(-1)
        return weighted_mean(kl+0.5*F.relu(0.8*margin_t-margin),weights)
    return 0.5*(directed(d0,d1)+directed(d1,d0)),{
        'geo_support':(weights>0).float().mean().detach()}
```

### 2.2 的训练接线与结果

训练以恢复损失为主，两视图等权。基础恢复项是 Charbonnier、0.2 SSIM 损失和 0.02 Lab 损失，另加仿射场平滑与越界惩罚。B、C 默认权重分别为 0.03、0.01。PICD 的锚点采样放在独立 RNG 作用域，避免 C 组消耗随机数而改变下一批共享的外观和几何增强。FP32 的 EMA 验证按 PSNR 容差和固定联合分数选一个 checkpoint，各指标共享该权重。

源码 [`train_v22.py`](../laud_v22/train_v22.py) · `2.2` · L14–17。

```python
ARMS={'M0':('free',False,False),'AFF':('affine',False,False),
      'A':('soft',False,False),'AB':('soft',True,False),
      'AC':('soft',False,True),'ABC':('soft',True,True),
      'A-output':('soft',False,False),'ABC-fullgrad':('soft',True,True)}
```

源码 [`losses_v22.py`](../laud_v22/losses_v22.py) · `2.2` · L161–179, L182–184, L187–216。

```python
@dataclass
class LossConfig:
    use_composition:bool=True
    use_geometry:bool=True
    output_consistency:bool=False
    isolate_photo:bool=True
    composition_weight:float=0.03
    geometry_weight:float=0.01
    output_weight:float=0.03
    lab_weight:float=0.02
    mse_weight:float=0.0
    lpips_weight:float=0.0
    tv_weight:float=0.001
    range_weight:float=0.01
    aux_start_epoch:int=20
    aux_ramp_epochs:int=30
    lpips_start_epoch:int=100
    severity:float=1.0
    anchors:int=128


def forward_aux(model,x,amp):
    with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=amp and x.is_cuda):
        return model(x,aux=True)


def training_loss(model,x,y,epoch,cfg:LossConfig,reference:ReferenceLoss,amp:bool=True):
    f=max(0.0,min(1.0,(epoch-cfg.aux_start_epoch)/max(1,cfg.aux_ramp_epochs)))
    model.set_gate_scale(f)
    # Every arm gets exactly the same two-view augmentation and supervision.
    medium=sample_medium(x,cfg.severity);transform=D4.sample()
    o0=forward_aux(model,x,amp)
    o1=transform.inverse_aux(forward_aux(model,transform.apply(medium.apply(x)),amp))
    lp=float(epoch>=cfg.lpips_start_epoch)
    rec=0.5*(reference(o0['image'],y,lp)+reference(o1['image'],y,lp))
    tv=0.5*(o0['field_tv']+o1['field_tv'])
    rang=lambda out:(F.relu(-out['raw'])+F.relu(out['raw']-1)).mean()
    loss=rec+cfg.tv_weight*tv+0.5*cfg.range_weight*(rang(o0)+rang(o1))
    stats={'rec':rec.detach(),'alpha_mean':o0['alpha'].mean().detach(),
           'rank':o0['rank'].detach(),'aux_scale':x.new_tensor(f)}
    if cfg.use_composition and f:
        if model.cfg.mode=='free':raise ValueError('COC requires an affine/soft head')
        op=composition_loss(o0,o1,medium);loss=loss+f*cfg.composition_weight*op;stats['coc']=op.detach()
    if cfg.output_consistency and f:
        oc=robust(o1['image']-o0['image'].detach()).mean()
        loss=loss+f*cfg.output_weight*oc;stats['output_consistency']=oc.detach()
    if cfg.use_geometry and f:
        visibility=medium.a.amin(1,keepdim=True).square().expand(-1,1,*x.shape[-2:])
        # Auxiliary anchor draws must not shift the next batch's shared medium
        # or D4 augmentation stream when comparing C-enabled and C-free arms.
        devices=[x.device.index] if x.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            geo,detail=correspondence_loss(geometry_image(o0,cfg.isolate_photo),
                geometry_image(o1,cfg.isolate_photo),y,visibility,cfg.anchors)
        loss=loss+f*cfg.geometry_weight*geo;stats['picd']=geo.detach();stats.update(detail)
    stats['loss']=loss.detach();return loss,stats
```

源码 [`metrics_v22.py`](../laud_v22/metrics_v22.py) · `2.2` · L83–86, L89–94。

```python
def balanced_score(values:dict)->float:
    """Fixed validation-only utility; additive reference constants cancel."""
    return (values['PSNR']+50*values['SSIM']-12.5*values['LPIPS']
            -0.15*values['E00']+5*values['UCIQE'])


def select_epoch(history:list,psnr_tolerance:float=0.15)->dict:
    if not history:raise ValueError('No validation candidates')
    best=max(row['val']['PSNR'] for row in history)
    feasible=[row for row in history if row['val']['PSNR']>=best-psnr_tolerance]
    # Single checkpoint for ALL metrics and its designated NR test datasets.
    return max(feasible,key=lambda r:(balanced_score(r['val']),r['val']['PSNR'],-r['epoch']))
```

以下是同一 128 图 LSUI **验证集**的选定权重结果。每组已完成 300 轮，训练集 2,711 对，种子 42。

| 方法 | 选定轮次 | PSNR ↑ dB | SSIM ↑ | LPIPS ↓ | ΔE00 ↓ | UCIQE ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 | 300 | 30.0786 | 0.93598 | 0.12379 | 4.7932 | 0.37349 |
| AFF | 295 | 29.9928 | 0.93715 | 0.12179 | 4.6673 | 0.37312 |
| A | 240 | 30.0237 | 0.93646 | 0.12296 | 4.8016 | 0.37379 |
| AB | 255 | 29.6900 | 0.93407 | 0.12735 | 4.9933 | 0.37511 |
| AC | 205 | 29.9630 | 0.93580 | 0.12529 | 4.8193 | 0.37335 |
| ABC | 265 | 29.4540 | 0.93167 | 0.13249 | 5.2073 | 0.37540 |

A 相对 AFF 的 PSNR 只高 0.031 dB，SSIM、LPIPS、ΔE00 较弱。默认 B 在 `AB−A` 中只提高 UCIQE，默认 C 在 `AC−A` 中五项均下降。ABC 的 UCIQE 最高，但 PSNR 比 M0 低约 0.625 dB。AFF 的预设联合分数 **76.4934** 略高于 M0 的 **76.4789**，足以按既定规则选择后续候选，尚未形成跨数据集的收益证据。五域入口见 [`run_formal.sh`](../laud_v22/run_formal.sh)。

## 2. `1.0` 的三个前身机制

`1.0` 把轻量学生替换为指定 MambaCue 的四级四方向 Mamba 编码器与三级解码器，并用 UIEB EMA 主干初始化。输出部分仍是新项目的恢复头。`2.2` 继承这一特征骨干，改用局部仿射与软光度投影。`2.2` 当前的 300 轮消融和五域训练使用随机初始化；这一点也与 1.0 的预训练协议不同。

1. **整图偏移＋零均值空间修正。** 场景支路池化后输出每图三个 RGB 常量，空间支路输出逐像素残差。Centered 在截断前扣除空间均值，Free 保留自由残差。另有 64 张训练图的等初始预测对照，以岭回归拟合头部后分别微调。2.2 的 ASPR 将全局常量方向变成输入相关的局部子空间，并用软门控控制扣除量。
2. **共识亮度顺序。** 只在输入与 GT 同号且两者对比度都足够的像素对上，加 1、2、4 像素距离的顺序下界。另设普通多尺度梯度 L1 对照。它保护有共识的局部次序。2.2 的 PICD 改为跨外观匹配分布和间隔，监督对象不同。
3. **效用加权的分量蒸馏。** 按 RGB 通道的全局均值与零均值场拆分学生、同划分冻结 Free 教师和参考。将学生分量在输出空间向教师移动 1/4 步，按相对参考 MSE 的正下降量给权。两个分量均无正收益时停止 KD。它与旧 CF 的虚拟 Adam 参数更新不同，在 2.2 正式训练中也未沿用。

源码 [`backbone_fusion.py`](../luad_uie/models/backbone_fusion.py) · `1.0` · L5–24, L27–35。

```python
class SceneHead(nn.Module):
    def __init__(self, channels=32, centered=True):
        super().__init__()
        self.centered = centered
        self.spatial = nn.Conv2d(channels, 3, 1, bias=False)
        self.scene = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, 8, 1),
                                   nn.SiLU(), nn.Conv2d(8, 3, 1))
        for layer in (self.spatial, self.scene[-1]):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.scene[-1].bias)

    def components(self, features):
        field = self.spatial(features)
        if self.centered:
            field = field - field.mean(dim=(-2, -1), keepdim=True)
        return self.scene(features), field

    def forward(self, image, features):
        offset, field = self.components(features)
        return (image + offset + field).clamp(0, 1)


class BackboneFusion(nn.Module):
    def __init__(self, centered=True):
        super().__init__()
        from .mambacue_backbone import MambaCueBackbone
        self.backbone = MambaCueBackbone(use_checkpoint=True)
        self.head = SceneHead(centered=centered)

    def forward(self, image):
        return self.head(image, self.backbone(image))
```

源码 [`ordinal_structure.py`](../luad_uie/losses/ordinal_structure.py) · `1.0` · L7–9, L12–19, L22–28, L31–37。

```python
OFFSETS = (1, 2, 4)
MIN_CONTRAST = .02
MARGIN_FRACTION = .5


def differences(image):
    """Signed endpoint differences at three separations in each spatial direction."""
    y = luminance(image)
    for stride in OFFSETS:
        if stride < y.shape[-1]:
            yield y[..., stride:] - y[..., :-stride]
        if stride < y.shape[-2]:
            yield y[..., stride:, :] - y[..., :-stride, :]


def consensus_terms(prediction, image, reference):
    """Positive margins supported by two aligned views of the same scene."""
    for actual, observed, target in zip(differences(prediction), differences(image), differences(reference)):
        contrast = observed.abs().minimum(target.abs())
        supported = (contrast >= MIN_CONTRAST) & (observed.sign() == target.sign())
        directed = actual * target.sign()
        yield F.relu(MARGIN_FRACTION * contrast - directed), supported


def ordinal_structure(prediction, image, reference):
    loss = prediction.new_zeros(())
    support = prediction.new_zeros(())
    for violation, mask in consensus_terms(prediction, image.detach(), reference.detach()):
        loss = loss + (violation * mask).sum()
        support = support + mask.sum()
    return loss / support.clamp_min(1)
```

源码 [`component_distillation.py`](../luad_uie/losses/component_distillation.py) · `1.0` · L5–7, L10–27。

```python
def components(image):
    offset = image.mean(dim=(-2, -1), keepdim=True)
    return offset, image - offset


def component_distillation(prediction, taught, reference, gated):
    """Use a quarter step toward each teacher component to estimate its value."""
    losses, weights = [], []
    for student, teacher, target in zip(components(prediction), components(taught.detach()),
                                        components(reference.detach())):
        difference = teacher - student
        losses.append(difference.abs().flatten(1).mean(1))
        with torch.no_grad():
            error = student - target
            before = error.square().flatten(1).mean(1)
            after = (error + .25 * difference).square().flatten(1).mean(1)
            weights.append(((before - after) / before.clamp_min(1e-8)).clamp(0, 1))
    utility = torch.stack(weights, dim=1)
    active = utility if gated else torch.ones_like(utility)
    # Keep the total KD coefficient fixed when any component is useful.
    total = active.sum(1, keepdim=True)
    active = active / total.clamp_min(1e-12)
    return (active * torch.stack(losses, dim=1)).sum(1).mean(), active
```

标准 LSUI 五组满 100 轮后的末轮验证 PSNR / SSIM 依次是 Free **27.0878 / 0.92098**、Centered **26.7356 / 0.91743**、Ordinal **26.7219 / 0.91734**、Fixed KD **26.7891 / 0.91798**、Utility KD **26.7231 / 0.91737**。标准五组没有支持硬中心化或效用 KD 的联合领先。四方向合批、BF16 部署和恢复 checkpoint 属于工程贡献，其同权重计时与恢复误差另有记录。详见[版本结果](../README.1.0.md)、[机制证据](FUSION_CONTRIBUTION_EVIDENCE.md)与[效率档案](FUSION_EFFICIENCY_PROTOCOL.md)。

## 3. `0.1` 原型：从固定蒸馏到学习效用

教师和学生均为两级 U-Net，宽度分别为 48 和 24。E0 无 KD，E1 只选一个视图，E2 三视图等权，E3 用图像统计给权。E4 用独立训练内参考图的恢复梯度与候选图的 KD 梯度做头参数余弦监督，再用轻量 MLP 预测每图三项权重。虚拟 SGD 是 `functional_call` 下的头部探针。E5 在正权裁剪前减阈值 0.05，可能拒绝全部蒸馏。推理只保留学生。固定视图的实测结果见 [0.1 README](../README.0.1.md)。

源码 [`knowledge_views.py`](../luad_uie/models/knowledge_views.py) · `0.1` · L6–7, L10–18, L21–39, L42–51。

```python
def luminance(x):
    return (x * x.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]).sum(1, keepdim=True)


def lab_chroma(x):
    """Differentiable sRGB -> D65 CIE Lab a/b, divided by 128."""
    rgb = torch.where(x > 0.04045, ((x+0.055)/1.055).clamp_min(1e-8).pow(2.4), x/12.92)
    matrix = x.new_tensor([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
    xyz = torch.einsum('ij,bjhw->bihw', matrix, rgb)
    xyz = xyz / x.new_tensor([.95047, 1., 1.08883])[None, :, None, None]
    delta = 6/29
    f = torch.where(xyz > delta**3, xyz.clamp_min(1e-8).pow(1/3), xyz/(3*delta**2)+4/29)
    return torch.stack([500*(f[:, 0]-f[:, 1]), 200*(f[:, 1]-f[:, 2])], 1)/128


class KnowledgeView(nn.Module):
    def __init__(self, name):
        super().__init__()
        if name not in ('color', 'illumination', 'detail'):
            raise ValueError(name)
        self.name = name

    def forward(self, student, teacher):
        teacher = teacher.detach()
        if self.name == 'color':
            return (lab_chroma(student)-lab_chroma(teacher)).abs().mean((1, 2, 3))
        s, t = luminance(student), luminance(teacher)
        if self.name == 'illumination':
            s = F.avg_pool2d(s, 9, 1, 4, count_include_pad=False)
            t = F.avg_pool2d(t, 9, 1, 4, count_include_pad=False)
            return (s-t).abs().mean((1, 2, 3))
        dx = ((s[..., 1:]-s[..., :-1])-(t[..., 1:]-t[..., :-1])).abs().mean((1, 2, 3))
        dy = ((s[..., 1:, :]-s[..., :-1, :])-(t[..., 1:, :]-t[..., :-1, :])).abs().mean((1, 2, 3))
        return (dx+dy)/2


class KnowledgeViews(nn.Module):
    names = ('color', 'illumination', 'detail')

    def __init__(self):
        super().__init__()
        self.views = nn.ModuleList([KnowledgeView(n) for n in self.names])

    def forward(self, student, teacher):
        """Return [B, 3] so weights and losses remain sample-specific."""
        return torch.stack([view(student, teacher) for view in self.views], 1)
```

源码 [`engine.py`](../luad_uie/trainers/engine.py) · `0.1` · L20–38。

```python
def strategy_weights(experiment, x, utility=None, controller=None, view=None):
    weights = x.new_zeros(x.shape[0], 3)
    if experiment == 'E0':
        return weights
    if experiment == 'E1':
        weights[:, KnowledgeViews.names.index(view)] = 1
        return weights
    if experiment == 'E2':
        return weights.fill_(1/3)
    if experiment == 'E3':
        stats = image_statistics(x)
        # Explicit heuristic baseline, not a calibrated physical degradation model.
        need = torch.stack([stats[:, :3].std(1, unbiased=False),
                            (stats[:, 6]-.5).abs(),
                            1-(stats[:, 8]+stats[:, 9]).clamp(0, 1)], 1)
        return need / need.sum(1, keepdim=True).clamp_min(1e-12)
    if experiment in ('E4', 'E5'):
        return controller.weights(utility)
    raise ValueError(experiment)
```

源码 [`utility.py`](../luad_uie/trainers/utility.py) · `0.1` · L9–45。

```python
def estimate_utility(student, x, teacher_output, eval_x, eval_target, views, reconstruction, eta=1e-3, virtual=False):
    """Per-candidate labels on disjoint TRAIN-INTERNAL eval data.

    Head-only dot products approximate a head-only SGD step. No optimizer or
    parameter mutations; cloned buffers also protect replacement backbones.
    """
    was_training = student.training
    student.eval()
    try:
        parameters = student.utility_parameters()
        selected = tuple(parameters.values())
        rec = reconstruction(student(eval_x), eval_target)
        gr = _flatten(torch.autograd.grad(rec, selected)).detach()
        losses = views(student(x), teacher_output).mean(0)
        dots, cosines, norms, gains = [], [], [], []
        for k in range(3):
            grads = torch.autograd.grad(losses[k], selected, retain_graph=k < 2)
            gk = _flatten(grads).detach()
            dot = torch.dot(gr, gk)
            dots.append(dot)
            norms.append(gk.norm())
            cosines.append(dot/(gr.norm()*gk.norm()).clamp_min(1e-12))
            if virtual:
                params = {name: p.detach().clone() for name, p in student.named_parameters()}
                for (name, _), grad in zip(parameters.items(), grads):
                    params[name] -= eta*grad.detach()
                buffers = {name: b.detach().clone() for name, b in student.named_buffers()}
                with torch.no_grad():
                    changed = functional_call(student, (params, buffers), (eval_x,))
                    gains.append(rec.detach()-reconstruction(changed, eval_target))
        result = {'dot': torch.stack(dots), 'cosine': torch.stack(cosines),
                  'kd_grad_norm': torch.stack(norms), 'rec_grad_norm': gr.norm()}
        if virtual:
            result['virtual_gain'] = torch.stack(gains)
        return {k: v.detach() for k, v in result.items()}
    finally:
        student.train(was_training)
```

源码 [`utility_controller.py`](../luad_uie/models/utility_controller.py) · `0.1` · L5–16。

```python
class Controller(nn.Module):
    def __init__(self, student_dim, hidden=64, threshold=0.):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(20+student_dim, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        self.threshold = threshold

    def forward(self, degradation_state, student_state):
        return self.network(torch.cat([degradation_state.detach(), student_state.detach()], 1))

    def weights(self, utility):
        positive = (utility.detach()-self.threshold).clamp_min(0)
        return positive / positive.sum(1, keepdim=True).clamp_min(1e-12)
```

## 4. 逐图路由与反事实效用

**RG-full／RG-scale／RG-learned。** 用同图恢复梯度校正三类 KD 方向，用梯度范数 EMA 校正尺度。`RG-scale` 只保留尺度项。`RG-learned` 稀疏探测头梯度，其余步预测余弦，首 856 步预热。RG 依赖 `1×1 + sigmoid` 的 RGB 头，测的是代理量，不能用来证明未见图像的真实收益。工程链路已通，归档未给齐三个真实 100 轮终值。

源码 [`gradient_router.py`](../luad_uie/models/gradient_router.py) · `087e0f8` · L6–50。

```python
class HeadGradientRouter(nn.Module):
    def __init__(self, alignment=True, decay=.9, interval=10):
        super().__init__()
        self.alignment = alignment
        self.decay = decay
        self.interval = interval
        self.register_buffer("ema_norm", torch.zeros(3))

    @staticmethod
    def head_vectors(loss, prediction, spatial):
        # Batch-separable losses are summed before this call. No .grad buffers are written.
        rgb_grad, = torch.autograd.grad(loss, prediction, retain_graph=True)
        with torch.no_grad():
            logits_grad = (rgb_grad * prediction * (1 - prediction)).flatten(2)
            weight = torch.bmm(logits_grad, spatial.detach().flatten(2).transpose(1, 2))
            bias = logits_grad.sum(2)
            return torch.cat((weight.flatten(1), bias), dim=1)

    def forward(self, prediction, spatial, reconstruction, views, step):
        update = step % self.interval == 0
        if self.alignment or update:
            vectors = torch.stack([
                self.head_vectors(loss.sum(), prediction, spatial)
                for loss in views.unbind(1)
            ], dim=1)
            if update:
                norms = vectors.norm(dim=2).mean(0)
                if step == 0:
                    self.ema_norm.copy_(norms)
                else:
                    self.ema_norm.lerp_(norms, 1 - self.decay)
        scale = self.scale()
        if self.alignment:
            recovery = self.head_vectors(reconstruction * len(prediction), prediction, spatial)
            cosine = torch.nn.functional.cosine_similarity(vectors, recovery[:, None], dim=2, eps=1e-12)
            score = cosine.clamp_min(0) * scale
        else:
            cosine = None
            score = scale.expand_as(views)
        weights = score / score.sum(1, keepdim=True).clamp_min(1e-12)
        return weights.detach(), cosine

    def scale(self):
        return ((self.ema_norm.median() + 1e-12) /
                (self.ema_norm + 1e-12)).clamp(.1, 10)
```

源码 [`learned_router.py`](../luad_uie/models/learned_router.py) · `087e0f8` · L8–29。

```python
class LearnedRouter(nn.Module):
    def __init__(self, student_dim, interval=10, warmup_steps=856):
        super().__init__()
        if interval <= 0 or warmup_steps < 0:
            raise ValueError('Invalid router probing schedule')
        self.interval, self.warmup_steps = interval, warmup_steps
        # Controller construction must not change augmentation/shuffle random streams.
        with torch.random.fork_rng(devices=[]):
            self.predictor = Controller(student_dim)
        self.teacher_router = HeadGradientRouter(interval=interval)

    def predict(self, degradation, student_state):
        return self.predictor(degradation, student_state).tanh()

    def weights(self, scores, step):
        scale = self.teacher_router.scale()
        positive = torch.ones_like(scores) if step < self.warmup_steps else scores.detach().clamp_min(0)
        weighted = positive * scale
        return (weighted / weighted.sum(1, keepdim=True).clamp_min(1e-12)).detach()

    def probe(self, prediction, spatial, reconstruction, views, step):
        return self.teacher_router(prediction, spatial, reconstruction, views, step)
```

**CF-mean／CF-periodic／CF-active。** 复制完整学生和 Adam 状态，使用同一批训练数据先做普通恢复一步，再针对一个样本分别施加七种非空视图动作；加上无 KD 参照共八条分支。以独立训练参考图上的恢复及属性误差差值作为监督。周期或按需探测版本用分位数和近期残差校准，正收益与属性风险同时满足才选择动作。该经验校准没有同步风险保证。训练前发现跨划分精确重复后，重新划分并重训干净教师。真实质量和动作选择结果仍缺完整报告。

源码 [`counterfactual.py`](../luad_uie/trainers/counterfactual.py) · `512c3d8` · L8–10, L13–20, L23–60。

```python
ACTIONS = torch.tensor([[1,0,0], [0,1,0], [0,0,1], [1,1,0],
                        [1,0,1], [0,1,1], [1,1,1]], dtype=torch.float32)
ACTIONS /= ACTIONS.sum(1, keepdim=True)


class RestorationResponse:
    def __init__(self, ssim_weight=.2):
        self.rec = ReconstructionLoss(ssim_weight)
        self.views = KnowledgeViews()

    def __call__(self, prediction, target):
        return torch.cat([self.rec(prediction, target).reshape(1),
                          self.views(prediction, target).mean(0)])


class ShadowAdamEvaluator:
    def __init__(self, kd_weight=.1, ssim_weight=.2):
        self.kd_weight = kd_weight
        self.response = RestorationResponse(ssim_weight)

    def step_copy(self, student, optimizer, x, target, teacher_output, action=None, candidate=0):
        if type(optimizer) is not torch.optim.Adam or len(optimizer.param_groups) != 1:
            raise ValueError('Shadow evaluator currently supports single-group torch.optim.Adam')
        devices = [x.device.index if x.device.index is not None else torch.cuda.current_device()] if x.is_cuda else []
        # Every branch starts with the same torch RNG; real training state is untouched.
        with torch.random.fork_rng(devices=devices):
            model = copy.deepcopy(student)
            virtual = torch.optim.Adam(model.parameters(), lr=optimizer.param_groups[0]['lr'])
            virtual.load_state_dict(copy.deepcopy(optimizer.state_dict()))
            model.train()
            output = model(x)
            loss = self.response.rec(output, target)
            if action is not None:
                losses = self.response.views(output[candidate:candidate+1], teacher_output[candidate:candidate+1])
                loss = loss + self.kd_weight*(losses*action.to(x)).sum()/len(x)
            virtual.zero_grad(set_to_none=True)
            loss.backward()
            virtual.step()
            return model.eval()

    def measure(self, student, optimizer, x, target, teacher_output, references, candidate=0):
        base = self.step_copy(student, optimizer, x, target, teacher_output)
        with torch.no_grad():
            baseline = torch.stack([self.response(base(rx), rt) for rx, rt in references])
        del base
        responses = []
        for action in ACTIONS:
            branch = self.step_copy(student, optimizer, x, target, teacher_output, action, candidate)
            with torch.no_grad():
                changed = torch.stack([self.response(branch(rx), rt) for rx, rt in references])
                responses.append(baseline-changed)
            del branch
        return torch.stack(responses).detach(), baseline.detach()
```

源码 [`calibrated_actions.py`](../luad_uie/models/calibrated_actions.py) · `512c3d8` · L46–57, L60–70, L73–88。

```python
def lower_bound(predictor, prediction, calibration, scale, step, min_samples=8):
    samples = calibration.recent(step)
    if len(samples) < min_samples:
        return None
    device = prediction.device
    with torch.no_grad():
        contexts = torch.cat([x for x, _, _ in samples]).to(device)
        truth = torch.stack([y for _, y, _ in samples]).to(device)/scale
        residual = predictor(contexts)[..., 0]-truth
        # Empirical marginal 90% correction; no simultaneous safety guarantee.
        margin = torch.quantile(residual, .9, dim=0).clamp_min(0)
        return prediction[..., 0]-margin


def choose_actions(prediction, lower=None, risk=False, warmup=False):
    if warmup or (risk and lower is None):
        return torch.zeros(len(prediction), dtype=torch.long, device=prediction.device)
    score = lower if risk else prediction[..., 1]
    if risk:
        feasible = (score[..., 0] > 0).all(-1) & (score[..., 1:] >= -.01).all(-1).all(-1)
    else:
        feasible = score[..., 0].mean(-1) > 0
    value = score[..., 0].mean(-1).masked_fill(~feasible, -float('inf'))
    best = value.argmax(1)
    return torch.where(feasible.any(1), best+1, torch.zeros_like(best))


class ProbeScheduler:
    def __init__(self, active=False, interval=100):
        self.active, self.interval = active, interval
        self.credit, self.count, self.last = 0., 0, -1

    def due(self, step, uncertain=True):
        self.credit = min(5., self.credit+1/self.interval)
        periodic = (step+1) % self.interval == 0
        forced = (step+1) % (5*self.interval) == 0
        decision = periodic if not self.active else forced or (uncertain and step % 20 == 0)
        if decision and self.credit >= 1-1e-9:
            self.credit = max(0., self.credit-1)
            self.count += 1
            self.last = step
            return True
        return False
```

后续[选择性恢复方案](CONTRIBUTIONS_SELECTIVE_RESTORATION_2026-11-20.md)提出以稳定细节蒸馏作为默认参照，估计加颜色或亮度监督的增量收益。这是 C1 的拟议机制。上面贴出的 ShadowAdam 实现以**纯恢复**为参考，不能作为 C1 已完成的源码证据。

## 5. 轻量恢复、颗粒与空间结构过渡

**分属性门控。** `SelectiveStudent` 在降采样图上计算特征，用同一输出头预测低频亮度、对手色和细节增益。低频、颜色、细节可学习空间门控。对手色在截断前构造为零亮度，末层零初始化使初始输出等于输入。固定修正是同设计的门控对照。首轮门控学生实测 256 像素共享 A100 前向中位 0.57 ms，同时历史质量验收 0/10。速度和质量须分别陈述。[首轮验收](MAMBACUE_GATE_CHECK_2026-11-22.md)

源码 [`selective_student.py`](../luad_uie/models/selective_student.py) · `71a700e` · L9–10, L13–43。

```python
def local_mean(x):
    return F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)


class SelectiveStudent(Student):
    def __init__(self, width=24, gated=True):
        super().__init__(width)
        self.gated = gated
        # Four residual controls: low-frequency luma, two opponent colors, detail gain.
        self.head = nn.Conv2d(width, 7 if gated else 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, return_features=False):
        height, width = x.shape[-2:]
        small = F.interpolate(x, size=(max(4, (height+1)//2), max(4, (width+1)//2)), mode='area')
        a = self.enc1(small)
        b = self.enc2(F.avg_pool2d(a, 2))
        c = self.bottleneck(F.avg_pool2d(b, 2))
        d = self.dec2(torch.cat([F.interpolate(c, size=b.shape[-2:], mode='bilinear', align_corners=False), b], 1))
        f = self.dec1(torch.cat([F.interpolate(d, size=a.shape[-2:], mode='bilinear', align_corners=False), a], 1))
        controls = F.interpolate(self.head(f), size=(height,width), mode='bilinear', align_corners=False)
        light, red, blue, detail = controls[:, :4].tanh().split(1, dim=1)
        if self.gated:
            intensity_gate, color_gate, detail_gate = controls[:, 4:].sigmoid().split(1, dim=1)
            light, red, blue, detail = light*intensity_gate, red*color_gate, blue*color_gate, detail*detail_gate
        # Opponent correction has zero luma before gamut clipping.
        green = -(.2126*red+.0722*blue)/.7152
        luma = .2126*x[:, :1]+.7152*x[:, 1:2]+.0722*x[:, 2:3]
        correction = detail*(luma-local_mean(luma))
        restored = (x+local_mean(light)+torch.cat([red,green,blue],dim=1)
                    + correction-local_mean(correction)).clamp(0,1)
        if return_features:
            return restored, {'pooled':f.mean((2,3)), 'spatial':f}
        return restored
```

**成对颗粒稳定结构。** 对齐的原图及合成散射颗粒图共享 GT。新增颗粒区域用 GT 梯度与原增强输出提供监督，区域外仅在 GT 支持教师所给梯度时进行蒸馏。掩码表示人为新增颗粒，真实海雪的恢复效果尚无对应结论。[选择性恢复方案](CONTRIBUTIONS_SELECTIVE_RESTORATION_2026-11-20.md)

源码 [`particles.py`](../luad_uie/losses/particles.py) · `71a700e` · L37–55。

```python
def stable_structure_loss(original, perturbed, teacher, reference, mask):
    """Suppress responses to new particles and match trusted reference edges."""
    axes = (
        mask[..., 1:] | mask[..., :-1],
        mask[..., 1:, :] | mask[..., :-1, :],
    )
    parts = []
    for inside, base, changed, known, truth in zip(
            axes, gradient_pairs(original), gradient_pairs(perturbed),
            gradient_pairs(teacher.detach()), gradient_pairs(reference)):
        # Supervise the mask with the reference. Distill a teacher edge outside
        # the mask only when the paired target corroborates it.
        reliable = (~inside) & (truth.abs() >= .02) & ((known - truth).abs() <= .03)
        error = torch.where(inside, (changed - truth).abs(), (changed - known).abs())
        selected = inside | reliable
        invariance = (changed - base.detach()).abs()
        parts.append((error * selected).sum() / selected.sum().clamp_min(1)
                     + .25 * (invariance * inside).sum() / inside.sum().clamp_min(1))
    return sum(parts) / len(parts)
```

**无损重排、相位一致性与场景分解。** `PackedStudent` 用 `pixel_unshuffle` 把 2×2 RGB 块变为 12 通道，避免简单平均降采样丢失块内像素。输出拆成块均值与零均值相位残差，可叠加瓶颈整图均值上下文与全局 RGB 偏移。相位损失在 GT 支持的边缘上匹配重新对齐后的位移响应。此前的 12 轮宽 40 对照中，中心化较自由残差提高 0.5711 dB；加分量监督后反而退步。该空间分解进入了 `1.0`，局部相位损失未成为 `2.2` 正式训练的一部分。[场景残差结果](SCENE_RESIDUAL_PILOT_2026-11-23.md)

源码 [`packed_student.py`](../luad_uie/models/packed_student.py) · `71a700e` · L25–59。

```python
def forward(self, x, return_features=False):
    height, width = x.shape[-2:]
    padded = F.pad(x, (0, max(8-width, width % 2), 0, max(8-height, height % 2)), mode='replicate')
    packed = F.pixel_unshuffle(padded, 2)
    e1 = self.enc1(packed)
    e2 = self.enc2(F.avg_pool2d(e1, 2))
    bridge = self.bottleneck(F.avg_pool2d(e2, 2))
    if self.global_context:
        # Broadcast the whole-frame mean within the existing feature tensor.
        # The decoder can correct both scene exposure and local structure.
        bridge = bridge + bridge.mean(dim=(-2, -1), keepdim=True)
    d2 = self.dec2(torch.cat([F.interpolate(bridge, size=e2.shape[-2:], mode='bilinear',
                                           align_corners=False), e2], dim=1))
    features = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode='bilinear',
                                                 align_corners=False), e1], dim=1))
    logits = self.head(features)
    correction = logits[:, :12].tanh().unflatten(1, (3, 4))
    mean = correction.mean(dim=2)
    smooth = F.interpolate(mean, size=padded.shape[-2:], mode='bilinear', align_corners=False)
    if self.phase_residual:
        centered = correction - mean.unsqueeze(2)
        smooth = smooth + F.pixel_shuffle(centered.flatten(1, 2), 2)
    spatial_delta = smooth[..., :height, :width]
    components = {}
    if self.scene_residual is not None:
        scene_offset = logits[:, 12:].mean(dim=(-2, -1), keepdim=True).tanh()
        if self.scene_residual == 'centered':
            # Project on the visible image before clamping or including padding.
            spatial_delta = spatial_delta - spatial_delta.mean(dim=(-2, -1), keepdim=True)
        components = {'scene_offset': scene_offset, 'spatial_delta': spatial_delta}
        spatial_delta = spatial_delta + scene_offset
    result = (x + spatial_delta).clamp(0, 1)
    if return_features:
        return result, {'pooled': features.mean((2, 3)), 'spatial': features, **components}
    return result
```

源码 [`phase_consistency.py`](../luad_uie/losses/phase_consistency.py) · `71a700e` · L7–9, L12–14, L17–32。

```python
def shift(image, dx, dy):
    height, width = image.shape[-2:]
    return F.pad(image, (dx, 0, dy, 0), mode='replicate')[..., :height, :width]


def interior(image, dx=0, dy=0, border=32):
    height, width = image.shape[-2:]
    return image[..., border+dy:height-border+dy, border+dx:width-border+dx]


def phase_edge_loss(original, translated, target, dx, dy):
    """Match signed edge responses after restoring the original coordinate system."""
    base = interior(original)
    moved = interior(translated, dx, dy)
    reference = interior(target)
    penalty = base.new_zeros(())
    count = base.new_zeros(())
    for axis in (2, 3):
        signal = torch.diff(reference, dim=axis)
        edges = signal.abs().amax(dim=1, keepdim=True) >= .02
        # A fixed reference determines edge support, so the network cannot reduce
        # the cost by deleting its own edges. RGB supervision remains separate.
        disagreement = torch.diff(moved - base.detach(), dim=axis).abs().mean(dim=1, keepdim=True)
        penalty = penalty + (disagreement * edges).sum()
        count = count + edges.sum()
    return penalty / count.clamp_min(1)
```

## 6. 写作时应保留的范围

- **可写为已实现：** 多视图教师信号、头梯度代理与 ShadowAdam、轻量属性修正、1.0 分量恢复与顺序监督、2.2 的 A/B/C、相应消融开关及五域评测入口。
- **可写为已观察到：** 指定单种子协议下的数值和取舍。例如早期 LSUI 单视图优于三视图等权、1.0 标准组 Free 的末轮指标最高、2.2 AFF 在预设联合分数上略高于 M0。保留数据来源和权重选择口径。
- **仍属研究假设：** 三个 2.2 机制各自提供可复现收益，三者联合提高质量，PICD 提升可匹配结构，或 AFF 跨域稳定胜出。完整 MambaCue 的正式历史参照以 [`UIE-data.xlsx` 快照](mambacue_workbook_reference.json) 为准。
