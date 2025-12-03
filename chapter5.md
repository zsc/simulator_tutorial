# 第 5 章 场景、传感器与数据管线：以视觉为中心

## 5.1 开篇导读

在动力学仿真解决了“世界如何随时间演化”的问题后，本章将核心转向**“智能体如何感知世界”**。对于人类驾驶员和现代端到端神经网络而言，光子（Pixels）是获取信息的首要（往往是唯一）媒介。

不同于传统的机器人仿真仅关注激光雷达（LiDAR）的点云碰撞，面向具身智能的仿真器必须是一个**高保真的光学校准器**。我们需要解决三个层面的问题：
1.  **几何层**：世界是如何构成的？（地图与场景图）
2.  **光学层**：世界是如何被看见的？（渲染方程与相机模型）
3.  **数据层**：如何将上述信息打包成模型可吃的 $(Image, Language, Action)$ 三元组？

**核心观点**：在仿真中，我们不仅要生成“图像”，更要生成**完美的真值（Ground Truth）**。这包括深度图、语义分割、实例掩码、光流以及 3D 边界框。这些“上帝视角”的数据是训练强监督辅助任务（Auxiliary Tasks）的关键。

---

## 5.2 场景图与地图：从几何到语义拓扑

仿真器中的“世界”是分层的。对于 GPU 而言，它是数百万个三角面片；但对于自动驾驶的逻辑层，它是高度结构化的**语义拓扑图**。

### 5.2.1 车道级地图与 OpenDRIVE 标准
现代自动驾驶仿真（如 CARLA, LGSVL）通常采用 OpenDRIVE 格式来描述路网。理解其层级结构至关重要：

*   **Reference Line (参考线)**：道路的几何骨架，通常由三次多项式或样条曲线（Splines）描述
*   **Lane Section (车道段)**：沿参考线切分，每一段内车道数量恒定。
*   **Lane (车道)**：具有 ID、类型（Driving, Sidewalk, Shoulder）和属性（宽度、材质、限速）。

**拓扑连接 (Connectivity)** 是模拟交通流的核心：
```text
        [ Road 1 ]                 [ Junction ]                 [ Road 2 ]
      
      Lane 1 (Left)  ---->  Conn_1 (via Junction 42)  ---->  Lane 1 (Merge)
           |                           /
      (Lane Change)                   /
           v                         /
      Lane 2 (Right) ---->  Conn_2 (via Junction 42)  ---->  Lane 2 (Straight)
```
*   **前驱与后继 (Predecessor & Successor)**：定义了合法的行驶流向。
*   **邻居 (Neighbors)**：定义了变道（Lane Change）的可能性。

**Rule-of-Thumb**：在程序化生成城市（Procedural Generation）时，**必须保证拓扑闭环**。一个死胡同或断裂的拓扑会导致 Traffic Manager 中的背景车辆无限堆积，最终导致真卡死。

### 5.2.2 场景图 (Scene Graph) 与语义关联
对于 VLA 模型，理解物体间的关系比物体位置更重要。场景图将非结构化的 3D 世界转化为结构化知识：

*   **节点 (Nodes)**：对象（Car_01, Pedestrian_05, TrafficLight_B）。
*   **边 (Edges)**：空间或逻辑关系（`CloseTo`, `Facing`, `Controlling`）。

**关键设计**：红绿灯与车道的关联。
在 Mesh 层面，红绿灯只是悬在空中的几个发光球体。但在逻辑层面，仿真器必须维护一张查找表：
`TrafficLight_ID_12` $\rightarrow$ `Controls` $\rightarrow$ `Lane_ID_4, Lane_ID_5`。
当红绿灯变红时，处于这两条车道上的 NPC（非玩家角色）车辆必须收到停止指令。如果缺失这一关联，仿真中的交通就会陷入混乱。

---

## 5.3 相机模型：从光子到像素的数学

视觉仿真的核心是将 3D 场景投影到 2D 平面。为了支持 Sim2Real，我们必须精确模拟物理相机的特性。

### 5.3.1 针孔相机与投影矩阵
标准的针孔模型将 3D 相机坐标系下的点 $\mathbf{P}_c = [X_c, Y_c, Z_c]^T$ 映射到像素平面 $(u, v)$。

$$ s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \mathbf{K} \cdot \mathbf{P}_c = \begin{bmatrix} f_x & s & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} X_c \\ Y_c \\ Z_c \end{bmatrix} $$

*   **$f_x, f_y$ (焦距)**：以像素为单位。$f = Width / (2 \tan(FOV/2))$。
*   **$c_x, c_y$ (光心)**：通常为图像中心 $(W/2, H/2)$，但真实传感器往往有偏差。
*   **$s$ (倾斜因子)**：通常为 0，除非像素不是矩形。

**坐标系陷阱**：
这是仿真中最容易出错的地方。
*   **世界坐标系 (World)**：通常 Z-up (CARLA/ROS) 或 Y-up (Unity)。
*   **相机坐标系 (Camera)**：标准 CV 定义是 **X-Right, Y-Down, Z-Forward**。
*   **变换矩阵 $\mathbf{T}_{w2c}$**：包含旋转 $\mathbf{R}$ 和平移 $\mathbf{t}$。
    $$ \mathbf{P}_c = \mathbf{R} (\mathbf{P}_w - \mathbf{C}_{world}) $$
    其中 $\mathbf{C}_{world}$ 是相机在世界中的位置。注意这里的 $\mathbf{R}$ 是将世界基向量投影到相机基向量的矩阵。

### 5.3.2 畸变 (Distortion) 与鱼眼
真实车载相机（特别是环视鱼眼）不是针孔。仿真器必须支持非线性投影。
常用的 **Brown-Conrady 模型**：
$$
\begin{aligned}
x' &= x/z, \quad y' = y/z, \quad r^2 = x'^2 + y'^2 \\
x_{dist} &= x' (1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + [2p_1 x'y' + p_2(r^2 + 2x'^2)] \\
y_{dist} &= y' (1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + [p_1(r^2 + 2y'^2) + 2p_2 x'y']
\end{aligned}
$$
**仿真实现**：
1.  **后处理法 (Post-processing)**：先渲染大 FOV 的理想针孔图像，再用畸变映射表（Lookup Table）扭曲图像。优点是快，缺点是边缘分辨率损失。
2.  **光线投射法 (Ray Casting)**：在 Fragment Shader 中，根据畸变模型计算每个像素对应的光线方向 $\vec{d}$，直接进行 Trace。这是生成高质量鱼眼图的标准做法。

### 5.3.3 卷帘快门 (Rolling Shutter) 效应
大多数车载 CMOS 是逐行曝光的。高速运动时，图像上方和下方的时间戳不一致，导致垂直物体倾斜。
*   **高保真仿真**：需要在渲染每一行像素时，微调相机位姿 $\mathbf{P}_t$。
*   这对于视觉里程计（VO/VIO）算法的鲁棒性训练至关重要。

---

## 5.4 光照、材质与天气：PBR 的必要性

为了缩短 Domain Gap，现代仿真器普遍采用 **PBR (Physically Based Rendering)**。

### 5.4.1 PBR 核心属性
不像旧游戏引擎使用简单的 Phong 模型，PBR 基于微表面理论：
*   **Albedo (反照率)**：非金属表面的漫反射颜色。
*   **Roughness (粗糙度)**：决定高光的扩散程度。湿滑路面 Roughness $\to$ 0，干燥沥青 $\to$ 1。
*   **Metallic (金属度)**：决定物体是电介质（塑料/路面）还是导体（车漆/金属）。
*   **Normal Map (法线贴图)**：低面数模型模拟高细节凹凸的关键。

**Rule-of-Thumb**：训练视觉模型时，**Roughness 和 Metallic 的随机化比 Albedo 的随机化更重要**。因为神经网络倾向于依赖纹理，而强烈的镜面反射（Specular Highlight）往往会导致网络将路面误判为障碍物或天空。

### 5.4.2 传感器噪声建模
完美的渲染图是有害的。我们需要注入物理噪声：
1.  **Shot Noise (泊松噪声)**：光子到达的量子不确定性，暗光下尤甚。
2.  **Read Noise (读出噪声)**：电子电路底噪。
3.  **Motion Blur (运动模糊)**：积分时间内物体移动。仿真器通过 Accumulation Buffer 或 Velocity Buffer 实现。
4.  **Auto-Exposure (自动曝光)**：模拟相机的 AGC 曲线。从隧道驶出时，画面应先过曝白屏，再缓慢恢复。

---

## 5.5 场景表征：从显式几何到神经场

### 5.5.1 显式表征 (Explicit): Mesh & Voxel
*   **Triangle Mesh**：渲染引擎的原生语言。优点是利用 GPU 管线，缺点是拓扑改变难（如车祸形变）。
*   **Occupancy Grid / Voxel**：将空间离散化。常于 BEV（鸟瞰图）感知的真值生成。

### 5.5.2 隐式表征 (Implicit): NeRF & 3DGS
随着 NerfStudio 等工具的普及，第 8、9 章将详细讨论这类表征。但在数据管线中，它们的角色是 **Background Asset**。
*   **Mesh 资产**：前景车辆、行人（易于控制、动画化）。
*   **NeRF/3DGS 资产**：复杂的背景建筑、树木（提供照片级真实感）。
*   **混合渲染**：仿真器需要将 Mesh 渲染的 Depth/Color 与 NeRF 渲染的结果进行合成（Compositing），处理遮挡关系（Z-test）。

---

## 5.6 数据生成管线：Domain Randomization (DR)

对于端到端模型，数据生成的策略决定了模型的上限。

### 5.6.1 被动 DR vs. 主动 DR
*   **被动 DR (Passive DR)**：在每一集（Episode）开始时，从预定义分布中采样参数。
    *   *Visual*: 太阳角度、云层厚度、雾浓度、路面湿度。
    *   *Geometric*: 相机安装位置抖动 ($\pm 5cm, \pm 2^{\circ}$)。
*   **主动 DR (Active DR / ADR)**：根据当前模型的表现动态调整难度。
    *   如果模型在“雨天”表现好，就减少雨天采样，增加“雪天”或“逆光”场景。

### 5.6.2 过程化生成 (Procedural Content Generation, PCG)
为了解决长尾问题，不能只依赖手绘地图。
*   **基于规则的生成**：L-System 或波函数坍缩（Wave Function Collapse）算法生成无限的路网。
*   **场景图重组**：在同一条道路几何上，通过替换纹理、路牌和路边建筑，生成“不同城市”的风格。

### 5.6.3 攻击性场景生成 (Adversarial Generation)
利用贝叶斯优化或强化学习，寻找让被测模型失效的场景参数组合（例如：特定角度的阳光 + 白色卡车）。

---

## 5.7 面向 VLA 的数据对齐与标注

VLA 模型（如 RT-2, GPT-4V 驱动的机器人）需要 **$(Image, Language, Action)$** 的精确对齐。

### 5.7.1 自动语言标注系统
仿真器的优势在于我们可以编写脚本自动生成语言描（Captioning），而不是依赖人工。
*   **模板法**：
    *   检测到 `Ego_Vehicle` 接近 `Intersection` 且 `Light_State == Red`。
    *   生成指令："Stop at the red light." (在红灯前停车)
    *   生成解释："I am stopping because the traffic light is red." (我正在停车，因为红灯亮了)
*   **大模型增强**：
    *   将仿真器内部的 Scene Graph json 喂给 LLM，让 LLM 生成多样化的自然语言指令。

### 5.7.2 时间同步与动作空间
*   **Hard Synchronization**：
    仿真器必须运行在 **同步模式**。
    1.  `Physics.tick()`
    2.  等待所有传感器渲染完成 (`Camera.listen()`, `Lidar.listen()`)。
    3.  记录当前帧数据。
    4.  重复。
    *   *注意*：仅仅依靠系统时间戳（Wall-clock time）是错误的，必须使用仿真逻辑时间（Simulation time）。
*   **动作对齐**：
    *   图像 $I_t$ 对应的是 $t$ 时刻的观测。
    *   动作 $A_t$ 是模型在看到 $I_t$ 后做出的策，它将在 $t \to t+1$ 期间生效。
    *   在记录 Log 时，要明确动作是 **State-Action 对** 还是 **Observation-Action 对**。

---

## 5.8 本章小结

1.  **分层世界观**：视觉渲染看 Mesh/Texture，逻辑规划看 Lane Topology，VLA 推理看 Scene Graph。
2.  **相机即数学**：内参 $\mathbf{K}$ 和外参 $[\mathbf{R}|\mathbf{t}]$ 是连接 3D 仿真与 2D 图像的桥梁。理解坐标系变换是基本功。
3.  **PBR 是一切**：光照、材质和粗糙度的物理正确性决定了模型能否泛化到现实世界。
4.  **数据管线架构**：单纯的数据回放是不够的，结合 **Domain Randomization** 和 **Procedural Generation** 才能覆盖长尾分布。
5.  **VLA 数据工厂**：仿真器不仅是驾驶教练，更是语言老师。利用内部状态自动生成“视觉-语言”对齐数据，是具身大模型时代的“新石油”。

---

## 5.9 练习题

### 基础题

**Q1. 相机 FOV 与焦距换算**
给定一个 $W=1920$ 像素度的图像，如果我们要模拟一个水平视场角 $FOV_h = 90^{\circ}$ 的相机，焦距 $f_x$ 应该是多少像素？如果此时将图像裁剪（Crop）为中心 $640 \times 480$ 区域，新的视场角是多少？
*(Hint: $f$ 随 Crop 变化吗？)*

<details>
<summary><b>参考答案（点击展开）</b></summary>

1.  **焦距计算**：
    $$ f_x = \frac{W / 2}{\tan(FOV_h / 2)} = \frac{1920 / 2}{\tan(45^{\circ})} = 960 \text{ pixels} $$
2.  **裁剪后的 FOV**：
    **焦距 $f$ 是镜头的物理属性，裁剪图像（Sensor Crop）不会改变焦距（像素密度不变），但会改变视场角。**
    新的宽度 $W' = 640$。
    $$ \tan(FOV'_h / 2) = \frac{W' / 2}{f_x} = \frac{320}{960} = \frac{1}{3} $$
    $$ FOV'_h = 2 \times \arctan(1/3) \approx 36.87^{\circ} $$
    这解释了为什么“数字变焦”本质上是视场角的缩小。

</details>

**Q2. 深度图编码**
假设仿真器输出一张 16-bit 的单通道深度图，旨在表示 0 到 100 米的范围。设计一个编码公式将浮点深度 $d$ 转换为整数 $I$，并分析其精度分布。为什么对数编码 (Logarithmic encoding) 可能比线性编码更好？

<details>
<summary><b>参考答案（点击展开）</b></summary>

1.  **线性编码**：
    $I = \text{round}(d \times \frac{65535}{100})$。
    精度是均匀的，约为 $1.5 mm$。
2.  **对数编码**：
    我们对近处（0-10m）的精度要求通常远高于远处（90-100m）。
    透视投影中，像素密度随距离平方衰减。
    公式设计：$I = C \cdot \log(d + 1)$。
    这使得在近处分配更多的 bit，符合人眼和卷积网络的感知特性。
3.  **Z-Buffer**：
    图形学硬件原生的 Z-buffer 本身就是非线性的（$1/z$ 关系），天然适合这种分布。

</details>

### 挑战题

**Q3. 坐标系变换实战 (Coordinate System Design)**
你正在为一个基于 PyBullet（无渲染）的物理引擎开发一个外挂的渲染器（基于 OpenGL）。
PyBullet 使用 **World: Z-up**。
OpenGL 使用 **NDC (Normalized Device Coordinates): Left-handed (-1 to 1)**。
请推导从 PyBullet 刚体位置 $\mathbf{P}_{sim}$ 到 OpenGL 顶点着色器输入位置 $\mathbf{P}_{gl}$ 的完整变换链条：Model $\to$ View $\to$ Projection。特别注意 View 矩阵如何处理 "LookAt" 的方向。

<details>
<summary><b>参考答案（点击展开）</b></summary>

这是一个经典的坑。
1.  **Model Matrix ($\mathbf{M}$)**: PyBullet 的 Pose (Pos, Quaternion) 直接构成了 Model Matrix。无需特殊转换，除非物体的局部坐标系定义不同。
2.  **View Matrix ($\mathbf{V}$)**:
    PyBullet (Z-up) $\to$ Camera (Right-Down-Forward 或 Right-Up-Back)。
    OpenGL 传统的 Camera 是看 $-Z$ 方向，Y 是 Up，X 是 Right。
    我们需要一个转换矩阵 $\mathbf{T}_{basis}$ 将 Z-up 系转为 OpenGL Camera 系：
    X_gl = X_sim
    Y_gl = Z_sim
    Z_gl = -Y_sim (假设 Sim 中 Y 是 forward)
    $\mathbf{V} = \mathbf{T}_{basis} \times \mathbf{V}_{inverse\_camera\_pose}$。
3.  **Projection Matrix ($\mathbf{P}$)**:
    构建标准的透视投影矩阵。注意 OpenGL 的 NDC 是左手系（Z 指向屏幕内为正，或不同版本不同），而 Camera 空间通常是右手系。Projection 矩阵负责翻转 Z 轴并进行透视除法。
4.  **关键点**: LookAt 函数。
    `glm::lookAt(eye, center, up)`。
    在 Z-up 世界里：`up` 向量应该是 $(0, 0, 1)$。如果你的 View 矩阵推导正确，物体应该出现在屏幕上。如果倒了，通常是 `up` 向量设错了或者 View 矩阵没有对 Z 轴取反。

</details>

**Q4. 数据管线设计：NeRF 增强的仿真**
假设你有一个基于 Mesh 的低保真仿真器（如早期的 CARLA）。你手头有一段真实世界的 10 秒钟视频。请设计一个 Pipeline，利用这段视频训练一个 NeRF/3DGS，然后将其作为静态背景植入仿真器中，并允许虚拟的车辆（Mesh）在其中行驶并产生正确的遮挡（Occlusion）。

<details>
<summary><b>参考答案点击展开）</b></summary>

**Pipeline 设计步骤：**

1.  **重建 (Reconstruction)**：
    *   使用 COLMAP 对真实视频进行 SfM，获得相机位姿和稀疏点云。
    *   训练 3DGS (Gaussian Splatting) 模型，获得高质量场景表示。
    *   **关键**：需要估算场景的**尺度 (Scale)**，将 3DGS 的坐标系对齐到仿真器的米制单位（可以通过识别地面车道线宽度来校准）。
2.  **几何代理 (Geometry Proxy)**：
    *   为了产生物理碰撞和正确的深度遮挡，不能只用 radiance field。
    *   从 3DGS 或 COLMAP 点云中提取一个简化的 Mesh（Proxy Mesh），或者直接使用 3DGS 渲染出的 Depth Map。
    *   将这个 Proxy Mesh 放入仿真器，作为不可见的碰撞体（Collider）和深度写入体（Depth Writer）。
3.  **混合渲染 (Compositing)**：
    *   **Pass 1**: 仿真器渲染虚拟车辆（Mesh），输出 Color_Virtual, Depth_Virtual, Alpha_Virtual。
    *   **Pass 2**: 3DGS 渲染器根仿真相机的位姿，渲染背景，输出 Color_Bg, Depth_Bg。
    *   **Pass 3 (Combine)**: 在 Pixel Shader 中：
        ```glsl
        if (Depth_Virtual < Depth_Bg) {
            FinalColor = Color_Virtual; // 虚拟车在前
        } else {
            FinalColor = Color_Bg;      // 背景在前（遮挡虚拟车）
        }
        ```
    *   *高级技巧*：处理半透明和边缘抗锯齿是难点。

</details>

---

## 5.10 常见陷阱与错误 (Gotchas)

1.  **RGB 与 BGR 的诅咒**：
    *   OpenCV 默认读取图像为 **BGR**。
    *   PyTorch/TensorFlow 模型、Matplotlib 以及大多数渲染引擎输出通常是 **RGB**。
    *   **现象**：如果你发现模型训练出来的车分不清红灯和绿灯，或者蓝天变成了橙色，检查你的数据加载 Pipeline 是否做了 `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`。

2.  **相机传感器尺寸 (Sensor Size) vs. 裁剪**：
    *   很多仿真器允许设置 Sensor Width (mm) 和 Focal Length (mm)。
    *   如你改变分辨率 $(W, H)$ 但不改变 Sensor Width，**FOV 会发生变化**。
    *   **调试技巧**：始终打印出计算后的水平和垂直 FOV，并与直觉（如 90度、60度）对比。

3.  **不透明的透明物体**：
    *   在深度图（Depth Map）渲染中，车窗玻璃通常是个大问题。
    *   如果 Shader 设置为“不透明”，深度图会在玻璃处截断，导致感知算法认为车里没人。
    *   如果设置为“完全透明”，深度图会直接穿透到车后的背景，导致感知算法认为车身中间有个洞。
    *   **正解**：根据任务需求。对于激光雷达仿真，玻璃通常是透明的（或部分反射）；对于视觉深度估计，通常希望获得玻璃表面的深度。

4.  **真值 (Ground Truth) 的像素偏移**：
    *   由于抗锯齿（TAA/MSAA）的存在，渲染出的 RGB 图像边缘是模糊的。
    *   但语义分割图通常不使用抗锯齿（为了保持 ID 整数的纯洁性）。
    *   **后果**：在物体边缘，RGB 图像和 Segmentation Mask 可能会有 1-2 像素的错位。这在训练超高分辨率模型时会产生“Halo Artifacts”。解决方法是在训练时对 Segmentation Mask 进行形态学腐蚀，忽略边缘像素的 Loss。

5.  **Tick 的先后顺序**：
    *   在 Client-Server 架构（如 CARLA）中，先发送 `Control` 命令，还是先读取 `Sensor` 数据？
    *   **陷阱**：如果你先读数据再发命令，你的命令会在**下一帧**生效。这引入了 $\Delta t$ 的延迟。在模仿学习中，这会导致“因果倒置”——你正在学习一个基于“未来动作”产生的“过去图像”。务必理清 Simulation Loop 的时序。
