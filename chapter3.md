# 第 3 章 连续世界与动力学建模基础

## 3.1 开篇与学习目标

仿真器不仅是画面的渲染器，本质上它是**时间积分器**。在自动驾驶和具身智能的研究中，我们经常听到“Sim-to-Real Gap”（仿真-现实差距）。这个差距主要来自两个方面：**感知差距**（渲染不像真的）和**动力学差距**（物理不像真的）。

感知差距可以通过生成式 AI（如 NeRF/3DGS）来弥补，但**动力学差距**往往更致命。如果仿真器中的摩擦力模型过于简单，训练出的赛车策略在真车过弯时就会失控；如果碰撞响应模型不准确，机械臂在抓取物体时会产生不真实的穿透或抖动。

本章我们将揭开仿真引擎的“黑盒”，探讨其如何将连续的物理定律转化为离散的计算机代码。

**本章学习目标**：
1.  **运动学 vs. 动力学**：区分几何约束与力学响应，理解何时可以使用简单的运动学模型。
2.  **数值积分方法**：深入显式欧拉、半隐式欧拉（Symplectic Euler）与 RK4 的原理及稳定性差异。
3.  **刚体接触与碰撞**：理解 GJK 检测算法与基于 LCP（线性互补问题）的碰撞响应机制。
4.  **车辆动力学核心**：掌握侧偏角（Slip Angle）、Pacejka 轮胎公式与摩擦圆概念。
5.  **仿真架构设计**：理解固定步长（Fixed Timestep）、子步（Sub-stepping）与确定性（Determinism）的重要性。

---

## 3.2 车辆与机器人运动学 (Kinematics)：几何的约束

在考虑质量、惯性和力之前，我们首先关注**几何**。运动学主要研究物体在几何约束下的运动规律，不考引起运动的力。

### 3.2.1 为什么需要运动学模型？
在低速、高摩擦系数的场景下（如自动泊车、城市拥堵跟车），车辆的轮胎几乎没有侧滑。此时，车辆的运动完全由前轮转角和车速决定。运动学模型计算极快，且没有数值不稳定的问题，是路径规划（Planning）算法的首选模型。

### 3.2.2 单轨模型 (Bicycle Model) 推导
为了简化四轮车辆复杂的几何关系，我们假设前轮合并为一个虚拟车轮，后轮同理。

**坐标系定义**：
*   世界坐标系 $(X, Y)$
*   车辆后轴中心坐标 $(x, y)$
*   车辆航向角 $\theta$ (Heading)
*   轴距 $L$ (Wheelbase)
*   前轮转角 $\delta$ (Steering Angle)
*   纵向速度 $v$

```text
       Simulated Front Wheel (Angle delta)
             /
            /  v_front
           O
           |  \
           |   \  L (Wheelbase)
           |    \
           |     \  R (Turning Radius)
   Heading |      \
      ^    O-------C (Instantaneous Center of Rotation, ICR)
      |    |      /
      |    |     /
           |
      Reference (Rear Axle Center)
```

**几何推导**：
车辆绕瞬时旋转中心 (ICR) 做圆周运动。根据三角关系，转弯半径 $R$ 满足：
$$ \tan(\delta) = \frac{L}{R} \implies R = \frac{L}{\tan(\delta)} $$

角速度 $\omega = \dot{\theta}$ 等于线速度除以半径：
$$ \dot{\theta} = \frac{v}{R} = \frac{v \tan(\delta)}{L} $$

**非完整约束 (Non-holonomic Constraint)**：
车辆后轮不能侧向滑动，即后轮速度矢量必须与车身方向一致。
$$ \dot{x}\sin(\theta) - \dot{y}\cos(\theta) = 0 $$

**最终状态方程**（后轴中心）：
$$
\begin{bmatrix} \dot{x} \\ \dot{y} \\ \dot{\theta} \end{bmatrix} =
\begin{bmatrix} v \cos(\theta) \\ v \sin(\theta) \\ \frac{v}{L} \tan(\delta) \end{bmatrix}
$$

> **扩展**：如果是基于**质心 (Center of Gravity, CoG)** 建模，需引入侧偏角 $\beta$ (Sideslip angle of chassis)，公式会变得稍微复杂：$\dot{\theta} = \frac{v \cos(\beta)}{L} \tan(\delta)$。

---

## 3.3 动力学与数值积分：预测未来

当车辆高速行驶、路面湿滑或机器人发生碰撞时，运动学模型失效。我们需要**动力学 (Dynamics)**，即 $F = ma$ 和 $\tau = I \alpha$。

### 3.3.1 状态空间方程
我们将系统状态定义为向量 $\mathbf{x}$，控制输入定义为 $\mathbf{u}$。
对于一个平面车辆，状态通常包括：
$$ \mathbf{x} = [x, y, \theta, v_x, v_y, \omega]^T $$
注意：这里 $v_y$ (横向速度) 不再恒为 0，允许漂移。

动力学方程的一般形式为：
$$ \dot{\mathbf{x}} = f(\mathbf{x}, \mathbf{u}) $$

### 3.3.2 数值积分器的演武场
计算机无法处理连续时间，只能离散化。选择哪种积分器决定了仿真的**精度**、**速度**和**稳定性**。

#### 1. 显式欧拉法 (Explicit Euler) - "简单但危险"
$$ \mathbf{x}_{t+1} = \mathbf{x}_t + \Delta t \cdot f(\mathbf{x}_t, \mathbf{u}_t) $$
*   **直观理解**：看一眼当前位置的坡度，闭着眼走一步
*   **问题**：能量不守恒。在模拟弹簧或悬挂系统时，能量会凭空增加（系统激振爆炸）。
*   **适用场景**：非物理的简单动画，或极其微小的步长。

#### 2. 半隐式欧拉 / 辛欧拉 (Semi-implicit / Symplectic Euler) - "游戏物理标准"
这是 PyBullet、Box2D 等大多数游戏物理引擎的默认选择。
$$
\begin{aligned}
\mathbf{v}_{t+1} &= \mathbf{v}_t + \Delta t \cdot \frac{F(\mathbf{x}_t)}{m} \quad (\text{先更新速度}) \\
\mathbf{x}_{t+1} &= \mathbf{x}_t + \Delta t \cdot \mathbf{v}_{t+1} \quad (\text{用新速度更新位置})
\end{aligned}
$$
*   **优势**：具有**辛 (Symplectic)** 性质，能在长时间仿真中较好地保持系统能量，且计算成本与显式欧拉一样低。
*   **适用场景**：大规模刚体堆叠、机器人仿真。

#### 3. Runge-Kutta 4 (RK4) - "高精度标准"
在 $\Delta t$ 内采样 4 次斜率进行加权平均。
$$
\begin{aligned}
k_1 &= f(x_t) \\
k_2 &= f(x_t + \frac{\Delta t}{2} k_1) \\
k_3 &= f(x_t + \frac{\Delta t}{2} k_2) \\
k_4 &= f(x_t + \Delta t k_3) \\
x_{t+1} &= x_t + \frac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4)
\end{aligned}
$$
*   **优势**：精度极高，误差是 $O(\Delta t^4)$。
*   **代价**：计算量是欧拉法的 4 倍。
*   **适用场景**：高保真车辆动力学、气动模拟。

> **Rule of Thumb (经验法则)**：
> *   如果你在做 **强化学习 (RL)** 且主要关注接触（如机械臂抓取、足式机器人），首选 **Symplectic Euler**（PyBullet/Isaac Gym 默认）。
> *   如果你在做 **车辆动力学研究**（如高速过弯稳定性），首选 **RK4**。
> *   永远不要在物理仿真中使用显式欧拉，除非你想看车子飞出地图。

---

## 3.4 碰撞与接触建模：从几何到约束

当 $\mathbf{x}$ 的演化导致两个物体空间重叠时，必须进行干预。

### 3.4.1 碰撞检测 (Collision Detection)
这是一个纯几何问题，分为两个阶段：

1.  **Broad Phase (粗筛)**：
    *   使用 **AABB (Axis-Aligned Bounding Box)** 或 **BVH (Bounding Volume Hierarchy)** 树。
    *   目标：快速剔除 99% 绝对不可能相撞的物体对。

2.  **Narrow Phase (精测)**：
    *   **GJK 算法 (Gilbert-Johnson-Keerthi)**：计算两个凸多面体之间的最短距离。核心思想是利用**闵可夫斯基差 (Minkowski Difference)**。如果两个物体的闵可夫斯基差包含原点，则发生碰撞。
    *   **EPA (Expanding Polytope Algorithm)**：如果 GJK 发现碰撞，EPA 用于计算具体的**穿透深度 (Penetration Depth)** 和**接触法线**。

### 3.4.2 碰撞响应 (Collision Response)
检测到碰撞后，如何把物体分开？

#### 方法 A：惩罚力法 (Penalty Method / Spring-Damper)
*   **原理**：在接触点虚拟一个强力弹簧。$F = -k \cdot d - c \cdot \dot{d}$。
*   **特点**：实现简单，也是**软体机器人**的基础。MuJoCo 主要基于此（它是基于广义坐标的软约束）。
*   **缺点**：刚度 $k$ 很难调。为了模拟坚硬地面，$k$ 必须很大，但这会导致微分方程变得“刚性 (Stiff)”，需要极小的 $\Delta t$ 才能稳定。

#### 方法 B：基于约束/冲量法 (Constraint/Impulse-based)
*   **原理**：不计算力，直接计算**速度的变化量 (Impulse)**。建立一个不等式约束：下一帧时刻，两物体在该法线方向的相对速度必须 $\ge 0$。
*   **求解**：这构成了一个 **LCP (Linear Complementarity Problem)** 问题，通常用高斯-赛德尔迭代 (Projected Gauss-Seidel) 求解。
*   **特点**：PyBullet, PhysX, ODE 使用此方法。能完美模拟绝对刚体，堆叠稳定性好。

---

## 3.5 摩擦、轮胎模型与车辆可控性

对于自动驾驶，轮胎是唯一的控制力来源。

### 3.5.1 库仑摩擦的不足
简单的 $\mu N$ 库仑摩擦模型只能描述“动”或“静”。但在车辆行驶中，轮胎处于一种**混合状态**。

### 3.5.2 侧偏角 (Slip Angle)
当驾驶员转动方向盘时，轮胎的方向改变了但惯性使得车轮的运动方向通过橡胶变形产生滞后。
$$ \alpha = \arctan(\frac{v_{\text{lateral}}}{v_{\text{longitudinal}}}) $$
轮胎产生的侧向力 $F_y$ 直接取决于侧偏角 $\alpha$。

### 3.5.3 Pacejka "Magic Formula" (魔术公式)
这是业界标准（Carla 进阶模式使用）。它是一个拟合真实数据的经验公式：
$$ y(x) = D \sin(C \arctan(B x - E(B x - \arctan(B x)))) $$
*   $y$: 侧向力 $F_y$ 或纵向力 $F_x$
*   $x$: 侧偏角 $\alpha$ 或 滑移率 $\kappa$ (Slip Ratio)

**曲线特征**：
1.  **线性区**：小角度下，力与角度成正比（抓地力好）。
2.  **峰值区**：达到最大摩擦力。
3.  **衰退区**：角度继续增大，摩擦力反而下降（这就是为什么车辆失控打滑后很难救回）。

### 3.5.4 摩擦圆 (Friction Circle)
轮胎的总抓地力是有限的。
$$ \sqrt{F_x^2 + F_y^2} \le \mu F_z $$
这意味着：如果你全力刹车（消耗大量 $F_x$），就没有剩余的抓地力来提供侧向 $F_y$ 进行转向了。这是 ABS (防抱死系统) 存在的物理原因。

---

## 3.6 仿真精度 vs. 实时性：时间步长的艺术

### 3.6.1 固定步长 (Fixed Timestep) 的重要性
在游戏引擎（Unity/Unreal）中，默认是 `DeltaTime` 随渲染帧率波动。
但在 **RL 训练和自动驾驶仿真**中，**必须**锁定物理频率（例如 100Hz 或 1000Hz）。
*   **确定性 (Determinism)**：输入相同的操作序列，必须得到完全一致的轨迹。变步长会破坏这一点。
*   **数值稳定性**：步长忽大忽小会导致积分误差不可控。

### 3.6.2 子步 (Sub-stepping)
*   **渲染频率**：通常 30Hz 或 60Hz（给人看）。
*   **控制频率**：通常 10Hz - 100Hz（自动驾驶算法）。
*   **物理频率**：通常 500Hz - 1000Hz（为了积分稳定）。

**仿真循环伪代码**：
```python
# 每次外部调用 step()，时间前进 dt_control (e.g. 0.1s)
def step(action):
    apply_action(action)
    
    # 在 0.1s 内，物理引擎可能要跑 100 次 0.001s 的微步
    accumulated_time = 0
    while accumulated_time < dt_control:
        physics_engine.integrate(dt_physics) # 0.001s
        physics_engine.detect_and_solve_collisions()
        accumulated_time += dt_physics
        
    return get_observation()
```

---

## 3.7 构建最小 2D 车辆仿真器蓝图

如果不依赖任何引擎，手写一个最小仿真器（Python + Numpy），你需要：
1.  **State Class**: 存储 `[x, y, theta, vx, vy, omega]`。
2.  **Model Class**:
    *   输入：状态 + 动作 `[steer, throttle, brake]`。
    *   计算：
        1. 计算轮胎垂向载荷 $F_z$（考虑加减速时的载荷转移）。
        2. 计算侧偏角 $\alpha$ 和滑移率 $\kappa$。
        3. 用 Pacejka 公式计算轮胎力 $F_x, F_y$。
        4. 转换到车身坐标系，求合力和力矩。
        5. 返回加速度 $\dot{\mathbf{x}}$。
3.  **Integrator**: 实现 RK4 函数，输入 Model 的导数，更新 State。
4.  **Main Loop**: 固步长循环。

---

## 3.8 本章习题与推导练习

### 基础题

**Q1. 单轨模型与转弯半径**
<details>
<summary>点击查看提示与答案</summary>
**题目**：一辆轴距 $L=2.8m$ 的自动驾驶汽车，前轮转角为 $\delta = 30^\circ$。假设低速行驶，无侧滑。
1. 计算其瞬时转弯半径 $R$。
2. 如果车辆以 $v=5 m/s$ 行驶，计算其横摆角速度 $\omega$ (yaw rate)。

**答案**：
1. $R = L / \tan(\delta) = 2.8 / \tan(30^\circ) = 2.8 / 0.577 \approx 4.85 m$。
2. $\omega = v / R = 5 / 4.85 \approx 1.03 \text{ rad/s}$ (约 59度/秒)。
</details>

**Q2. 碰撞检测的 AABB 逻辑**
<details>
<summary>点击查看提示与答案</summary>
**题目**：给定两个 2D 物体的 AABB 盒：
Box A: `x_min=0, x_max=2, y_min=0, y_max=2`
Box B: `x_min=1.5, x_max=3, y_min=1, y_max=3`
请写出判断它们是否重叠的逻辑表达式，并代入数值判断结果。

**答案**：
AABB 重叠条件：X轴重叠 **AND** Y轴重叠。
X轴：`A.max > B.min` AND `A.min < B.max` => `2 > 1.5` (True) AND `0 < 3` (True).
Y轴：`A.max > B.min` AND `A.min < B.max` => `2 > 1` (True) AND `0 < 3` (True).
结果：发生碰撞。
</details>

**Q3. 积分稳定性概念**
<details>
<summary>点击查看提示与答案</summary>
**题目**：为什么在模拟刚性弹簧（劲度系数 $k$ 很大）时，使用显式欧拉法容易导致仿真“爆炸”？请从能量角度或步长角度简要解释。

**答案**：
显式欧拉法利用当前时刻的斜率预测下一时刻位置。对于刚性弹簧，回复力随位置变化剧烈。
如果步长 $\Delta t$ 稍大，物体会被“推”得过远，到达一个回复力更大的位置（比实际上应达到的位置更远）。
下一时刻，更大的回复力将其反向推得更远。
这种“过冲”会导致系统的机械能（势能+动能）在每一步计算中虚假增加，最终导致数值发散（爆炸）。
</details>

### 挑战题

**Q4. 离散化带来的“穿模” (Tunneling) 现象**
<details>
<summary>点击查看提示与答案</summary>
**题目**：一辆高速赛车以 $v=100 m/s$ 行驶。仿真器的物理步长为 $\Delta t = 0.033s$ (30Hz)。前方有一堵厚度为 $1m$ 的墙。
1. 在一帧内，赛车移动了多少距离？
2. 解释为什么基于位置快照（Static Intersection）的碰撞检测会失效？
3. 如何设计算法避免这个问题？

**答案**：
1. 移动距离 $d = v \cdot \Delta t = 100 \times 0.033 = 3.3m$。
2. 因为 $3.3m > 1m$（墙厚）。如果 $t$ 时刻车在墙前 $0.5m$，那么 $t+1$ 时刻车已经在墙后 $1.8m$ 处。在两个离散的时间点，车都没有和墙接触，物理引擎会认为车“穿”过了墙。
3. **解决方案**：使用 **CCD (Continuous Collision Detection)** 或 **Ray Casting**。
   不检测 $Pos_t$ 和 $Pos_{t+1}$，而是检测线段 $(Pos_t, Pos_{t+1})$ 是否与墙体相交（Ray Cast），或者构建一个扫描体（Swept Volume）进行检测。
</details>

**Q5. 摩擦圆与车辆控制极限**
<details>
<summary>点击查看提示与答案</summary>
**题目**：假设路面摩擦系数 $\mu = 1.0$，车辆质量 $m=1000kg$，重力加速度 $g=10$。最大轮胎抓地力为 $F_{max} = \mu mg = 10000N$。
车辆正在以最大侧向力进行左转（此时 $F_y = 10000N, F_x = 0$）。
如果在保持方向盘不变的情况下，驾驶员突然重踩刹车，施加了 $6000N$ 的制动力（$F_x = -6000N$）。
根据摩擦圆理论，现在的最大可用侧向力 $F_y'$ 是多少？车辆的运动轨迹会发生什么变化？

**答案**：
1. 根据摩擦圆约束：$F_x^2 + F_y^2 \le (F_{max})^2$。
2. 施加刹车后，剩余给侧向的“预算”为：
   $F_y' = \sqrt{F_{max}^2 - F_x^2} = \sqrt{10000^2 - 6000^2} = \sqrt{64000000} = 8000N$。
3. **变化**：侧向力从 $10000N$ 骤降至 $8000N$。向心力不足，车辆将无法维持原来的转弯半径，发生**推头 (Understeer)**，轨迹变直，向弯道外侧滑出。
</details>

**Q6. 半隐式欧拉的实现**
<details>
<summary>点击查看提示与答案</summary>
**题目**：给定一维简谐振动 $\ddot{x} = -k x$，质量 $m=1$。
请写出 半隐式欧拉（Symplectic Euler） 的伪代码更新规则。它与显式欧拉仅有一行代码的区别，是哪一行？

**答案**：
显式欧拉：
1. $v_{t+1} = v_t - k \cdot x_t \cdot \Delta t$
2. $x_{t+1} = x_t + v_t \cdot \Delta t$  <-- 注意这里用的是旧速度 $v_t$

**半隐式欧拉**：
1. $v_{t+1} = v_t - k \cdot x_t \cdot \Delta t$
2. $x_{t+1} = x_t + \mathbf{v_{t+1}} \cdot \Delta t$ <-- **区别在此**：位置更新使用的是刚刚算出来的**新速度**。

就是这微小的改动，使得该积分器在相空间中保持了辛结构，从而在长期仿真中大大提高了能量稳定性。
</details>

---

## 3.9 常见陷阱与错误 (Gotchas)

1.  **左手系与右手系的噩梦**：
    *   Unreal Engine (Carla) 使用左手坐标系 (Z-up)。
    *   Unity 使用左手坐标系 (Y-up)。
    *   ROS 和大多数物理公式 (Mujoco/PyBullet) 使用右手坐标系 (Z-up)。
    *   **陷阱**：当你把一个基于右手系推导的动力学模型直接写进 Unreal 插件时，车辆可能会倒着走，或者转向反向。务必在接口层做向量转换矩阵。

2.  **万向节死锁 (Gimbal Lock)**：
    *   **现象**：当 pitch 角接近 90 度时，roll 和 yaw 轴重合，失去一个自由度。
    *   **建议**：在物理内核中**永远使用四元数 (Quaternion)** $[x, y, z, w]$ 存储旋转。只在打印 log 给人类看的时候转成欧拉角。

3.  **单位混淆**：
    *   物理引擎默认单位通常是 MKS 制 (米-千克-秒)。
    *   美术模型往往是厘米单位。
    *   **后果**：如果你导入一个车模，顶点坐标是 `(200, 100, 50)`，物理引擎会认为它长 200 米。计算出的惯性张量巨大无比，无论施加多大的力矩车都转不动。**Rule of Thumb**: 导入 Mesh 第一件事：检查 Scale。

4.  **刚体初始化重叠**：
    *   如果初始化时，车轮稍微陷入地面 1 厘米。基于 Penalty 的物理引擎会产生巨大的排斥力。
    *   **后果**：第一帧，车会以 10 马赫的速度弹飞到外太空。
    *   **调试**：始终让物体在空中生成，让其自然掉落到地面（Settle）。

---
[< 第 2 章：发展脉络](chapter2.md) | [第 4 章：多体系统与混沌 >](chapter4.md)
