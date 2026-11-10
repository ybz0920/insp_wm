# 仿真、全机九点与安全规则

C919 公开尺寸近似：长 38.90 m、翼展 35.80 m、高 11.95 m，停机坪 90×80 m。X 指机头、Y 向上、Z 指右翼。来源及形状推断范围见 `assets/sources.json`。

渲染用 `assets/c919_apron.glb`，碰撞／净空用 `collision.glb`、`collision_parts.npz`。场景中保障车辆静止。Habitat-Sim 产生视觉观测，平台采用受约束运动学；不包含旋翼动力学、真实缺陷、气动效应。

| 目标 | 区域 |
|---|---|
| T1 | 机头 |
| T2 / T9 | 左／右前机身 |
| T3 / T8 | 左／右发动机短舱 |
| T4 / T7 | 左／右外翼上表面 |
| T5 / T6 | 左／右平尾 |

目标点在飞机表面，车机到达另行定义的安全观察终点。九点是环绕全机的代表性目标，不等于全表面面积覆盖。任务定义在 `assets/whole_aircraft_tasks.json`；部署环境只取目标与终点，不取其中历史规则路径。

## 约束和数据链路

- 机体外缘保留至少 2 m 净空，另考虑平台半径／高度，不是只对中心点膨胀。
- UGV：半径 0.55 m、高 1.4 m、速度 ≤0.6 m/s、矢量加速度 ≤0.5 m/s²、转向率 ≤π/2 rad/s。
- UAV：半径 0.35 m、速度 ≤0.8 m/s、加速度 ≤0.8 m/s²；实际高度范围见 `safety.py`。
- `assets/scene.json` 的初始建模参数是历史描述，不覆盖现行 `safety.py` 和执行约束。
- 返回门槛为误差 <0.35 m、速度 <0.08 m/s，不意味着精确归零／完全静止。
- 图像有 1–3 个周期延迟及 5% 丢包；遥测仍理想。不能使用未来真实观测。

UGV 显示支架从 1.45 m 对齐至原碰撞体 1.4 m；采用 `ugv_collision_aligned_v2.glb`，旧资产保留。训练图像未为这项显示修正重采，相机位置与规划几何未变。

```bash
# 神经规划与审计
bash scripts/evaluate_v8.sh my_v8_demo
# 规则基线，会调用 A*
python whole_aircraft_demo.py --name my_rule_demo
# 重建几何到 generated_scene/assets，不覆盖发布资产
python build_scene.py
```

`whole_aircraft_tasks.py` 会重新构造并写入任务文件，只应在独立实验副本中执行。改变几何／任务后需重采示范与验证，不能沿用旧结果。`archive/scene_v1/validate_scene.py` 使用早期安全参数，保留作历史参考，不作为 V8 通过标准。
