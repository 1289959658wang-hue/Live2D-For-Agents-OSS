# PSD 模型源文件目录 (`psd/`)

本目录用于存放本地角色模型的分层 `.psd` 源文件（`*.psd` 已默认加入 `.gitignore`，不包含任何私有角色模型资产）。

---

## 新模型 PSD 规范

1. **命名建议**：`<角色ID>_Studio_v<版本>_<宽>x<高>.psd`（例如 `MyChar_Studio_v1_5760x8448.psd`）。
2. **自然分层与完整遮挡补画（严禁硬切）**：
   - 每个部件沿自然轮廓线分层（刘海、侧发、后发按发束逐片拆分）。
   - 被遮挡区域（刘海下的完整额头与脸底、从头顶生长的完整后发、伸入领口与下巴后的完整脖颈圆柱、连续后领圈）**必须完整补画**，避免大角度转头或物理飘动时穿帮。
3. **剪贴蒙版与正片叠底阴影**：
   - 腮红、`bangs_shadow_mul`（`Multiply` 正片叠底）开启 `clipping` 挂载在 `face_base` 之上；
   - `neck_shadow`（`Multiply` 正片叠底）开启 `clipping` 挂载在 `neck` 之上；
   - 虹膜/瞳孔/高光挂载在各自 `eye_L/R_sclera` 眼白之上；
   - 牙齿/舌头挂载在 `mouth_interior` 口腔底之上。
4. **入库质检**：使用 `.agents/skills/l2a-model-pipeline/scripts/audit_psd_layers.py` 在 `#FF00FF` 品红底上做孤立图层边缘质检与原画叠图校验。
