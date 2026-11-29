# 瑜伽遊戲角色：交接說明

接手者請先讀完這份文件，再讀 `README_yoga_skeleton.md`（骨架與姿勢比對的細節）。

## 1. 專案目標與使用者已確認的需求

使用者在做一款**網頁瑜伽遊戲**：
- 畫面上由這個角色示範動作。
- 遊戲用相機捕捉玩家，以**骨架比對**判斷玩家是否完成動作。
- 平台是**網頁 three.js**。但使用者明確說「先不用管遊戲的部分」，目前的重點是**把模型做得夠真實、正常**。

使用者陸續確認過的要求：

| 項目 | 決定 |
|---|---|
| 外觀標準 | 寫實。角色是參考圖 `ref.jpg` 的女性：棕色包頭、空氣瀏海、乾燥玫瑰色運動內衣、深灰高腰緊身褲、赤腳 |
| 表情 | **輕微的閉嘴微笑**，不用比照參考照片的露齒笑 |
| 最重要的部位 | **臉部精細度、髮型、眼神**（使用者說「影響遊戲的賣相」） |
| 動作 | 每個動作都要正常。使用者特別抓過「腳多一節關節」的問題，已修正（見第 6 節） |
| 骨架格式 | 由我選定：MediaPipe Pose 33 點；比對方式是關節角度（2D 畫面平面） |
| 效能預算 | 使用者選了「手機／大量同屏」。但目前先求寫實，減面和烘焙還沒做 |

## 2. 目前狀態（交接當下）

成品圖在 `renders/`：
- 臉部特寫（含參考照片對照）不放進 repo，由 `cmd_final2.py` 和 `make_sheets.py` 在本機產生。
- `final_angles.png`：六個角度。
- `final_poses.png`：山式、樹式、戰士二式、三角式、下犬式（側面與 45°）。
- `kp_sheet.png`：MediaPipe 33 點疊圖。綠色是骨架標準答案，桃紅色是 MediaPipe 實際偵測。

角色的組成：
- **身體**：MakeHuman 基礎網格（CC0，13k 頂點）。體型目標為年輕亞洲女性，另外調整了身高、胸型、膝圍、大腿圍、頸長。
- **骨架**：MakeHuman 標準骨架，163 根骨頭，含手指、腳趾、臉部。蒙皮權重是 MakeHuman 原生的，加上保持體積與修正平滑（Corrective Smooth）。
- **臉型**：
  - 先依照片比例調整下半臉（`warp_face`）。
  - 再用 MediaPipe 臉部 478 點對齊參考照片：2 層 RBF 變形，存在 `face_fit.json`。
  - 臉型誤差 NME 從 3.88% 降到 1.50%（以兩眼距離為單位）。
  - **眼睛周圍 14–30 mm 刻意不變形**，保持自然的眼型與大小。之前讓眼睛也參與對齊，結果變成大圓眼，看起來像受到驚嚇。
- **臉部膚色**：MakeHuman 皮膚貼圖，加上參考照片的高頻細節（`ref_detail.png`，60% 強度）。
  - 眼睛和嘴巴不使用照片，用 3D 的眼球、眼瞼、嘴唇。
  - 照片色調會依頸部膚色自動校正（`calibrate_face`）。
- **表情**（`mhpose.smile`）：
  - 微笑強度 `SMILE_AMOUNT = 0.4`。
  - 上眼瞼放鬆 1.1 mm、下眼瞼上提 0.7 mm（`EYES`），眼神比較柔和。
  - **封唇校正**（`calibrate_lip_seal`）：沒有表情時，嘴唇本來就微微張開。下巴會合上約 1°，讓正面看不到牙齒。
- **眼睛**：MakeHuman 高精度眼球，深棕虹膜，加上濕潤的角膜層（clearcoat）；睫毛加深加密。
- **毛髮**：全部是 Blender hair curves，材質是 Principled Hair（melanin 0.60、redness 0.55，暖棕色）。
  - 頭頂：約 3 萬根，往包頭方向梳，離頭皮有一點距離、頭頂比較蓬，分成一束一束並帶微波浪。
  - 包頭：髮絲盤繞成髮髻。
  - 空氣瀏海：22 束、中分、外側往兩邊撥，長度到眉毛。
  - 臉旁修飾髮絲：每側 4 束，垂到下顎，帶 S 形彎度。
  - 細碎毛髮：500 根。
  - 眉毛：每側 800 根，依原本眉毛貼圖的濃淡分布，眉頭往上長、眉尾往外順。
  - MakeHuman 的馬尾網格只當作深色的頭皮底層。
- **服裝**：
  - 由身體表面裁切出來的殼，會跟著骨架變形，邊緣收回貼著皮膚。
  - 運動內衣是 U 形領口，肩帶是獨立的帶狀網格，背後是工字背。
  - 緊身褲是高腰、單層，腰頭的接縫用材質表現；有針織凹凸和柔光。
  - 衣服底下的身體網格會被遮罩隱藏（`hide_under_clothes`），擺姿勢時不會穿模。
- **燈光**：Poly Haven 的 `monochrome_studio_03` 攝影棚 HDRI，攝影機看到的背景是淺灰色。色彩管理用 AgX。

## 3. 環境（一次設定）

**參考照片不在 repo 裡**：照片中是真人，照片和從照片衍生的臉部資料不推上 GitHub。請向使用者索取參考圖，放到 `yoga_character/ref.jpg`。使用者最初在對話中上傳過，檔名 `12087.jpg`，尺寸 1048×1562，是全身正面照。

```bash
cd yoga_character
# 先放好 ref.jpg
./setup_env.sh          # apt: blender 4.0.2、xvfb、libgles2；numpy for Blender；MCP for Blender；MakeHuman 資料；HDRI；MediaPipe
./start_blender.sh      # 在背景啟動 Blender（Xvfb），addon 伺服器在 localhost:9876；可重複執行
uv run --with pillow --with numpy --with scipy python prepare_reference.py   # 由 ref.jpg 產生去光圖、細節圖、臉部 478 點
python3 send.py cmd_rebuild.py   # 從零重建角色，約 1 分鐘
```

注意事項：
- **download.blender.org 被網路政策擋住**，所以用 Ubuntu 套件的 Blender 4.0.2。
  - 這個版本沒有 OpenImageDenoise，所以算圖不能開降噪，MCP 的 `look(shading="rendered")` 也不能用；`look` 的其他模式可以用。
  - 要開 Blender 4.2 以上（MPFB2 外掛要求）時，需要放行該網域。
- MCP 工具裡的 `get_addon_status` 會報錯：從 GitHub clone 的原始碼少了打包時才產生的 `blender_mcp/config.py`。其他 MCP 工具（`execute_blender_code`、`look`、`search_assets`、`import_asset`）都正常。
- 雲端容器在 session 之間可能會重啟，Blender 會被關掉。重跑 `./start_blender.sh` 再 `cmd_rebuild.py` 即可，角色完全由腳本產生。
- `send.py` 會等 Blender 跑完才返回，預設逾時 3600 秒。算整套成品圖（`cmd_final2.py`）約 20 分鐘，建議放背景執行。
- 想用 MCP 工具直接操作時，先執行 `cmd_init.py` 把工作資料夾加進 Blender 的 `sys.path`，就可以 `import mhlib, mhpose, mpskel`。

## 4. 檔案說明

| 檔案 | 作用 |
|---|---|
| `mhlib.py` | **建模主程式**。`build_full()` 完成身體、骨架、眼、睫毛、眉、牙、舌、頭髮、衣服、材質、照片投影、遮罩。也有燈光（`studio_lighting`）、臉色校正（`calibrate_face`）、算圖工具（`shot`、`head_point`）。注意：同名函式在檔案後段會被重新定義，例如 hairstyle v2 那段，**以最後的定義為準** |
| `mhpose.py` | **姿勢引擎**。四肢 IK（`ik`，扭轉骨鎖定）、方向（`set_dirs`）、轉動（`twist`）、朝向（`aim`）、腳掌平貼（`flat_foot`）、手指放鬆（`relax_hands`）、表情（`smile`、`EYES`、`calibrate_lip_seal`）、落地（`ground`）。`POSES` 裡有山式、樹式、戰士二式、三角式、下犬式 |
| `mpskel.py` | MediaPipe 33 點骨架：建立（`build`）、讀取（`landmarks`）、角度（`joint_angles`）、匯出（`export_pose`）、從照片或影片重定向（`retarget`） |
| `face_fit.py` | 臉型對齊：MediaPipe 臉部 478 點，加上 RBF 變形層 |
| `pose_judge.py` | 遊戲端判定的參考實作（純 Python）。會處理 MediaPipe 左右手腳對調的問題 |
| `yogalib.py` | 第一代管狀模型的舊程式。目前**只用到其中的 `setup_scene()`**（攝影機、輔助燈、合成背景） |
| `cmd_*.py` | 透過 `send.py` 送進 Blender 執行的指令，路徑用 `@@WS@@` 佔位 |
| `cmd_rebuild.py` | 重建角色，並跑封唇校正與臉色校正 |
| `cmd_final2.py` | 算六個角度、五個姿勢和臉部特寫，存 `character_yoga.blend`；之後執行 `make_sheets.py` 組總覽圖 |
| `cmd_fititer.py` | 臉型對齊一輪（`MODE="solve"` 會新增一層，`"measure"` 只量 NME） |
| `cmd_skel.py` → `mpenv/detect.py` → `make_reference.py` → `test_judge.py` | 產生並驗證瑜伽標準答案 `yoga_reference.json` |
| `cmd_face2.py`、`cmd_hairlook.py`、`cmd_poseaudit.py`、`cmd_realaudit.py` | 臉部、頭髮、各姿勢、細部的檢查算圖 |
| `ref.jpg`（不在 repo） | 使用者提供的參考圖，需另外取得 |
| `prepare_reference.py` | 由 `ref.jpg` 產生 `ref_delit.png`、`ref_detail.png`、`ref_face_crop.png`、`face_ref.json`、`det_ref.json`，這些檔案也不進 repo |
| `face_fit.json` | 臉型 RBF 變形層。刪掉它就回到未對齊的臉 |
| `legacy/` | 第一代管狀模型的程式（已被取代，僅供參考） |

## 5. 建模流程（`mhlib.build_full`）

1. 套用 MakeHuman 體型目標，接著 `warp_face`，再 `face_fit.apply_layers`（保護眼睛）。
2. 建立身體網格和 163 骨骨架，套上 MakeHuman 原生權重。
3. 照片投影：UV 與遮罩，眼睛和嘴巴排除。
4. 依 `.mhclo` 擬合眼睛、睫毛、牙齒、舌頭、眉毛卡片、馬尾網格，並綁上骨架。
5. 毛髮：包頭、頭頂梳理、細碎毛、瀏海、修飾髮絲、髮髻、眉毛。
6. 服裝：內衣、肩帶、緊身褲，之後隱藏衣服底下的身體、加上修正平滑、套用寫實材質。
7. 由 `cmd_rebuild.py` 呼叫：燈光、封唇校正、臉色校正。

## 6. 踩過的坑（接手時要避免）

- **「腳多一節」**：MakeHuman 的大腿、小腿、上臂、前臂各有一根扭轉骨（`*02`）。IK 若讓它們也彎，肢體中段就會折一下。`mhpose.ik()` 已經把扭轉骨的 IK 鎖住；新寫的姿勢一律要經過 `ik()`。
- **MediaPipe 會把左右手腳標反**：三角式和戰士二式在示範算圖上都發生過。判定時要同時試對調和不對調的組合（`pose_judge` 已處理）。
- **3D 角度不可靠**：單張影像的 3D 角度誤差 12–26°，2D 只有 2–7°，所以標準答案用 2D。
- **修正平滑會抹掉臉部的小變形**：之前笑容「沒效果」，真正的原因是 `reset()` 沒呼叫 `smile()`，已修好。之後如果把修正平滑的強度調高，要留意臉部。
- **Blender 會快取已載入的模組**：`mhlib` 內部用 `importlib.reload(face_fit)`；其他模組改了以後，`cmd_*.py` 裡要記得 reload。
- **迭代式的評估很慢**：每次 depsgraph 更新都要重算整個角色。封唇改成二分搜尋，並暫時關掉細分曲面，從超過 15 分鐘降到 0.3 秒。
- **照片投影只在正面有效**：側面是 MakeHuman 原本的臉形；鼻樑上有照片帶來的高光條紋。

## 7. 驗證數據

- 臉型 NME：3.88% → 1.50%，2 層變形，眼睛受保護。
- 封唇：下巴合 1.08°，正面看得到牙齒的光線從 9 條降到 0 條。
- 姿勢判定（`test_judge.py`）：每張示範算圖都只通過自己的標準答案。對角線 98–100 分，其他姿勢最高 57 分。交接前已用最新的姿勢重新產生，詳見 `README_yoga_skeleton.md`。
- 重定向來回誤差：平均 0.6–5°。

## 8. 已知問題與建議的下一步（依使用者在意的順序）

1. **臉部**：
   - 鼻樑的高光條紋：照片細節帶進來的。可以只對鼻樑區降低細節強度，或改用去高光後的細節圖。
   - 嘴唇顏色偏淡、唇線不明顯：可以在嘴唇區加粉色與光澤。
   - 側臉沒有照片資訊：可以用 MediaPipe 478 點建臉部遮罩，烘焙一張完整的臉部貼圖。
   - 想更進一步，可考慮用照片生成臉部的方法，例如有授權的 3D 人臉重建，或用 MCP 的 `generate_3d`（需要 API 金鑰）。
2. **髮型**：
   - 頭頂仍偏「梳得太服貼」，參考照片的頭頂比較蓬鬆，有自然分線。
   - 太陽穴和瀏海交界有時看得到一小塊深色頭皮底層。
   - 包頭可以再鬆一點，加幾縷落髮。
3. **眼神**：
   - 虹膜是 MakeHuman 的貼圖，偏紅棕、紋理較粗。可以換更細緻的虹膜貼圖、加上角膜凸起與淚線。
   - 睫毛是貼圖卡片，可以改成真實的睫毛髮絲（做法同眉毛）。
4. **服裝**：
   - 內衣的形狀和參考照片還有差距：參考照片是寬 U 領、寬肩帶、底部有寬鬆緊帶。
   - 手臂舉高時，肩帶附近會有輕微拉扯。
5. **進遊戲（之後才做，使用者說先不用）**，three.js 需要：
   - 頭髮改成髮片（hair cards），curves 無法匯出。
   - 把照片投影、AO、材質烘焙成貼圖（albedo、normal、roughness）。
   - 身體減到約 1 萬面並做 LOD。
   - 匯出 glTF（.glb）。骨架可用 MakeHuman 精簡版，`dl/mpfb2/.../rigs/standard/rig.game_engine.json` 有 53 骨，命名與 Unreal 人偶相同。
   - 姿勢以動畫或 pose 匯出，示範角色就能在網頁上擺動作。
   - 判定的容許誤差要用真人玩家的影片校正。
