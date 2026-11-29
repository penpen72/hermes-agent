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
| 外觀標準 | 寫實、像正常且自然的人。角色參考 `ref.jpg` 的女性：棕色包頭、空氣瀏海、乾燥玫瑰色運動內衣、深灰高腰緊身褲、赤腳 |
| 表情 | **輕微的閉嘴微笑**，不用比照參考照片的露齒笑 |
| 最重要的部位 | **臉部精細度、髮型、眼神**（使用者說「影響遊戲的賣相」） |
| 嘴巴 | 使用者要求**小一點**（`mhlib.MOUTH_SMALL`） |
| 動作 | 每個動作都要正常。使用者特別抓過「腳多一節關節」的問題，已修正（見第 6 節） |
| 骨架格式 | MediaPipe Pose 33 點；比對方式是關節角度（2D 畫面平面） |
| 效能預算 | 使用者選了「手機／大量同屏」。但目前先求寫實，減面和烘焙還沒做 |

## 2. 目前狀態

成品圖在 `renders/`：
- `final_angles.png`：六個角度。
- `final_poses.png`：山式、樹式、戰士二式、三角式、下犬式（側面與 45°）。
- `kp_sheet.png`：MediaPipe 33 點疊圖。綠色是骨架標準答案，桃紅色是 MediaPipe 實際偵測。
- 臉部特寫 `final_face.png` 含參考照片對照，不放進 repo，由 `cmd_final2.py` 和 `make_sheets.py` 在本機產生。

角色的組成：
- **身體**：MakeHuman 基礎網格（CC0，13k 頂點）。體型目標為年輕亞洲女性，另外調整了身高、胸型、膝圍、大腿圍、頸長。
- **骨架**：MakeHuman 標準骨架，163 根骨頭，含手指、腳趾、臉部。蒙皮權重是 MakeHuman 原生的，加上保持體積與修正平滑（Corrective Smooth）。
- **臉型**：全部用 MakeHuman 的臉部目標調整（`mhlib.DEFAULT_TARGETS`，參數在 `mhlib.py` 開頭），不再拉伸成照片的比例（`LIKENESS = False`）。
  - 輪廓：**飽滿的鵝蛋臉**。顴骨和太陽穴收窄（`CHEEKBONE_NARROW`）、頭型偏橢圓（`FACE_OVAL`、`FACE_ROUND`）、較年輕柔和（`FACE_YOUNG`）、臉部脂肪只減一點（`FACE_SLIM = 0.3`）。下半臉用 `slim_jaw` 補寬 5%（`JAW_NARROW = -0.05`，負值是變飽滿）。`V_LINE`、`CHEEK_SLIM`、`NECK_SLIM` 都歸零：先前把臉做成倒三角（V 臉、瘦頰、細脖子），用 `face_align.py` 對齊參考照片後才發現下半臉比參考窄很多，整張臉不像真人。
  - 五官：眼睛略放大（`EYE_SCALE = 0.9`，`EYE_ROUND = 0`；再圓會變成瞪眼）、雙眼皮摺痕（`EYE_FOLD`，超過約 0.6 會破面）、中臉縮短（`MIDFACE_SHORT`）、嘴巴縮小（`MOUTH_SMALL`）、嘴角自然上揚（`MOUTH_CORNERS_UP`）、耳朵縮小並完全貼近頭部。
  - 照片對齊層（`face_fit.json`）保留但關閉（`face_fit.STRENGTH = 0`）。參考照片是大笑的臉，把它的輪廓套到放鬆的臉上，臉頰會變成下垂的贅肉。
- **臉部膚色與妝感**（`mhface.py`，參數在檔案開頭）：**不使用照片**。
  - 皮膚是 MakeHuman 貼圖，臉部往平均膚色拉平 60%（`SKIN_EVEN`），色調依參考照片量測後調整（`SKIN_TINT`；用 `face_tone.py` 量，下巴的綠／紅、藍／紅比例和參考照片相差不到 1%）。
  - 分區上色：嘴唇（珊瑚粉、較濕潤）、腮紅與鼻尖、眼周、眉粉、沿上睫毛根部的深棕眼線（`lash_line`）。
  - 光澤分區（`gloss_zone`）：鼻樑、鼻尖、額頭中央、顴骨上方、下巴的粗糙度較低，比較像真實皮膚的油光。
- **眉毛**（`mhface.make_brows`，參數 `BROW`）：參數化的韓式平眉，每側約 1050 根細毛，眉頭的毛往上長、眉身往外順、眉尾略往下。位置和長度用 `face_metrics.py` 對過參考照片（眉到眼的距離誤差 1%）。
- **眼睛**（`mhface.eyeball_material`、`add_cornea`）：
  - MakeHuman 高精度眼球本來就有內外兩層。內層：虹膜改成深棕、不反光；眼白提亮。**瞳孔也算進「不反光」的範圍**（材質用飽和度找虹膜，黑色瞳孔飽和度是 0，曾被當成眼白而帶上一層灰色反光，眼睛看起來混濁無神）。
  - 外層當作濕潤的角膜（只有菲涅耳反射）。
  - 攝影機左上方有一盞只產生反射的小燈（`EyeLight`，跟著攝影機，偏離鏡頭軸約 20°），在虹膜十點鐘方向形成清楚的小亮點。放在鏡頭軸上時，亮點會正好蓋住瞳孔。
  - 下睫毛大幅淡化，上睫毛加濃。
- **嘴**：閉嘴時唇縫後方有一條深玫瑰色的內襯（物件 `MouthInner`），唇縫不會是黑線。**之後要做張嘴表情時，要把它隱藏。**
- **表情**（`mhpose.smile`）：
  - 微笑強度 `SMILE_AMOUNT = 0.4`，閉嘴；加上嘴角上揚的臉型，靜止時就帶一點笑意。
  - 上眼瞼放鬆 0.2 mm、下眼瞼上提 0.8 mm（`EYES`）。
  - **封唇校正**（`calibrate_lip_seal`）：下巴合上 1–2°，讓正面看不到牙齒。
- **毛髮**：全部是 Blender hair curves，材質是 Principled Hair（`HAIR_MELANIN`、`HAIR_REDNESS`；瀏海和臉旁髮絲用 `THIN_HAIR`）。
  - 髮色是栗棕色（`HAIR_MELANIN = 0.64`）。
  - **頭皮底層**（`mhlib.scalp_cap`，物件名稱仍是 `Hair`）：直接複製髮際線內的身體網格面，浮在皮膚上 1.2 mm，顏色是「陰影裡的髮色」，邊緣 6 mm 內漸漸變透明。髮際線的範圍取自 MakeHuman 馬尾網格的覆蓋範圍，後頸另外定義（`NAPE_DROP`），耳朵排除。原本的馬尾網格太粗，不適合當底層：面的中間會沉到皮膚底下、後腦有馬尾留下的破洞、往下蓋到脖子、部分面的法線朝內。
  - 頭頂與後腦：約 3.9 萬根，髮根在底層上，往包頭方向梳並逐漸蓬起，頭頂較蓬；其中三成只長在髮際線內 1 cm（前額、鬢角、後頸都有），讓髮際線密而柔和。
  - **空氣瀏海**（`make_curve_bangs`）：髮根在前額髮際線後方約 1 cm 的一條頭皮上（`FRINGE`；往後梳的頭髮在中段讓出這條，往太陽穴漸漸不讓），越過髮際線後貼著臉垂下。中段（|x| < 3.4 cm）是稀疏透膚的細束，長到眉毛，中間留一道小縫；兩側的髮束越往外越長、往外撥，蓋過額角，最外側垂到顴骨。髮絲的路徑用「繞頭部垂直軸的方位角＋高度」描述（`_face_polar`），所以能沿著額頭繞到太陽穴而不會離開頭部。
  - **臉旁修飾髮絲**（`make_side_wisps`）：每側 3 束，從鬢角髮際線貼著皮膚長出，沿太陽穴和顴骨往下，顴骨以下幾乎垂直懸垂，不跟著下顎往內收。之前讓它沿著臉頰走，結果把下顎勾出一條線，臉看起來很重。
  - 包頭：髮絲盤繞成髮髻。細碎毛髮只留在頭頂和後腦。
- **服裝**：
  - 由身體表面裁切出來的殼，會跟著骨架變形，邊緣收回貼著皮膚。
  - 運動內衣是 U 形領口，肩帶是獨立的帶狀網格，背後是工字背。
  - 緊身褲是高腰、單層，腰頭的接縫用材質表現；有針織凹凸和柔光。
  - 衣服底下的身體網格會被遮罩隱藏（`hide_under_clothes`），擺姿勢時不會穿模。
- **燈光**（`mhlib.studio_lighting`）：
  - Poly Haven 的 `monochrome_studio_03` 攝影棚 HDRI 當補光（強度 0.28）。
  - 美顏式打光（`PORTRAIT_LIGHTS`）：一盞大面積柔光主燈在攝影機左上方不遠處（`KEY_WATTS = 54`），另一側有補光。主燈太偏側面時，半邊臉頰的陰影會讓皮膚看起來髒、有斑。
  - 色彩管理用 **Standard**。Filmic 會讓膚色發灰、沒有血色；Standard 的對比和飽和度比較像照片。

## 3. 環境（一次設定）

```bash
cd yoga_character
./setup_env.sh          # apt: blender 4.0.2、xvfb、libgles2；numpy for Blender；MCP for Blender；MakeHuman 資料；HDRI；MediaPipe
./start_blender.sh      # 在背景啟動 Blender（Xvfb），addon 伺服器在 localhost:9876；可重複執行
python3 send.py cmd_rebuild.py   # 從零重建角色，約 5 秒
```

**參考照片不在 repo 裡**：照片中是真人，照片和從照片衍生的資料不推上 GitHub。
- **重建角色不需要照片**。
- 只有跟參考照片比較的工具需要它：`face_metrics.py`、`face_outline.py`、`face_sheet.py`、`quick_sheet.py`、`make_sheets.py` 的臉部對照，以及重新做照片對齊（`cmd_fititer.py`）。
- 需要時向使用者索取參考圖（原檔名 `12087.jpg`，1048×1562，全身正面照），放到 `yoga_character/ref.jpg`，再執行：
  `uv run --with pillow --with numpy --with scipy python prepare_reference.py`

注意事項：
- **download.blender.org 被網路政策擋住**，所以用 Ubuntu 套件的 Blender 4.0.2。
  - 這個版本沒有 OpenImageDenoise，所以算圖不能開降噪，MCP 的 `look(shading="rendered")` 也不能用；`look` 的其他模式可以用。
  - 要用 Blender 4.2 以上（MPFB2 外掛要求）時，需要放行該網域。
- MCP 工具裡的 `get_addon_status` 會報錯：從 GitHub clone 的原始碼少了打包時才產生的 `blender_mcp/config.py`。其他 MCP 工具（`execute_blender_code`、`look`、`search_assets`、`import_asset`）都正常。
- 雲端容器在 session 之間可能會重啟，Blender 會被關掉。重跑 `./start_blender.sh` 再 `cmd_rebuild.py` 即可，角色完全由腳本產生。
- `send.py` 會等 Blender 跑完才返回，預設逾時 3600 秒，第二個參數可以改。算整套成品圖（`cmd_final2.py`）約 25 分鐘，建議放背景執行。
- 有頭髮的臉部特寫每張要 1–4 分鐘。`cmd_facequick.py` 和 `cmd_faceaudit.py` 的 `FAST = True` 會暫時隱藏頭頂和包頭的髮絲，快很多，適合反覆調臉。
- 想用 MCP 工具直接操作時，先執行 `cmd_init.py` 把工作資料夾加進 Blender 的 `sys.path`，就可以 `import mhlib, mhface, mhpose, mpskel`。

## 4. 檔案說明

| 檔案 | 作用 |
|---|---|
| `mhlib.py` | **建模主程式**。`build_full()` 完成身體、骨架、眼、睫毛、眉、牙、舌、頭髮、衣服、材質、遮罩。也有燈光（`studio_lighting`）和算圖工具（`shot`、`head_point`）。臉型的參數在檔案開頭（`EYE_SCALE`、`FACE_SLIM`、`MOUTH_SMALL` 等） |
| `mhface.py` | **臉部質感**：膚色分區（`skin_zones`、`skin_shading`）、眼球與角膜材質、睫毛、嘴內襯。可調參數都在檔案開頭 |
| `mhpose.py` | **姿勢引擎**。四肢 IK（`ik`，扭轉骨鎖定）、方向（`set_dirs`）、轉動（`twist`）、朝向（`aim`）、腳掌平貼（`flat_foot`）、手指放鬆（`relax_hands`）、表情（`smile`、`EYES`、`calibrate_lip_seal`）、落地（`ground`）。`POSES` 裡有山式、樹式、戰士二式、三角式、下犬式 |
| `mpskel.py` | MediaPipe 33 點骨架：建立（`build`）、讀取（`landmarks`）、角度（`joint_angles`）、匯出（`export_pose`）、從照片或影片重定向（`retarget`） |
| `face_fit.py`、`face_fit.json` | 照片臉型對齊：MediaPipe 臉部 478 點加 RBF 變形層。**目前關閉**（`STRENGTH = 0`），想恢復照片相似度時調高 |
| `pose_judge.py` | 遊戲端判定的參考實作（純 Python）。會處理 MediaPipe 左右手腳對調的問題 |
| `yogalib.py` | 第一代管狀模型的舊程式。目前**只用到其中的 `setup_scene()`**（攝影機、燈、合成背景） |
| `cmd_*.py` | 透過 `send.py` 送進 Blender 執行的指令，路徑用 `@@WS@@` 佔位 |
| `cmd_rebuild.py` | 重建角色，並跑封唇校正 |
| `cmd_shapelab.py`、`shapelab.json` → `lab_sheet.py`、`lab_ref_sheet.py` | **臉部實驗台**：一次重建並算出多個變體（增減 MakeHuman 目標、改模組參數、隱藏物件、指定視角），排成對照表。調臉型、眼型、妝感都用它 |
| `face_tone.py` | 用臉部特徵點取樣算圖的膚色，跟參考照片比較 |
| `cmd_facequick.py` → `quick_sheet.py` | 快速臉部檢查：正面與 35°，並印出臉頰、額頭、下巴的實際膚色 |
| `cmd_faceaudit.py` → `face_sheet.py` | 完整臉部檢查：正面、35°、眼部特寫、嘴部特寫 |
| `face_metrics.py`、`face_outline.py` | 用 MediaPipe 臉部特徵點量臉部比例和輪廓寬度，跟參考照片逐項比較 |
| `face_align.py` | **把參考照片和算圖縮放到瞳孔重合**，並排、左右各半拼接、50% 疊圖。輪廓和五官位置差在哪裡一眼就看得出來；調臉型時先看這張，再看數字 |
| `cmd_final2.py` → `make_sheets.py` | 算六個角度、五個姿勢和臉部特寫，存 `character_yoga.blend`，再組總覽圖 |
| `cmd_skel.py` → `mpenv/detect.py` → `make_reference.py` → `test_judge.py` | 產生並驗證瑜伽標準答案 `yoga_reference.json` |
| `cmd_fititer.py` | 照片臉型對齊一輪（`MODE="solve"` 會新增一層，`"measure"` 只量 NME） |
| `cmd_face2.py`、`cmd_hairlook.py`、`cmd_poseaudit.py`、`cmd_realaudit.py` | 較舊的檢查算圖（近距離鏡頭），仍可使用 |
| `prepare_reference.py` | 由 `ref.jpg` 產生去光圖、細節圖、臉部裁切和特徵點，這些檔案不進 repo |
| `legacy/` | 第一代管狀模型的程式（已被取代，僅供參考） |

## 5. 建模流程（`mhlib.build_full`）

1. 套用 MakeHuman 目標（體型與臉型），接著 `warp_face` 調整鼻、嘴、下巴的垂直位置。
2. 建立身體網格和 163 骨骨架，套上 MakeHuman 原生權重。
3. 依 `.mhclo` 擬合眼睛（加角膜材質）、睫毛、牙齒、舌頭、馬尾網格，並綁上骨架。眉毛是直接長在皮膚上的髮絲（`mhface.make_brows`）。馬尾網格只用來決定髮際線範圍，之後被 `scalp_cap` 換成貼合頭皮的底層。
4. 臉部遮罩（`mhface.skin_zones`）和嘴內襯。
5. 毛髮：眉毛、包頭、頭頂梳理、細碎毛、瀏海、修飾髮絲、髮髻。
6. 服裝：內衣、肩帶、緊身褲，之後隱藏衣服底下的身體、加上修正平滑。
7. 材質：`realism_materials()`（毛孔、粗糙度、AO、布料），再 `mhface.skin_shading()`（膚色分區）。
8. 由 `cmd_rebuild.py` 呼叫：場景、燈光、封唇校正。

## 6. 踩過的坑（接手時要避免）

- **「腳多一節」**：MakeHuman 的大腿、小腿、上臂、前臂各有一根扭轉骨（`*02`）。IK 若讓它們也彎，肢體中段就會折一下。`mhpose.ik()` 已經把扭轉骨的 IK 鎖住；新寫的姿勢一律要經過 `ik()`。
- **MediaPipe 會把左右手腳標反**：三角式和戰士二式在示範算圖上都發生過。判定時要同時試對調和不對調的組合（`pose_judge` 已處理）。
- **3D 角度不可靠**：單張影像的 3D 角度誤差 12–26°，2D 只有 2–7°，所以標準答案用 2D。
- **不要把照片的顏色投影到臉上**：原圖的臉只有約 130 像素寬，而且帶著光影。投影後鼻樑兩側、眉毛周圍會出現暗斑。`mhlib.PHOTO_DETAIL` 保留了這條路但預設關閉。
- **臉看起來又平又圓，多半是燈光問題**：用 `face_metrics.py` 量過，比例和輪廓都跟參考照片接近時，臉仍然顯得圓胖，原因是只用 HDRI 的光線太平均。加了主光才有立體感。先量再改臉型。
- **近距離鏡頭會讓臉變形**：臉部特寫要從 2 m 以上用長焦拍（`cmd_faceaudit.py` 的作法），不要用 85 mm 在 0.5 m 拍。
- **連續新增 mesh 屬性會讓先前拿到的屬性參照失效**：先全部建立，再用名稱重新取得（見 `mhface.skin_zones`）。
- **修正平滑會抹掉臉部的小變形**：之後如果把修正平滑的強度調高，要留意表情。
- **Blender 會快取已載入的模組**：`cmd_rebuild.py` 和 `cmd_shapelab.py` 會 reload `mhface`、`mhlib`、`mhpose`；自己寫指令時要記得 reload。
- **Blender 4.0 的細分曲面遇到游離邊線會隨機死結**（重建或算圖中途卡住，CPU 掉到 0%，沒有輸出；曾讓整套成品算圖卡了一個多小時）。
  - 原因：Subdivision Surface 處理「沒有面的邊」時，會在持有鎖的情況下用多執行緒建表，執行緒偷到同一個迴圈的另一項工作後再去拿同一把鎖。用 gdb 看得到：持有鎖的執行緒自己也在等這把鎖。
  - 游離邊線的來源是衣服底下的遮罩（Mask modifier，在細分之前）：一條邊的兩端都保留、兩側的面卻都被遮掉時，那條邊就變成游離邊線。
  - 對策：`mhlib._mask_without_loose_edges` 調整遮罩範圍，讓遮罩不留下游離邊線；`cmd_rebuild.py` 每次重建都會印出 `loose_edges_before_subsurf()` 的結果，**必須是 `{}`**。之後新增任何帶細分曲面的網格都要通過這項檢查。
  - 萬一還是卡住：`kill -USR1 <blender pid>` 會把 Python 堆疊寫到 `blender_stacks.log`，`gdb -p <pid> -batch -ex "info threads"` 可以看各執行緒在等什麼，然後殺掉 Blender 重新 `./start_blender.sh`。
- **從頭外往內打的定位射線要檢查打到哪裡**：瀏海髮根用射線找頭皮底層的表面。髮際線左右差 1–2°，射線從底層前緣旁邊擦過時，會穿過整個頭打到後腦勺，髮絲就橫穿頭部（表現為額角缺一塊瀏海、太陽穴伸出鐵絲般的直線）。現在只接受緊鄰皮膚點的命中，髮際線也改成左右分開量（`_hairline_deg(..., side)`）。
- **角度條件要限定在它有意義的範圍**：「前額髮際線後方幾度內不長往後梳的頭髮」這條規則用矢狀面角度判斷，但後腦下半部的角度是負的，也符合條件，結果後頸一整片沒有髮絲（深色底層蓋著時不明顯）。規則現在只套用在頭的前半部。
- **每個角度都要看**：上面兩個問題和後腦的破洞，都是只看正面和 3/4 側面時漏掉的。改頭髮後至少看正面、側面、斜後方、正後方。
- **先量再改**：眉毛高度、眼睛大小、膚色都曾經憑感覺調錯方向。`face_metrics.py` 和 `face_tone.py` 幾秒就能給出跟參考照片的差距。
- **臉旁髮絲不要貼著臉頰走**，會把下顎輪廓勾得很重（見上面毛髮的說明）。
- **迭代式的評估很慢**：每次 depsgraph 更新都要重算整個角色。封唇用二分搜尋，並暫時關掉細分曲面，0.3 秒就完成。

## 7. 驗證數據

臉部比例（`face_metrics.py`，以瞳距為單位，對象是最終正面特寫）：

| 項目 | 參考照片 | 角色 | 說明 |
|---|---|---|---|
| 眼寬 | 0.413 | 0.416 | 相同 |
| 眼睛張開高度 | 0.132 | 0.132 | 相同 |
| 虹膜直徑 | 0.200 | 0.199 | 相同 |
| 鼻寬 | 0.571 | 0.544 | −5% |
| 眼到嘴 | 1.035 | 1.033 | 相同 |
| 嘴到下巴 | 0.695 | 0.653 | −6% |
| 嘴寬 | 0.988 | 0.710 | 參考照片在大笑；使用者要求嘴巴小一點 |
| 臉寬（顴骨） | 2.229 | 2.232 | 相同 |
| 下顎寬 | 1.698 | 1.639 | −3%，刻意略窄 |
| 眉到眼 | 0.355 | 0.291 | −18%；參考照片的眉毛被瀏海遮住一部分，這項偵測不太可靠 |

每次跑完整流程（`cmd_final2.py`、`make_sheets.py`、`face_metrics.py fin_face_0.png`）可以重新量。

其他：
- 封唇：下巴合 1–2°，正面看得到牙齒的光線降到 0 條。
- 姿勢判定（`test_judge.py`）：每張示範算圖都只通過自己的標準答案。對角線 98–100 分，其他姿勢最高 57 分，詳見 `README_yoga_skeleton.md`。這份標準答案是臉部調整前產生的；姿勢沒有改，所以沒有重跑。
- 重定向來回誤差：平均 0.6–5°。

## 8. 已知問題與建議的下一步（依使用者在意的順序）

1. **臉部**：
   - 臉部貼圖解析度低（臉在 2048 貼圖上只有約 250 像素寬），極近距離會糊。可以另外畫或烘焙一張高解析度的臉部貼圖。
   - 眼線是頂點遮罩，寬度受網格密度限制；要更細緻可以改成畫在貼圖上。
   - 現在的臉是「自然、好看的年輕亞洲女性」，輪廓和五官比例對過參考照片，但不是照片裡那個人的長相。
   - 下巴底下偏飽滿，側面看有一點雙下巴的感覺；可以試 `chin-jaw-drop`、`chin-height` 這類目標。
2. **髮型**：
   - 瀏海兩側上緣（額角）各有一塊較深的區域，是側邊髮束的髮根和往後梳的頭髮重疊的地方。
   - 側面看，鬢角上方有一小道較淺的分線。
   - 瀏海的髮束還可以更有層次（真人的空氣瀏海有粗細不一的小束和微微內彎的髮尾）。
   - 包頭可以再鬆一點，加幾縷落髮。
3. **眼神**：
   - 睫毛是貼圖卡片，可以改成真實的睫毛髮絲（做法同眉毛）。
   - 可以加淚線和眼頭的細節。
4. **服裝**：
   - 內衣的形狀和參考照片還有差距：參考照片是寬 U 領、寬肩帶、底部有寬鬆緊帶。
   - 手臂舉高時，肩帶附近會有輕微拉扯。
5. **進遊戲（之後才做，使用者說先不用）**，three.js 需要：
   - 頭髮改成髮片（hair cards），curves 無法匯出。
   - 把膚色分區、AO、材質烘焙成貼圖（albedo、normal、roughness）。膚色分區已經是純材質運算，可以直接烘焙。
   - 角膜的小亮點在即時引擎裡要靠環境反射或直接畫進虹膜貼圖。
   - 身體減到約 1 萬面並做 LOD。
   - 匯出 glTF（.glb）。骨架可用 MakeHuman 精簡版，`dl/mpfb2/.../rigs/standard/rig.game_engine.json` 有 53 骨，命名與 Unreal 人偶相同。
   - 姿勢以動畫或 pose 匯出，示範角色就能在網頁上擺動作。
   - 判定的容許誤差要用真人玩家的影片校正。
