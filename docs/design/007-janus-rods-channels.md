# 007: 流路の中の棒状ヤヌス粒子（ソフトマター／アクティブマター）

- 状態: 実装済み・検証済み
- 作成日: 2026-11-27
- 教科書: `docs/textbook/tex/chapters/03-soft-matter/01-janus-rods-in-channels.tex`
- 実装（層ごと）:
  - `src/physlab/domain/softmatter/{rod,icep,channel,swimmer}.py`
  - `src/physlab/numerics/{stokes,grid}.py`
  - `src/physlab/application/softmatter/{environment,rods,single_particle,experiments}.py`
  - `src/physlab/infrastructure/rendering/softmatter/{basics,channel,compare}.py`
  - `src/physlab/presentation/commands/softmatter/{janus_basics,janus_channel,janus_compare}.py`
- 実行: `uv run physlab run janus-basics` / `janus-channel` / `janus-compare`

## 1. 目的

交流電場で自己推進する棒状ヤヌス粒子を、S 字・T 字の流路に多数流したときの振る舞いを見る。
成功の条件: (1) 1 粒子の理論と数値が一致する、(2) 流路の形・推進の有無・金属の付け方で
挙動が変わる様子が動画と数値で比較できる、(3) 研究の実測値（泳ぐ速さなど）を引数で入れ替えられる。

## 2. 物理モデル

観察面（x, y）の 2 次元。過減衰（Re ≈ 1e-4）。棒 i の重心 r、長軸の角 θ（p = (cos θ, sin θ)）:

- 並進: dr/dt = u(r) + U n + M_∥ F_∥ p + M_⊥ F_⊥ + 雑音、n = 回転行列(α) p
- 回転: dθ/dt = Ω_Jeffery(∇u, θ) + M_r τ + 雑音
- M = D / kT。D は Tirado らの短円柱の式（Besseling ら arXiv:1406.4985 の引用による）
- 雑音: 軸方向 √(2 D_∥ dt)、垂直方向 √(2 D_⊥ dt)、回転 √(2 D_r dt)
- Jeffery: dθ/dt = ω/2 + β(−e_xx sin 2θ + e_xy cos 2θ)、β = (p²−1)/(p²+1)（円柱の p をそのまま使う近似）
- 背景流: ストークス方程式 η∇²u = ∇p, ∇·u = 0。入口で放物線の流速、出口で圧力指定、壁ですべりなし
- 接触: 棒は軸の線分（長さ L − d）から d/2 以内の形。重なりに比例する斥力。
  棒どうしは 2 本の線分の最短距離で 1 組の力、壁とは軸上の点（間隔 d/2）ごとに力
- 推進の速さ: 自由なパラメータ。参考の目安は球の ICEP 式（Gangwal ら 2008 の式 (1)）に
  実測の係数 0.09 をかけたもの（棒の式ではない）

**無視するもの**: 流体力学的相互作用、双極子相互作用、電場の配向トルク、面外の向き、
電極近傍の電気浸透流、粒子による流れの変化、壁の電気的な相互作用。教科書の章に同じ一覧を載せる。

### 流路の形（長さは µm。内部は m）

| 名前 | 中心線 | 幅 | 入口 / 出口 | 箱 x, y |
|---|---|---|---|---|
| `straight` | (−20,0)→(260,0) | 40 | left / right | 0..240, −30..30 |
| `s` | 水平 → 右の半円（R35）→ 水平（逆向き）→ 左の半円（R35）→ 水平 | 40 | left / right | 0..180, −30..170 |
| `t` | 下からの幹 (0,−140)→(0,0) と横棒 (−140,0)→(140,0) | 40 | bottom / left・right | −110..110, −110..30 |

## 3. 数値手法

- ストークス: 千鳥格子（MAC）の差分で疎な連立方程式を組み、`scipy.sparse.linalg.spsolve` で解く。
  格子幅 1.25 µm（幅の 1/32）。階段状の壁になる（曲線部は 1 次精度）。
- T 字の分岐の流量比: 同じ出口圧の解と、出口圧の差だけで流れる解を**線形に重ね合わせる**
  （ストークス方程式が線形なので可能）。
- 壁までの距離: 0.25 µm の格子で「W/2 −（中心線までの距離）」を計算する。直線と曲がりでは厳密。
  分岐の内側の角だけは小さく出るので、距離変換（`scipy.ndimage`）の値で補う。
- 粒子: オイラー・丸山法（1 次、確率微分方程式）。dt = 5 ms。
  接触の硬さは「緩和の速さ」κ = M_∥ k = 60 /s で指定する。
  安定性の見積もり: 軸上の 5 点が同時に壁に触れると κ_eff = 5 × 60 × (M_⊥/M_∥) ≈ 250 /s、
  κ_eff dt ≈ 1.3 < 2。重なりの大きさは U/κ ≈ 0.25 µm（U = 15 µm/s、直径の 1/8）。
- 近傍探索: 毎ステップ、重心の距離が L 以内の組を `scipy.spatial.cKDTree.query_pairs` で列挙し、
  線分どうしの最短距離を計算する。
- 1 粒子の検証には `numerics/integrators.py` の RK4 を使う。

## 4. パラメータと入出力

| 名前 | 既定値 | 意味 |
|---|---|---|
| 長さ L / 直径 d | 6 µm / 2 µm | 棒の大きさ |
| η / T | 1.0 mPa s / 298 K | 水 |
| 泳ぐ速さ U | 15 µm/s（`--speed`） | 0 で電場オフ |
| 推進の角 α | 90°（`--alpha-deg`） | 90 = 側面に金属、0 = 端に金属 |
| 平均流速 | 15 µm/s（`--flow`） | 流路の入口の平均 |
| 注入の速さ | 4 /s（`--rate`） | 入口から入る本数 |
| 注入の位置 | 入口の辺から 40 µm 内側 | 入口の辺ちょうどだと、泳ぐ粒子がすぐ戻ってしまう |
| 最大本数 | 500（`--max-particles`） | |
| 時間 | 120 s（`--duration`） | |
| 電場を入れる時刻 | 0 s（`--field-on`） | それ以前は U = 0 |
| 右の出口の流量比 | 0.5（`--right-share`） | T 字のみ |
| 乱数の種 | 0（`--seed`） | |

出力: `outputs/softmatter/` に動画（時間は**早送り倍率を画面に表示**）、`outputs/figures/` に教科書の図。

## 5. 可視化

- 流れ: 速さの濃淡と流線。
- 粒子: 棒を線で描き、金属の側を濃く、誘電体の側を薄くする（誘電体の側へ泳ぐ）。
- 動画の右: 出口ごとの累積本数と、壁ぎわの本数の割合の時間変化。
- 教科書の図: `janus-icep`, `janus-jeffery`, `janus-poiseuille`, `janus-msd`（1 粒子）、
  `janus-flow`（流れ）、`janus-snapshots`, `janus-walls`, `janus-split`（比較）。
  比較の図は多粒子の計算なので作るのに時間がかかる（テストでは時間を短くして走らせる）。

## 6. 検証方法

| 項目 | 照合先 | テスト |
|---|---|---|
| ICEP の速さ | Gangwal らの値（R=2.85 µm, 300 V/cm, k=0.09 で約 23 µm/s） | domain |
| 周波数依存 | ωτ=1 で半分 | domain |
| 拡散係数 | p=3 の値（手計算）、p→大で D_∥/D_⊥→2 | domain |
| Jeffery | 周期 2π(r+1/r)/γ̇、解析解 tan θ = −tan(r t')/r | application |
| ポアズイユ流の泳ぎ | 保存量 H の一定、H<2 でスイング / H>2 でタンブリング | application |
| ブラウン運動＋推進 | MSD = 2(D_∥+D_⊥)t + 2U²τ²(t/τ−1+e^{−t/τ})、自由空間の多数粒子 | application |
| ストークス | 直線流路で放物線（格子を細かくすると誤差が減る）、流量保存、T の対称な分岐は 50:50 | numerics |
| 接触 | 壁を突き抜けない（最大の重なりが d/2 未満） | application |
| 収支 | 注入 = 存在 + 退出 | application |
| 受動粒子 | T 字の分かれ方が流量比に近い（統計的な幅で） | application |

## 7. 結果・知見

[knowledge/active-rods.md](../knowledge/active-rods.md) に記録。

## 8. 未解決・次にやること

- 流体力学的相互作用（Rotne–Prager、ストークス動力学）
- 双極子相互作用（鎖・クラスター形成）
- 3 次元化と電場による配向
