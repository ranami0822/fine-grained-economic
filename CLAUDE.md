# fine-grained-economic：研究の進め方（このリポジトリの規約）

インテントモデル型の経済と、嘘つき対策の研究。計画の全文は `research/` 以下の各段階の plan.md に分けてある。
これは調査だけでなく研究である。事実を集めて終わらず、考察と思考を書く。

## 書き分けのルール
1. **事実**：確かめたことだけ。必ず出典（URL）を付ける。確認できなかったことは「未確認」と書く。
2. **考察・仮説**：「考察」「仮説」と明記する。事実のように書かない。
3. **シミュレーション結果**：事実とも考察とも別の節に置く。コミット hash・seed・パラメータを併記する。
4. 同じ段落に事実と考察を混ぜない。
5. 各段階の最初に「仮説」を書く。結果が仮説と違っても消さず、「結果と照合」欄に追記する。
6. 各段階の終わりに「考察」節を書く。次の5点を含める：結果の解釈／予想と違った点の理由の仮説／結果が成り立たない条件／設計への示唆／次の問い。
7. 論文・資料は `research/references.md` に載せ、実在確認の状況（verified / partial / 未確認）を必ず付ける。実在を確かめる前は本文で使わない。
8. 過去のチャットの内容を、根拠として無理に引用しない。過去のやりとりから導いた結論を書くときは、その旨を明記する。

## 今の方針（2026-12-07、利用者の案。全文は `research/stage2-liars/direction-2026-12-07.md`）
- **現在地（2026-12-09）：段階2は終了。段階3は未着手で範囲だけ決定**（計画 `research/stage3-coin/plan.md`、引き継ぎ `handoff-stage3.md`）。段階2のまとめは `research/stage2-liars/conclusion.md`、仕組みは `mechanism-v1.md`（性質の状態表は §4）、締めの計画と結果は plan.md の J。次は段階3。以下は当時の記録。
- （当時）現在地：段階1は終了（2026-12-07）。段階2の本流（需要度・資産の申告の嘘）は一巡目が済み（`research/stage2-liars/plan.md` の E-5〜E-9）。次の問いは E-9-5。ゲーム理論の形式化と嘘の得の上界は同じ plan.md の F（F-7 が結果、F-10 が考察と次の問い）。仕組みの案 v0 と性質の状態表は `research/stage2-liars/mechanism-v0.md`（2026-12-08）。
- **嘘の測定は閉じた（2026-12-09、利用者）**：資産の嘘も測らない。仕組み v1 は「行動からの推し量り＋需要トークン（全員同じ量、譲れない・交換できない・期限で消える。足し算で上乗せ）」「配り先は需要度×合い具合の最適割当」「価格は資産だけの累進」（`research/stage2-liars/mechanism-v1.md`、仮説と結果は plan.md の I、経緯は `discussion-2026-12-09.md`）。
- 順番：Python（`sim/`）で候補を比べて仕組みを選ぶ → 仕組みが固まってから Lean で性質を証明する（中心は「嘘をついても得をしない」。ほかに「払える上限を超えない」「売り手は費用を下回らない」）。形が動いているうちは証明を書かない。
- 嘘は後回しにせず、設計の中身として扱う。ゲーム理論で、嘘の費用が嘘の得を上回るようにする（担保の没収、確率 × 罰 ＞ 得、評判）。
- 仕組みは独自に作る。前例は真似でなく照らし合わせに使う（不可能と分かっていることを作り直さない、独自点を示す）。
- 需要度は、申告でなくラベルと行動（ルーティン）から推し量る方向。品の合い方（何を薦めるか）は推薦のようなベクトルで決め、価格には使わない。資産は行動から分からないので、別の確かめる仕組みが要る。
- 段階2の最初の5手順は上の文書の §4。1手順目は、方針を仮説として `research/stage2-liars/plan.md` に書くこと（実験の前）。
- **効率を主に置く（2026-12-09、利用者）**：経済システムの刷新が目的で、厳密な公平は求めない。物差しの主役は需要の充足の合計（資源あたり）と仕組みの手間。新規・貧しい人の不利や累進の度合いは後回し。**需要は消費で決まる**：消費に裏づけられたルーティンの需要は、続いていても真実として扱う。守るべき嘘は「消費せずに受け取る」（転売・ため込み）と「一回だけの操作」（`research/stage2-liars/plan.md` の H-9）。**消費は見ない（2026-12-09、利用者）**：使ったかを確かめる仕組みは作らない（確かめられない品があり、利便性を損なう）。見られるのは受け取り・支払い・ラベル・行動だけ（plan.md の H-18）。
- 市場の原理に戻らない（一番高い値に応じる、支払う意思の大きい人に配る、を目的や物差しにしない）。経緯は `research/stage1-intent/review-2026-12-06-market-assumptions.md`。

## 範囲
- お金は抽象的なポイントで扱う。実在の通貨・法律には入らない。
- **段階3の範囲（2026-12-09、利用者）**：抽象ポイントと**閉じたコイン**（仕組みの中だけで回り、外の通貨と換金・両替できない）まで。換金できる通貨・法律・税は扱わない。「クロードなコイン」を「クローズドなコイン」と読んだのは Claude の解釈で、利用者の確認はまだ（`research/stage3-coin/plan.md`）。
- 構想（段階1の「構想」節）は小さく書き換えない。変えるときは差分と理由を残す。

## シミュレーション
- 共通の道具。`sim/` に置く。LLMを使わない単純なエージェントから始め、必要になってから拡張する。
- 乱数は seed 固定。結果は `research/<段階>/results/` に、実行コマンドとあわせて残す。
- 実行：`python -m pytest tests -q`（土台のテスト）
- 条件の組み合わせの実験：`python -m sim.experiment --config <json> --out <csv>`（軸と仕組みの説明は `research/stage1-intent/sim-design.md`、設定の例は `research/stage1-intent/results/configs/example.json`）
- 段階2（`sim/liars/`、設計は `research/stage2-liars/sim-design.md`）：道具A（小さなゲームの厳密計算）`python -m sim.liars.run_peerpred --out <dir>`、道具B（取引市場）`python -m sim.liars.experiment --exp e1|e2|e3|e4 --seeds 20 --out <csv>`、判定表 `python -m sim.liars.summarize --dir <dir>`
- 段階2の本流（`sim/need_decl.py`、設計 `research/stage2-liars/sim-design-need-decl.md`、仮説と結果 `research/stage2-liars/plan.md` の E）：`python -m sim.need_decl --exp x1|x2|x3|x4|x4levels|x4post|x5 --seeds 20 --procs 4 --out <csv>`、表 `python -m sim.need_decl_summarize --dir research/stage2-liars/results/E-main`。F の実験：`--exp x6|x6k`、集計 `python -m sim.need_eps_summarize --file x6.csv --kappa 0.3 --x3 research/stage2-liars/results/E-main/x3.csv`（結果は `results/F-eps/`）。G（需要度・興味の嘘、plan.md の G）：`--exp x10`、集計 `python -m sim.need_g_summarize --x5 research/stage2-liars/results/E-main/x5.csv --x10 research/stage2-liars/results/G-need/x10.csv`（結果は `results/G-need/`）（n=180 の実験は計 30〜45 分。MILP が 60 秒の上限に当たる seed がある）
- 仕組み v1（段階2の締め、plan.md の I・J）：一期の比べ `python -m sim.need_cat --exp i|j1|j2|j2b|j1c --seeds 20 --out <csv>`、集計 `python -m sim.need_cat --exp <exp> --summarize <csv> --md <md>`（数秒）。複数期 `python -m sim.need_cat_hist --seeds 20 --out <csv>`、集計 `--summarize <csv> --md <md>`。効率の物差し（plan.md H-19）`python -m sim.need_eff --seeds 20 --procs 4 --out <csv>`、集計 `--summarize <csv> --y1b <y1b.csv> --md <md>`。転売できない場合の得 `python -m sim.need_nt_summarize --file <csv> [--old <csv>] --out <dir>`。結果はすべて `research/stage2-liars/results/`（H-nt、H-eff、I-v1、J-close）。
- Lean（2026-12-09 導入）：elan 4.5.0、Lean v4.36.0、Mathlib v4.36.0。場所は `lean/`。新しい環境では `curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none`、`export PATH=$HOME/.elan/bin:$PATH`、`cd lean && lake exe cache get && lake build`（キャッシュ 7.4GB、約 2 分。`.lake` は git に入れない）。証明は `lean/ProofsV1/Basic.lean`。
- 依存：`pip install -r requirements.txt`（新しい環境では最初に入れる。入っていないとテストが集められない）

### ライブラリ選定（2026-12-06 決定）
基準：依存を増やさない／seed で再現できる／仕組みの中身を自分で制御できる（mechanism の違いを比べる研究なので、ライブラリに仕組みを隠さない）。

- **今使う**：numpy、scipy（最適割当は `scipy.optimize.linear_sum_assignment`、組・時期の勝者決定は `scipy.optimize.milp`（2026-12-06 から。scipy の一部なので依存は増えていない））、pytest。
- **足す条件（条件を満たしたときだけ足し、足したらこの表と `requirements.txt` を更新する）**
  - バンドル（組合せ）の勝者決定：まず `scipy.optimize.milp`。大きくなって遅いと測れたら OR-Tools に移る。
  - 段階2の「全員が同じ嘘」の均衡：まず自前の best-response 確認（numpy）。報酬表が小さいゲームになったら nashpy。（2026-12-07：自前の確認と `scipy.optimize.linprog` で足り、nashpy は入れていない。）
  - Mesa：段階1では入れない。段階2で繰り返しの動的な場面（評価の蓄積、偽アカウントの作り直し）を扱う設計になった時点で、入れるかを決める。
    - 決定（2026-12-07、段階2の取引市場 `sim/liars/market.py` について）：入れない。評価の蓄積・アカウントの作り直しは numpy の自前ループ（約250行）で足りた。
    - **決定（2026-12-08、利用者の判断）：入れる**（`mesa>=3.5,<4`、導入確認は 3.5.4。追加の依存は tqdm だけ）。Mesa で設計が決まるわけではないので、先に入れておく。**使い方の規則**：(1) 配り先・価格・推し量り・嘘の規則は `sim/` の自前のコードのままにし、Mesa には期の進行・エージェントの管理・記録だけを任せる（仕組みの中身を自分で制御する、という上の基準を保つ）。(2) 世界の生成と既存の乱数列（`sim/need.py` の 20〜23、`sim/need_decl.py` の 24〜27）は numpy の自前の列のまま。Mesa の乱数（`Model(rng=seed)`。3.5 では `seed=` が非推奨）は Mesa 側の進行（実行順のシャッフルなど）だけに使い、既存の結果を変えない。(3) 3系は旧版（schedulers など）と API が違う。旧版の例をそのまま使わない。
  - Lean：仕組みが固まってから入れる（2026-12-07 の方針）。**2026-12-09 に入れた**（v1 が固まったため。版と導入方法は上の「シミュレーション」の Lean の行）。
- **見送り**：simpy（連続時間の出来事は今の問いに要らない）、cvxpy（連続の最適化向けで、ここは離散の割当）、open_spiel（重く過剰）、networkx（scipy で足りる範囲では要らない）、R（2026-12-07。今の作業は Python で足りる）。
- 注：上の「見送り」「足す条件」は設計上の判断（考察）。各ライブラリが `pip install` できることは 2026-12-06 に dry-run で確認したが、動作は未検証。

## 外部ツール（プラグイン・スキル）
- 中身を確認する前は「未確認」として扱い、入れない。状況は `research/tools-vetting.md`。
