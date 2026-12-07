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

## 範囲
- お金は抽象的なポイントで扱う。実在の通貨・法律には入らない（段階3で再確認）。
- 通貨設計は後回し。今回は扱わない。
- 構想（段階1の「構想」節）は小さく書き換えない。変えるときは差分と理由を残す。

## シミュレーション
- 共通の道具。`sim/` に置く。LLMを使わない単純なエージェントから始め、必要になってから拡張する。
- 乱数は seed 固定。結果は `research/<段階>/results/` に、実行コマンドとあわせて残す。
- 実行：`python -m pytest tests -q`（土台のテスト）
- 条件の組み合わせの実験：`python -m sim.experiment --config <json> --out <csv>`（軸と仕組みの説明は `research/stage1-intent/sim-design.md`、設定の例は `research/stage1-intent/results/configs/example.json`）
- 段階2（`sim/liars/`、設計は `research/stage2-liars/sim-design.md`）：道具A（小さなゲームの厳密計算）`python -m sim.liars.run_peerpred --out <dir>`、道具B（取引市場）`python -m sim.liars.experiment --exp e1|e2|e3|e4 --seeds 20 --out <csv>`、判定表 `python -m sim.liars.summarize --dir <dir>`
- 依存：`pip install -r requirements.txt`

### ライブラリ選定（2026-12-06 決定）
基準：依存を増やさない／seed で再現できる／仕組みの中身を自分で制御できる（mechanism の違いを比べる研究なので、ライブラリに仕組みを隠さない）。

- **今使う**：numpy、scipy（最適割当は `scipy.optimize.linear_sum_assignment`、組・時期の勝者決定は `scipy.optimize.milp`（2026-12-06 から。scipy の一部なので依存は増えていない））、pytest。
- **足す条件（条件を満たしたときだけ足し、足したらこの表と `requirements.txt` を更新する）**
  - バンドル（組合せ）の勝者決定：まず `scipy.optimize.milp`。大きくなって遅いと測れたら OR-Tools に移る。
  - 段階2の「全員が同じ嘘」の均衡：まず自前の best-response 確認（numpy）。報酬表が小さいゲームになったら nashpy。（2026-12-07：自前の確認と `scipy.optimize.linprog` で足り、nashpy は入れていない。）
  - Mesa：段階1では入れない。段階2で繰り返しの動的な場面（評価の蓄積、偽アカウントの作り直し）を扱う設計になった時点で、入れるかを決める。
- **見送り**：simpy（連続時間の出来事は今の問いに要らない）、cvxpy（連続の最適化向けで、ここは離散の割当）、open_spiel（重く過剰）、networkx（scipy で足りる範囲では要らない）。
- 注：上の「見送り」「足す条件」は設計上の判断（考察）。各ライブラリが `pip install` できることは 2026-12-06 に dry-run で確認したが、動作は未検証。

## 外部ツール（プラグイン・スキル）
- 中身を確認する前は「未確認」として扱い、入れない。状況は `research/tools-vetting.md`。
