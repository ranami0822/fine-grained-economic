# 引き継ぎ：段階3（抽象ポイントと閉じたコイン）

宛先：段階3を始める次のセッション。作成：2026-12-09（段階2を閉じた直後）。
ブランチ：`claude/kind-heisenberg-2mhb3p`（段階2の全作業を含む。PR は利用者が頼むまで作らない）。
`python -m pytest tests -q` が 998 件通る（2026-12-09、段階2の最後の確認。所要 約210秒）。

## 1. 今の状態（事実）
- 段階1・2は終了。まとめは `research/stage2-liars/conclusion.md`、仕組み v1 は `research/stage2-liars/mechanism-v1.md`（性質の状態表は §4）。
- 段階3は**未着手**。範囲だけ決まった：**抽象ポイントと閉じたコインまで**（`plan.md` の「範囲」）。換金できる通貨・法律は扱わない。
- 「クロードなコイン」は「クローズドな（閉じた）コイン」と読んだ。**利用者の確認はまだ**。最初に一言確かめてよい。

## 2. 環境を作る
1. `pip install -r requirements.txt`（入れないとテストが集められない）
2. Lean（証明を触るときだけ）：
   `curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none`
   `export PATH=$HOME/.elan/bin:$PATH`
   `cd lean && lake exe cache get && lake build`（キャッシュ 7.4GB、約2分）

## 3. 先に読むもの（この順で）
1. `CLAUDE.md`（書き分けのルールと「今の方針」）
2. `research/stage3-coin/plan.md`（範囲・崩れうる前提の候補・推奨の順番）
3. `research/stage2-liars/conclusion.md`
4. `research/stage2-liars/mechanism-v1.md`（D-v1-1〜D-v1-13、§4）
5. 必要に応じて `research/stage2-liars/plan.md` の I・J と、コードの `sim/need_cat.py`（一期）・`sim/need_cat_hist.py`（複数期、Mesa）

## 4. 最初にやること
1. `plan.md` の「崩れうる前提の候補」から選び（推奨は 1 偽アカウント と 4 売り手の参加理由）、**仮説を書いてコミットしてから**実験する。
2. 複数期の模型は `sim/need_cat_hist.py` が土台になる（コインの残高を足すならここ）。乱数の列は 50〜53 を使用済み。新しい列は 54 以降。
3. 結果は `research/stage3-coin/results/` に、実行コマンド・コミット hash・seed と一緒に置く。

## 5. 利用者の進め方（過去のやりとりから導いたもの。根拠として引用はしない）
- 効率が主。厳密な公平は求めない。公平側に寄りすぎると止められた（2026-12-09）。
- 嘘の得の測定は閉じた。資産の嘘も測らない。消費は見ない（利便性を損なうため）。
- 市場の原理（高い値に応じる、支払う意思の大きい人に配る）に戻らない。
- 決めることは理由を書いて自分で決めてよい、と言われている（2026-12-09）。終わらない調べものの枝を増やさない。

## 6. 段階2で学んだこと（考察）
- 結果を見て模型を直したら、事前の計画と事後の追加を分けて記録する（plan.md の各節）。
- 事前に決めた採用の規則は、結果が気に入らなくても守る（J2b で c=1.5 を採ったのはこの規則による）。
- 誤った主張を Lean に入れて失敗するのを確かめると、証明の検査が効いていると分かる。
