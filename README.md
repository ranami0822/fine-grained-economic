# fine-grained-economic

AIエージェントが参加する経済で、各自が欲求・興味・条件まで宣言し、ソルバーやAI交渉が細かい価格と条件を調整する「インテントモデル」が成り立つか、嘘つき・偽アカウントが混ざっても得をしない設計は何かを調べる研究リポジトリ。

| 場所 | 内容 |
|---|---|
| `CLAUDE.md` | 研究の規約（事実／考察／シミュレーション結果の書き分け） |
| `research/stage1-intent/` | 段階1：インテントモデルの可能性 |
| `research/stage2-liars/` | 段階2：嘘つきが得をしない方法 |
| `research/stage3-coin/` | 段階3（後で）：コインの循環 |
| `research/references.md` | 出典と実在確認の状況 |
| `research/stage1-intent/handoff-literature.md` | 段階1の文献調査の引き継ぎ（別セッション向け） |
| `research/tools-vetting.md` | 使う候補のプラグイン・スキルの確認状況 |
| `sim/`, `tests/` | シミュレーションの土台と、そのテスト |

状態（2026-12-06）：段階1の文献調査を終えた（`research/stage1-intent/literature/`）。シミュレーションの土台に7つの軸（好みのばらつきと利幅、条件の次元と必須条件、組み合わせ、時期と減衰、宣言の誤差と手間、プライバシー費用、solver の数）とインテント型（solver）を実装し、条件を組み合わせて回せるようにした（`research/stage1-intent/sim-design.md`）。最初の掃引（1軸ずつ＋仮説ごとの2軸）の結果と考察は `research/stage1-intent/results/2026-12-06-sweeps/` と `plan.md` の C・D。
