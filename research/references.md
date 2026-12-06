# 出典の登録簿

確認日：2026-12-06。「用途の説明」は研究計画に書かれていた呼び名で、**内容を読んで確かめたものではない**。
実在確認＝書誌（題名・著者・年）が外部の索引またはページ本体と合ったか。内容の読解は別（`読了`欄）。

| # | 計画での呼び名 | 実際の題名・著者・年（確認できた範囲） | 実在確認 | 読了 | URL |
|---|---|---|---|---|---|
| R1 | 人物性の証明 | A Cryptographic Framework for Proof of Personhood — Choudhuri, Garg, Lee, Montgomery, Policharla, Sinha（2026、IACR ePrint 2026/333） | verified（ページ本体の題名・著者・要旨を取得） | 要旨のみ | https://eprint.iacr.org/2026/333 |
| R2 | 偽アカウント耐性の整理 | Scarcity Is Not Enough: Structural Limits of Linear Sybil Cost Under Parallelizable Resources — Maleki, Sainz, Legarda, Santos-Grueiro（2026、arXiv 2605.29651v2） | verified（OpenAlex/arXiv の索引で題名・著者・年） | 未 | https://arxiv.org/pdf/2605.29651 |
| R3 | 社会的な信頼による方式の限界 | Identity and Personhood in Digital Democracy: Evaluating Inclusion, Equality, Security, and Privacy in Pseudonym Parties and Other Proofs of Personhood — Bryan Ford（2020、arXiv 2011.02412） | verified（索引） | 未 | https://arxiv.org/pdf/2011.02412 |
| R4 | ピア予測 | Buying Private Data without Verification — Ghosh, Ligett, Roth, Schoenebeck（2014、arXiv 1404.6003） | verified（索引） | 未 | https://arxiv.org/pdf/1404.6003 |
| R5 | ベイジアン真実血清（小規模集団向け） | A Robust Bayesian Truth Serum for Small Populations — Witkowski, Parkes（AAAI、DOI 10.1609/aaai.v26i1.8261。OpenAlexの年は2021で、URL名は aaai12。年は要確認） | partial（OpenAlexで題名・著者は確認。計画のURLは403で本体を取得できず） | 未 | https://econcs.seas.harvard.edu/resource/witkowskiaaai12pdf |
| R6 | 共謀に強い支払い設計 | Collusion-resistant, incentive-compatible feedback payments — Jurca, Faltings（2007、ACM EC、DOI 10.1145/1250910.1250940） | partial（OpenAlexで書誌を確認。計画のURLは取得できず、このPDFが同論文かは未確認） | 未 | https://infoscience.epfl.ch/record/268998/files/Jurca2007a.pdf?version=1 |
| R7 | エスクローのメカニズム設計 | Incentive-Compatible Escrow Mechanisms — Witkowski, Seuken, Parkes（AAAI 2011） | verified（PDF本体の1頁目で題名・著者・掲載先を確認） | 未 | https://dash.harvard.edu/server/api/core/bitstreams/7312037c-8d7c-6bd4-e053-0100007fdf3b/content |
| R8 | x402の発見層（Bazaar）の実利用 | 「What are agents buying in Coinbase's x402 Bazaar discovery layer?」（Turnkey ブログ。著者・日付は未確認。ページ取得は成功） | verified（ページ題名のみ） | 未 | https://www.turnkey.com/blog/agents-buying-coinbases-x402-bazaar-discovery-layer |

## 気づいた点（事実のみ）
- R4 の題名は「検証なしでの個人データの購入」で、計画では「ピア予測」とされている。この論文が計画の用途に当たるかは、読んでから判断する。段階1の問い3（個人情報の扱い）とも関係しうる。
- R3 の題名はプルーフ・オブ・パーソンフッド（人物性の証明）の評価。計画の「社会的な信頼による方式の限界」に当たる章があるかは未確認。
- R5・R6 は、計画のURLに接続できなかった（R5 は 403、R6 はプロキシ経由で取得できず）。本文の根拠に使う前に、別の入手元で本体を確認する。

## 段階1で追加が必要（未調査）
- Anoma のインテント中心設計の一次資料：OpenAlex で題名検索したが、Anoma 本体の資料は見つからなかった（別のインテント系の論文が出ただけ）。一次資料は未確認。
- 組合せオークション、マッチング市場、自動交渉、秘密計算・ゼロ知識証明の基礎文献：未調査。
