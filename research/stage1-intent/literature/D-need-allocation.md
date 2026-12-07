# D. 必要に応じた配分と、取引を通じた再分配（段階1・作り直しの模型のための文献）

調べた日：2026-12-07。出典の番号は `research/references.md`（R44〜R52）。2026-12-07 の2回目で Weitzman・Varian・Prendergast の作業論文版を読み、R52 を足した。
目的：構想の追記（支払う意思で配らない／必要な貧しい人に安く、不要な富裕に高く／誰も不満がない）に近い問いを、既存の研究がどう扱ってきたかを確かめる。
読み方：PDF を取得し、文字に起こして該当箇所を読んだ。引用は短く、頁は PDF の頁（雑誌の頁がわかるものは併記）。

## 事実

### Condorelli（2013）：設計者の価値と支払う意思が別のときの最適な配り方（R46）
- 設定：同じ品が何個かあり、私的な情報を持つ人に配る。設計者は「特定の性質を持つ人」に配りたいが、配分は支払う意思と観測できる特徴にしか条件付けられない。要旨（雑誌 p.582）："The designer wants to assign objects to agents that possess specific traits, but the allocation can only be conditioned on the willingness to pay and on observable characteristics."
- 結論（要旨）：市場か非市場かは、設計者が重んじる特徴と支払う意思の統計的なつながりで決まる。"The choice between market or non-market mechanisms depends on the statistical linkage between characteristics valued by the designer and willingness to pay."
- 定理1（p.587）：誘因と両立する最適な仕組みは、優先度の最も高い k 人に配る。同点は等確率のくじで分けてよい。
- 系4（p.589）：設計者の価値の、支払う意思に条件付けた期待値が、すべての人で支払う意思について弱く減少するなら、最適な仕組みは非市場（観測できる特徴による優先順位、または等確率のくじ）である。転売の禁止が要る（p.589："Banning resale is necessary to prevent post-allocation exchanges"）。
- 中間の形（p.590）：上限つきの入札で同点をくじで分ける仕組みは、「市場価格より低い値段で売り、超過需要をくじで割り当てる」のと実質同じだと述べている。
- 出典：https://kgoldner.github.io/teaching/ordeals/uploads/Condorelli.pdf （DOI 10.1016/j.geb.2013.08.008）

### Akbarpour・Dworczak・Kominers（2023/2024）：再分配を目的にした配分の仕組み（R45）
- 設定（要旨、PDF 1頁）：人は「品質への支払う意思（私的）」「公開のラベル」「社会的な厚生の重み」を持つ。設計者は配分と価格を決め、厚生の期待値を最大にするが、厚生の重みは直接は観測できない。
- 問題意識（要旨）："Many scarce public resources are allocated at below-market-clearing prices, and sometimes for free."
- 第1の結果（PDF 3頁）：同じラベルの集団の中で、(1) ラベルに条件付けた厚生の重みの期待値が収入の重みより高く、(2) 全員が品質に正の支払う意思を持つとき、支払う意思の最も低い人には非市場の配分（無料、割当・くじつき）が使われる。著者はこれを "label-revealed inequality" と呼ぶ。
- 第2の結果（PDF 3〜4頁）：ラベルの中で支払う意思と厚生の重みが強く負に相関するとき（支払う意思の違いが主に払える力の違いから来るとき）、設計者は市場の仕組みを歪めて一部の品を安くする。著者はこれを "WTP-revealed inequality" と呼ぶ。
- 要旨の結論："The key determinant is the strength of the statistical correlation of the unobserved social welfare weights with the label and willingness to pay."
- 出典：https://sites.northwestern.edu/dworczak/files/2023/06/Redistributive-Allocation-Mechanisms.pdf （2023-06-22 版。DOI 10.1086/728111）

### Dworczak・Kominers・Akbarpour（2018 作業論文、2021 Econometrica）：市場を通じた再分配（R44）
- 要旨（2018-05-26 版）：売り手が貧しいときに価格を高くするなど、市場を再分配の道具として使う。"for example, by setting higher prices when sellers are poor—effectively, using the market as a redistributive tool."
- 結論（要旨）：売り手側と買い手側の間に大きな不平等があるときは、買い手の価格と売り手の価格の間に差（wedge）を入れ、その差を貧しい側に一律の支払いで渡す税に似た仕組みが最適になる。同じ側の中の不平等が大きいときは、割当（rationing）を伴っても価格の統制が最適になりうる。
- 出典：https://humcap.uchicago.edu/RePEc/hka/wpaper/Dworczak_Kominers_Akbarpour_2018_redistribution-through-markets.pdf （DOI 10.3982/ECTA16671。雑誌版は未読）

### Currie・Gahvari（2008）：現金と現物の移転（R51）
- 自己選別（self-targeting）（NBER 作業論文 13557、PDF 11頁）：現金を配ると皆が貧しいと申告する誘因があるが、現物なら豊かな人と貧しい人を分ける装置になりうる。"in-kind transfers ... may serve as a separation device between the rich and the poor."
- 誰でも欲しがる品では品の性質だけでは分けられず、（本来は要らない）費用を課す形で「包装」する、と述べる（同頁）。
- 受け取る人が現物を費用より低く評価するか、という点は、今回読んだ範囲（要旨と §4 の冒頭）では確かめていない（未確認）。
- 出典：https://www.nber.org/papers/w13557 （雑誌版 DOI 10.1257/jel.46.2.333 は未読）

### Prendergast（2017）：フードバンクへの食料の配分（R49）
- 要旨のみ（AEA のページ。取得はエージェント経由、HTTP 200）：Feeding America は年に約3億ポンドの食料を200以上のフードバンクに配る。以前は順番待ちだったが、2005年に "a 'fake' currency called shares" で毎日入札する市場型の仕組みに変えた。
- 持ち分（shares）の予算をどう決めたか、結果の数値は、本文に届かず未確認。
- 出典：https://www.aeaweb.org/articles?id=10.1257/jep.31.4.145

### Weitzman（1974 作業論文、1977 雑誌）：価格と割当、必要な人に届くのはどちらか（R47）
- 読んだ版：MIT 経済学部 作業論文 No.140（1974-10）。Internet Archive の文字起こし（OCR）で読んだ。式は OCR で崩れており、文の部分だけを使う。雑誌版（Bell Journal of Economics、1977）は未読。
- 問題（§1）：市場価格は、欲しさの違いを拾えるが、お金の多い人に多く渡る。割当は、所得に関係なく同じ量を渡すが、欲しさの違いを拾えない。"it will get driven up until those with more money end up with more of the deficit commodity."
- 設定（§2〜3）：人は「欲しさ ε」と「所得の限界効用 λ」を持つ。必要を満たす度合いを、λ で重みを付けた便益の平均で測る。比べるのは、同じ量を配る割当と、市場を清算する一つの価格だけ（段階的な価格は単純さのために除く、と脚注で断っている）。
- 結論（§5）：価格の方が良いのは、欲しさのばらつきが大きいとき、または所得が平等に近いとき。割当の方が良いのは、欲しさがそろっているとき、または所得の格差が大きいとき。"rationing is more effective as tastes for the deficit commodity are more uniform or as there is greater income inequality."
- 断り（§3）：価格で集めたお金がどこへ行くかは扱わない、と明記し、それが「最も重要な点かもしれない」と書く。"what happens to collected revenues might just be the most relevant consideration of all."
- 出典：https://archive.org/details/ispricesystemorr00weit （雑誌版 DOI 10.2307/3003300）

### Varian（1973 作業論文、1974 雑誌）：妬みのなさと公平（R50）
- 読んだ版：MIT 経済学部 作業論文 No.115（1973-08）。Internet Archive の文字起こしで、§I と §II の定義・定理を読んだ。雑誌版（JET 1974）は未読。
- 定義（§I）："An allocation is equitable if and only if no agent prefers any other agent's bundle to his own." 公平（fair）は、equitable かつパレート効率的な配分。
- 前提（§I）：全員が元の品の束に等しい権利を持つ、という対称性から定義を導いている。"all agents have an equal prior claim to the original bundle"
- 限界（著者自身の断り、§I）：これは最小限の要求で、好みの強さ、道徳的な価値、元の品への貢献などを考えるべき場合がある、と書く。
- 定理2.2（§II）：選好が単調なら、全員の所得が等しい競争均衡は公平である。
- 出典：https://archive.org/details/equityenvyeffici00vari （雑誌版 DOI 10.1016/0022-0531(74)90075-1）

### Prendergast（2016 草稿、2022 雑誌）：フードバンクへの配分と「偽の通貨」（R48）
- 読んだ版：2016-09-22 の草稿（Duke の研究会資料、74頁）。要旨、§1、§2 の一部を読んだ。雑誌版（JPE 2022）は未読。
- 旧方式（PDF 3頁）：Feeding America は、貧困率と地域の大きさから作った必要の指標（"goal factor"）で、中央が食料を割り当てていた。
- 本物のお金で値を付けない理由（PDF 9頁）：必要の大きいフードバンクほど資金集めの力が弱いおそれがあり、価格は必要に応じた予算にならない。"pricing with real money fails to offer budgets based on need."
- 新方式（PDF 3頁、§2）："share budgets based on need"、1日2回の封印入札（最高値が勝ち、その値を払う）、小さいフードバンクへの信用、一部での負の価格、使われた shares をその夜に必要に応じて配り直す。shares は本物のお金に換えられず、この入札以外に使えない。
- 結果の一つ（PDF 4頁）：旧方式では必要が 10% 大きいと 10% 多く受け取ったが、新方式では 4.3% 多くになった。
- 出典：https://ipl.econ.duke.edu/seminars/system/files/seminars/1491.pdf （雑誌版 DOI 10.1086/720332。R49 の JEP 2017 は要旨のみ）

### 重み付きの妬みのなさ（権利に差がある場合、補助金つき）（R52）
- 要旨のみ（arXiv API で取得）：権利の重みが人によって違うときの、分けられない品の公平な配分。目標は weighted envy-freeness（各人が、自分の権利に対する自分の取り分を、他人の権利に対するその人の取り分以上に良いと思う）。達成には多くの場合お金の移転が要り、それを第三者からの補助金として扱う。
- 出典：https://arxiv.org/abs/2502.09006 （同じ研究群の先行版 arXiv 2408.08711 は書誌のみ確認）

## 未確認・届かなかったもの
- Weitzman・Varian・Prendergast は、雑誌版ではなく作業論文・草稿版を読んだ。雑誌版で結論が変わったかは未確認。
- Prendergast（2017、R49）の本文：PDF が 403。要旨のみ。
- Currie・Gahvari の「受け取る人が現物を費用より低く評価するか」：読んだ範囲では確かめていない。
- R52：要旨のみ。定理の条件は読んでいない。

## 考察

### 結果の解釈（考察）
- 考察：作り直しの模型の「需要度 d」は、Condorelli の「設計者が重んじる性質」、ADK の「社会的な厚生の重み」と同じ位置にある。どちらの論文でも、それは観測できず、支払う意思と観測できるラベルからしか推し量れない。作り直しの模型は、d と資産 A を本人が正確に宣言すると置いており、これらの論文がいちばん難しいとする部分（見えないものをどう推し量るか）を前提で外している。
- 考察：need1 の ρ（需要度と資産の相関）は、これらの論文の「統計的なつながり」に当たる。Condorelli では、価値と支払う意思が負につながるとき非市場が最適になる。need1 の ρ<0 の世界で、システムの配り方が先着順・資産順と最も大きく違ったこと（貧しい 1/4 の受け取る割合 0.89 対 0.06〜0.20）は、同じ向きの結果と読める。ただし need1 は宣言が正しい前提なので、誘因の制約を入れた理論の結果と同じものではない。
- 考察：「豊かな人に高く、貧しい人に安く」は、ADK の「支払う意思の低い人に無料・低価格、高い人に（市場より安い）正の価格」と似ているが、違う点がある。ADK では高い価格は支払う意思を通じた自己選別で決まり、市場価格を超えない。作り直しの模型は、資産の宣言から費用の数倍の価格を付ける。これは ADK の枠では「ラベル（資産）に条件付けた価格」に当たり、ADK が想定する一律の支払いが使えない場合の代わりになっているとも読める。
- 考察：DKA（2018）の「売り手が貧しいときは価格を高くする」「買い手価格と売り手価格の差を貧しい側に渡す」は、作り直しの模型の collect="target"（売り手の目標に向けて多めに集め、資産の少ない売り手から順に渡す）とほぼ同じ形である。違いは、DKA では差を一律に渡すのに対し、模型では売った売り手だけに、資産の少ない順に渡すこと。
- 考察：Currie・Gahvari の自己選別は、宣言に頼らない分け方の一つである。作り直しの模型は宣言に頼るので、偽り（段階2）に弱い。現物の「包装」で分ける考え方は、段階2で宣言の偽りへの対策の候補になる。
- 考察（Weitzman）：Weitzman の二択（一つの価格か、同じ量の割当か）で言えば、作り直しの模型はどちらでもなく、二つの弱点を同時に避けようとする形である。需要度で配るので欲しさの違いを拾い、資産で価格を変えるので所得の格差が配り先に入りにくい。Weitzman が単純さのために除いた「人ごとに違う価格」を、宣言とソルバーで可能にしたとも言える。ただし、それは宣言が正しいときだけで、Weitzman が前提とした「政府は型を見分けられない」を外している。
- 考察（Weitzman の断り）：Weitzman が扱わなかった「集めたお金の行き先」を、作り直しの模型は売り手への支払い（水位合わせ）と、品も数えた貧富の差の制約で扱っている。この点は、Weitzman の枠を一歩広げたものと読める。
- 考察（Prendergast）：Feeding America は「本物のお金の予算は必要を表さない」ので、必要に応じた偽の通貨の予算を配った。作り直しの模型は逆に、本物のお金（資産）を宣言させ、価格を資産で累進させて同じ問題を避けている。偽の通貨の予算は、資産を宣言させずに済む（個人情報の点で有利）が、予算の決め方に必要の指標が要る（goal factor）。なお、Feeding America の入札は最高値が勝つ形で、構想の追記が離れたい「一番高い値に応じる」形を、偽の通貨の上で使っている。
- 考察（Varian）：Varian の「妬みのなさ」は、全員が等しい権利を持つことから導かれている。作り直しの模型は、需要度と資産で人を意図して違って扱う（同じ品に違う価格を付ける）。そのため（品、価格）の組で比べると、豊かな人は貧しい人の組（同じ品、安い価格）を羨む。妬みのなさは、設計上はじめから満たされない。
- 考察（R52）：権利に差がある妬みのなさ（weighted envy-freeness）なら、需要度を権利の重みとして読む道がある。ただし R52 の設定は第三者からの補助金でお金を足すもので、§0.1 の A（受け取らない人から集めない、外からのお金を入れない）とは前提が違う。

### 予想と違った点と、その理由の仮説（考察）
- 文献調査 A〜C（2026-12-06）では、ADK・Condorelli・DKA は出てこなかった。作り直しの模型のあと（2026-12-06〜07）に、「非市場の配分」「再分配」の語で探して見つけた。必要と払える力に応じて配る問いは、既存の研究が正面から扱っていた。
  - 仮説：これらは「市場か非市場か」の選択として書かれており、「インテント」「ソルバー」の語では検索に出ないため、A〜C の検索で拾えなかった。

### 結果が成り立たない条件（考察）
- 上の読みは、要旨・導入・定理の文面からのもので、証明と付録は読んでいない。
- Weitzman・Varian・Prendergast は作業論文・草稿版で読んだ。Weitzman は OCR で式が崩れており、文で書かれた結論だけを使った。

### 設計への示唆（考察。提案、未実装）
- 宣言を正しいと置く今の模型は、ADK・Condorelli の言う「見えない重み」を見えるものとしている。段階2では、d と A が宣言されず、ラベル（粗い観測）と支払う意思しか使えない場合と比べるのがよい。その差が「宣言できることの価値」と「偽りへの弱さ」を同時に測る。
- 転売の禁止（Condorelli 系4）は、作り直しの模型でも要る。安く受け取った人が豊かな人に売り直せば、配分が支払う意思の順に戻る。今の模型は転売を扱っていない（限界として書く）。

### 次の問い（考察）
- 資産の宣言にもとづく累進の価格は、ADK の「一律の支払いが使えないときの代替」と比べて、厚生の上でどれだけ違うか。
- 資産を宣言させず、必要に応じた偽の通貨の予算（Prendergast）で配る形と、資産を宣言させる今の形を、同じ世界で比べられるか。個人情報（資産を出さない）と偽り（必要の指標の偽り）の両面で比べる候補。
- 「誰も不満がない」を、重み付きの妬みのなさで書けるか（R52 の本文、補助金なしの場合）。
