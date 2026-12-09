# H-10 Y1 / H-14 Y1b：転売できない場合の得（集計）

コマンド：`python -m sim.need_nt_summarize --file research/stage2-liars/results/H-nt/y1b.csv --old research/stage2-liars/results/G-need/x10.csv --old research/stage2-liars/results/E-main/x5.csv --out research/stage2-liars/results/H-nt --name summary-y1b`

| source_file | need_source | price_form | n_buyers | q | delta | n | v_ref | share_Gw_pos | n_sameN | share_sameN_dp_neg | n_bothwon_sameN | share_bothwon_dp_neg | n_newwin | median_vstar | share_Gnt0_pos | share_Gntref_pos | mean_Gw | mean_Gnt_ref | mean_dp_sameN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| y1b.csv | declared | asset | 60 | 0.5 | 0 | 160 | 0.6206 | 0.08125 | 127 | 0 | 127 | 0 | 0 | nan | 0.0125 | 0.2062 | -0.002778 | 0.001263 | 0 |
| y1b.csv | declared | asset | 60 | 1 | 0 | 160 | 0.6206 | 0.09375 | 123 | 0 | 123 | 0 | 0 | nan | 0.01875 | 0.2313 | -0.006168 | 0.001705 | 0 |
| y1b.csv | declared | asset | 180 | 0.5 | 0 | 160 | 0.486 | 0.425 | 66 | 0 | 66 | 0 | 61 | 0.8952 | 0 | 0.3625 | 0.04576 | -0.03526 | 0 |
| y1b.csv | declared | asset | 180 | 1 | 0 | 160 | 0.486 | 0.4313 | 59 | 0 | 59 | 0 | 61 | 0.859 | 0 | 0.4062 | 0.04132 | -0.0344 | 0 |
| y1b.csv | infer_both | asset | 60 | 0 | 0.1 | 160 | 0.5975 | 0.00625 | 156 | 0 | 156 | 0 | 0 | nan | 0 | 0.025 | -0.001364 | 0.0001243 | 0 |
| y1b.csv | infer_both | asset | 60 | 0 | 0.3 | 160 | 0.5975 | 0.025 | 150 | 0 | 150 | 0 | 0 | nan | 0.00625 | 0.0625 | -0.002285 | 0.000254 | 0 |
| y1b.csv | infer_both | asset | 60 | 0 | 0.5 | 160 | 0.5975 | 0.05625 | 136 | 0 | 136 | 0 | 0 | nan | 0.00625 | 0.15 | -0.002397 | 0.0006335 | 0 |
| y1b.csv | infer_both | asset | 180 | 0 | 0.1 | 160 | 0.5564 | 0.1125 | 133 | 0 | 84 | 0 | 12 | 0.4521 | 0 | 0.1437 | 0.01778 | 0.003752 | 0 |
| y1b.csv | infer_both | asset | 180 | 0 | 0.3 | 160 | 0.5564 | 0.2375 | 96 | 0 | 70 | 0 | 35 | 0.4693 | 0 | 0.3 | 0.02134 | -0.004871 | 0 |
| y1b.csv | infer_both | asset | 180 | 0 | 0.5 | 160 | 0.5564 | 0.2938 | 80 | 0 | 62 | 0 | 43 | 0.4693 | 0 | 0.3688 | 0.02142 | -0.01014 | 0 |

## H-14 の比べ（old：price_need=True、new：この実行）

| n_buyers | need_source | q | delta | n_matched | share_outcome_same | mean_abs_dp_bothwon_old | mean_abs_dp_bothwon_new | ratio_new_old |
|---|---|---|---|---|---|---|---|---|
| 60 | declared | 0.5 | 0 | 160 | 1 | 0.1107 | 0 | 0 |
| 60 | declared | 1 | 0 | 160 | 1 | 0.2308 | 0 | 0 |
| 60 | infer_both | 0 | 0.1 | 160 | 1 | 0.01397 | 0 | 0 |
| 60 | infer_both | 0 | 0.3 | 160 | 1 | 0.04254 | 0 | 0 |
| 60 | infer_both | 0 | 0.5 | 160 | 1 | 0.07184 | 0 | 0 |
| 180 | declared | 0.5 | 0 | 160 | 1 | 0.1258 | 0 | 0 |
| 180 | declared | 1 | 0 | 160 | 1 | 0.2445 | 0 | 0 |
| 180 | infer_both | 0 | 0.1 | 160 | 1 | 0.01707 | 0 | 0 |
| 180 | infer_both | 0 | 0.3 | 160 | 1 | 0.05297 | 0 | 0 |
| 180 | infer_both | 0 | 0.5 | 160 | 1 | 0.09165 | 0 | 0 |
