# Capstone poster (48 × 36 in, landscape)

`poster.pptx` is the poster and the source of truth. You edit it in PowerPoint; Claude edits it in place with
python-pptx, finding shapes by name, and renders it to check each change. Nobody regenerates it from scratch.

| File | What |
|---|---|
| `poster.pptx` | the poster, one 48 × 36 in slide |
| `assets/` | `qr_capstone.png` (QR of https://github.com/meaton96/Capstone, made with OpenCV and checked to decode), `unity_floor_lowpoly.png` (the poster's image since 12-04: B2's floor, layout D, 15 machines, 7 AGVs, mid-run with the LowPoly Factory skin, captured in the editor at 3840 px and cropped to the box; full frame in `demo/screenshots/lowpoly_sim_poster_full.png`), `unity_floor.png` (the first draft's image), `rit_wordmark_white.png` (rendered from the RIT template's vector logo in `docs/602/_build/tpl.pptx`) |
| `tools/poster.py` | `list` (shapes by name with position and text), `render` (→ `build/poster.pdf`, `build/poster.png`), `zoom X Y W H` (a region in inches → `build/zoom.png`) |
| `tools/build_draft.py` | made the first draft on 2026-12-02. It refuses to overwrite `poster.pptx` without `--force`, because that would throw away every edit made since |
| `build/` | renders (gitignored) |

## Working on it together

1. **Your edits.** Edit `poster.pptx` in PowerPoint (on the web through OneDrive: upload it, edit, then download it
   back over `poster/poster.pptx`), or in LibreOffice Impress. Stick to one program, since the two wrap text a little
   differently. Close the file before asking Claude to change it.
2. **Shape names.** Every shape has a name (Home › Arrange › Selection Pane): `RQ2.Chart`, `Header.Title`,
   `Questions.Q3`, and so on. Each section is a group (`Problem`, `Platform`, `Questions`, `RQ1` to `RQ5`,
   `Takeaways`, `Limits`, `References`), so it moves as one piece. Keep the names when you edit. If you add a shape,
   name it, or tell Claude what it is.
3. **Claude's edits** change only the shapes asked about, then render the poster to check text fit and overlaps.
   Commit before and after a round of changes so git keeps every version.
4. **Charts are native PowerPoint charts.** Right-click › Edit Data changes the numbers. The RQ4 scatter was read
   from `results/rq3-transfer-map/transfer_map.csv` when the draft was built.
5. **Printing.** Export the PDF from PowerPoint, not LibreOffice, and check it at 100% zoom. The Unity screenshot
   is 3840 px wide (about 350 dpi at 10.9 in). Keep PowerPoint from compressing it: File › Options › Advanced ›
   Image Size and Quality, tick "Do not compress images in file" and set the default resolution to High fidelity.

## Where the numbers come from

| Poster | Source |
|---|---|
| RQ1: ≈1% gap where machines bind, 2–8% slower in Unity where transport binds (up to 22%), no collision or deadlock up to 25 AGVs on 15 machines and 84 on 105 (21 stalls at 25 AGVs, 19 cleared by teleport), the same ranking of the six pairs on B2 (τ 0.33–0.73 on busier variants), 50% higher tardiness in Unity at 100 machines | thesis `Conclusion.tex` (RQ1); `Physical_Floor.tex` |
| RQ2: MDD-PTECT 10.3–23.0% better than the best earlier pair in 12 conditions; 15.6% vs 10.8% for hindsight switching on B2; α law; GP +4.6%, holds in Unity | `Conclusion.tex` (RQ2); `Rule_Design.tex` §4 intro (15.6% is against MDD-TECT, the best earlier pair on B2); GP: `results/base-gp` |
| RQ2 note: the α law alone 16.1% better than MDD-PTECT at speed spread 1; the learned offset adds 0.3 points (16.4%) | `results/eval-alpha-offset` (law alone −16.09, offset arms −16.40 / −16.42 at s 1) |
| RQ3: PPO 2.1% over 200 shifts, 9.4% with hindsight, within ~2% from the present state; bars 1.8 (one-step rollout, present state only) / 1.7 (final family on the same 40 shifts) / 4.6 (seeded GP family, 200 shifts) / 9.4 (greedy oracle = the twin planner at 15-min re-plans) | `Conclusion.tex` (RQ3); `results/rq2-rebase-v5` (rollout −1.82); `results/rq3-transfer-map` (B2 family −1.69, seeds 0-39); `results/base-gp`; `results/rq2-replan` (−9.42 at 15 min) |
| RQ4: 41 changed floors (the analysis's "42 conditions" count the 15-machine size point, which is B2), Spearman ρ 0.78, median capture 0.38 where the room exceeds 2.5%, edge lost from 75 machines, significantly behind from 100; the scatter | `results/rq3-transfer-map` (`analysis.out`, `transfer_map.csv`) |
| RQ5: with an exact forecast, 7.8% hourly, 9.4% every 15 min, 11.2% every 5 min on B2; 35 conditions; no coarser than 0.36 mean operation times; the median and worst-case lines (x in B2-time-scale minutes) | `Conclusion.tex` (RQ5); `results/rq2-replan`; `results/rq2-replan-axes` (`curve.csv`); Demo 2 deck slide 9 |
| RQ5: with Unity as the plant, about half the twin gain (5.7%) | `results/twin-sync-poc` (retention 0.48) |

## Open items

- **Filled in 12-04:** contact me3870@rit.edu, code link and QR (`References.QR`).
- **To confirm:** poster size and orientation (the venue may set them); the title (the thesis title is used); the
  line "MS Data Science · Advisor Dr. Michael Kuhl, Industrial and Systems Engineering"; the acknowledgments.
- **Length:** about 930 words without references after the 12-04 audit fixes (about 1,000 with them), above the
  300–800 that NYU's guide suggests.

## 12-04 audit

Checked against the thesis and results folders, the NYU guide and the UC Davis guide. Fixed: the two takeaways that contradicted RQ1/RQ3, the RQ3 bars on mixed shift sets, "exact forecast" in RQ5, 41 not 42 floors, and the overclaims (RQ1 ranking, stalls, score definition, α offset, 75 machines). The RQ4 B2 marker is a large diamond over smaller dots because LibreOffice draws it under the orange series whatever the order. The pre-fix file is `build/poster_before_audit_fixes.pptx`.
