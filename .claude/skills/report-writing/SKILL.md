---
name: report-writing
description: Write or revise the AI651 final report (report/report_final.tex and its Appendix D) so it reads like the team explaining its own work and every claim holds up against the results. Use this whenever someone wants to write, rewrite, humanize, simplify, shorten, polish or proofread the report, its abstract, a section, a caption or the LLM usage statement, or says the text sounds stiff, dense, clipped, generic or AI-written.
---

# Writing the whydrift report

The report should read like three people explaining what they tried, what they expected and what happened. The version on `final` makes careful claims, but it reads clipped. Most sentences state one fact, few say why, and the people disappear. This skill fixes that without changing any result.

Prose sounds human when it says things only the people who did the work could say: why they made a choice, which prediction failed, how they found a problem. Smooth wording cannot replace that. Collect those things first, then fix the sentences.

Work on one section at a time, and show the new text before you move on.

## 1. Get the team's account first

Work on the `final` branch. The main text is `report/report_final.tex` and Appendix D is `report/appendix_extensions.tex`. The branch also holds Sami's learning-rate check and Saad's timing and projection experiments. Do not copy text back from `report_beta.tex` on the older branches, because several of its claims were wrong (see the end of this file).

Read the section you are revising, then `DECISIONS.md`, `docs/status/`, `docs/extensions.md` and `results/summary.md` for what happened and why. Where a status note and the summary disagree, trust the summary. For example, it corrects the 20 December claim that leapfrog drifts less than RK4 at every Δt ≥ 0.2. On S1 and S2 that is true only at 0.4.

For each section, ask the team two or three questions, and keep their own wording wherever it works.

| Section | Ask |
|---|---|
| Introduction | What made you pick drift? Before any runs, which hypothesis were you most sure of? |
| Methodology | Which choice would a classmate question, and why did you make it? |
| Results | Which result did you not expect? Which one did you double-check, and how? |
| Exploratory tests | Why did you look at timing after the main results? What did you expect the energy correction to do on the mass–spring? |
| Discussion | With one more month, what would you run first? |
| Challenges | What broke, how did you notice, and what did you change? |
| Limitations | What are you least sure about? Why small networks, three systems and 10 seeds? |

If nobody can answer, use the recorded facts below or leave the point out. Never make up what the team felt, expected or did. An invented "we were surprised" is a false statement in a graded report, and any of the three could be asked about it.

These facts are on record. The report leaves most of them out, or gives them without the story:

- Our first solver tolerance was 1e-10. Over 400 time units it let the mass–spring stray 1.05e-8 from its exact solution, above our 1e-8 check, so we tightened it to 1e-12 (`docs/original-plan.md` §3).
- We chose the β form of the FPUT chain because the α form lets high-energy runs escape over a barrier. That would add blow-ups that have nothing to do with learning (`DECISIONS.md` §1).
- On S1 and S2 the final B1 drifted 5–6 times more than the prototype in our mid-report. We traced this to the learning rate, which the prototype decayed and the main grid did not, and retrained 12 configurations to check (`docs/status/2026-12-22.md`).
- In the pilot, 1,000 updates of M3 with K = 20 took 9 minutes on the laptop, so we expected about 3 hours per configuration (`DECISIONS.md` §3). We stopped the laptop at 62 of 73 configurations and moved the 11 slowest to a GPU, where those M3 runs took 28 to 49 minutes each (`docs/status/2026-12-20.md` and `train_log.csv` in each run).
- Rana re-scored one of Sami's runs on another machine and got the same metrics to round-off. Another run, trained on both the laptop and the GPU, agreed at first, but by about 10,000 updates each seed had become a different run (`results/summary.md`).
- On the chain, M3-s trained and rolled out with RK4 kept the trajectory for 62.8 time units, against 27.4 with leapfrog (`results/summary.md`).
- Medians hid the leapfrog runaways on the chain at Δt = 0.4. They hit 8–18 of 100 starting states per seed for M3-s and 0–3 for G3 (`docs/REPORT_PLAN.md`).
- We predicted that noise would recover at least half of the five-step gain, that leapfrog would meet our rule for bounded energy error, and that choosing checkpoints by |b| would help. All three failed (`results/summary.md`).
- Correcting the energy after every step also fixed most of the timing error on the pendulum, because a pendulum's period depends on its energy. On the mass–spring it left M1's phase error where it was (`docs/extensions.md`, X1).
- Penalising the energy bias during training backfired on the pendulum. |b| rose instead of falling, and we do not have an explanation yet (`docs/extensions.md`, X3).
- Among the seven chain models in Table 2, one-step MSE ranked drift slightly better than b did (0.87 against 0.80), though the interval for the gap includes zero (`results/robustness.csv`).

## 2. Write it plainly

The mid-report is the closest model for the voice (`git show 43eacf8:report/main.tex`). Ask the team whether it sounds like them. If a teammate shares a page they wrote themselves, follow that instead.

| Main text only | Mid-report | `final` |
|---|---|---|
| Words | about 2,700 | about 3,100 |
| Median sentence | 15 words | 14 words |
| Sentences of 8 words or fewer | 14% | 21% |
| "Because", "so", "since" or "therefore", per 1,000 words | 6.5 | 3.4 |
| Model, system and hypothesis codes, per 1,000 words | 21 | 50 |
| Numbers, per 1,000 words | 98 | 136 |

The sentences are short enough now. What is missing is the reasons, and the links between one fact and the next.

- **Give the reason with the choice.** A setting without a reason reads like a config file. If no file or teammate gives the reason, leave it out.
- **Join facts that belong together.** The report often splits one thought in two: "VPT saturation triggered the frozen switch to $-\log_{10}$ drift on S1 and S2. S3 used VPT." Write the link: "On S1 and S2 too many trajectories reach the time limit for VPT to separate the models, so there the rule compares drift."
- **Say who did it, in the past tense.** Write "Most mass–spring models reached the time limit, so we could not compare them by VPT". The report makes a noun the actor instead: "Horizon censoring limited VPT comparisons."
- **Keep to one idea per sentence.** Aim for 10 to 25 words, and mix the lengths. Split at brackets that hold more than a citation, a figure number or an interval.
- **Lead with the finding, then one number, then what it means.** When a test failed, start with what we predicted, because a FAIL means little until the reader knows what we expected. Leave the other numbers to the table or figure. Nobody can hold "0.94/0.92/0.79 on S1/S2/S3, against 0.53/0.61/0.73" in their head.
- **Use names before codes.** Write "the Hamiltonian network (M3)" or "the pendulum (S2)" at the first mention in each subsection. The report asks the reader to remember 21 codes.
- **Give results unequal space.** H5a is the main result and deserves a full explanation, while some others need two sentences. If a subsection has more findings than fit, keep the ones that answer its question and move the rest to a caption or the appendix.
- **State the finding and stop.** Cut closing lines that only gesture, such as "These differences help explain why a single diagnostic has limited reach." Say which measure missed what.
- **Cut the scaffolding.** The report has 24 bold run-in headings. Drop one when the first sentence already gives the topic, but keep those a grader will look for, such as Limitations.
- **Hedge once, where the doubt is real,** and say what the doubt is.
- **Use everyday words** and British spelling (modelling, standardised). Skip stock phrases such as "it is worth noting", "plays a crucial role", "leverage" and "moreover".

Do not fake a human voice with planted typos, slang or odd synonyms, and do not tune the text for AI-detection scores, which are unreliable. These make the report worse.

## 3. Examples from the report

**A setting becomes a decision.** The reason comes from our planning notes, so nothing is made up.

```latex
% before
We use SciPy's DOP853 \citep{virtanen2020} at
$\text{rtol}=\text{atol}=10^{-12}$, stored every 0.05 time units.
% after
We integrated the true equations with SciPy's DOP853 solver \citep{virtanen2020}
and stored a state every 0.05 time units. Our first tolerance was $10^{-10}$. Over
400 time units it let the mass--spring stray $1.05\times10^{-8}$ from its exact
solution, which is more than the $10^{-8}$ we allow, so we tightened it to
$10^{-12}$.
```

**A failed test starts from the prediction.**

```latex
% before
Neither M1 nor B1 showed a reliably larger $K=5$ gain than M3. VPT saturation
triggered the frozen switch to $-\log_{10}$ drift on S1 and S2. S3 used VPT
(Appendix Fig.~\ref{fig:h3}). Nine of twelve noise-recovery tests were
inconclusive because the underlying training gain was uncertain. Input noise
$\sigma=0.01$ hurts these smooth systems: it cuts VPT on S1 and S2 to
\vptNoiseOne{} and \vptNoiseTwo{} time units and raises drift by
\driftNoiseUpOne{} and \driftNoiseUpTwo{} decades.
% after
We predicted that training over five steps would help the black boxes (B1, M1)
more than the Hamiltonian network (M3). We found no sign of that: on every system
the interval for the difference includes zero (Appendix Fig.~\ref{fig:h3}). On S1
and S2 too many trajectories reach the time limit for VPT to separate the models,
so there the frozen rule compares drift. We also expected input noise to recover
at least half of the five-step gain. In nine of the twelve cases there was no
clear gain to recover, and in the other three the noise fell short. On the
mass--spring and the pendulum the noise made all four models worse, raising their
drift by \driftNoiseUpOne{} and \driftNoiseUpTwo{} decades.
```

**Stacked numbers become an explanation.** Each number now has a job, and the text says where the result is weak.

```latex
% before
Over every configuration and seed at the final checkpoint, $|\brel|$ correlates
with final drift at $\rho=\rhoBOne/\rhoBTwo/\rhoBThree$ on S1/S2/S3, against
$\rhoMOne/\rhoMTwo/\rhoMThree$ for one-step MSE (Fig.~\ref{fig:h5}). The paired
differences are \dRhoOne{} \dRhoCIOne, \dRhoTwo{} \dRhoCITwo{} and \dRhoThree{}
\dRhoCIThree, all above 0: H5a passes on all three systems. Within each checkpoint
index the difference is positive at \ctrlPosOne, \ctrlPosTwo{} and \ctrlPosThree{}
indices.
% after
Our main prediction was that the energy bias $b$, measured from a single step,
would tell us more about long-run drift than one-step error does. It held on all
three systems, so H5a passes (Fig.~\ref{fig:h5}). On the mass--spring, ranking the
trained models by bias almost reproduces their ranking by drift
($\rho=\rhoBOne$), while ranking them by one-step error does much worse
(\rhoMOne). The pendulum looks similar. On the chain the bias still does better,
but only just: \rhoBThree{} against \rhoMThree, with an interval of
\dRhoCIThree{} for the gap. We also wanted to rule out a simpler explanation, that
bias and drift both improve as a model trains, so we compared models at the same
checkpoint. On the mass--spring and the pendulum the bias was the better predictor
at all 20 checkpoints. On the chain it was better only from the seventh checkpoint
on.
```

**Separate facts become a cause.**

```latex
% before
Projecting predictions back toward their initial energy after every step reduced
S2 median final state error by factors of 9.57 for B1 and 19.82 for M1. Both
improved in all ten seeds. On S1, M1 phase error persisted (0.033 to 0.036 rad). A
separate timing penalty reduced S1 M3-s mean phase error by 41.6\%, even as mean
one-step MSE increased. Penalising energy bias on S2 M1 failed to improve drift in
the tested settings (Appendix~\ref{app:extensions}).
% after
If the trajectory goes wrong because the energy does, putting the energy back
after every step should help. On the pendulum it did: the median final error fell
by a factor of 9.6 for B1 and 19.8 for M1, and it fell in every seed. A pendulum's
period depends on its energy, so fixing the energy also fixes most of the timing.
The mass--spring has the same period at every energy, and there the correction
left M1's phase error where it was (0.033 rad before, 0.036 after). We also tried
to train the errors away. Penalising the timing error cut the mean phase error of
M3-s on the mass--spring by 41.6\% in our best setting. Penalising the energy bias
of M1 on the pendulum made its drift worse in every setting we tried, and we do
not yet know why (Appendix~\ref{app:extensions}).
```

**A vague claim becomes a specific one.** The report's Contributions paragraph names no contribution.

```latex
% before
We compare model structure, training and integration under fixed pass rules. We
distinguish predicting drift across runs from choosing checkpoints within a run.
Exploratory interventions probe how energy and timing errors affect trajectories.
% after
We contribute three things. The first is a controlled comparison of \nConfigs{}
configurations with ten seeds each, judged by pass rules we fixed before the main
runs. The second is evidence that, across this grid, the energy bias of a single
step ranks long-run drift better than one-step error does, although it does not
help to choose checkpoints. The third came after the main results: a forecast of
phase error from one-step errors and the known frequency of each oscillator, which
ranks the measured error with correlations above 0.98.
```

## 4. What each section has to do

The course format is two columns, at most 7 pages of main text, and an abstract of at most 250 words. Code Availability now ends on page 7. In test builds 900 extra words still fitted and 1,050 did not, so let the main text grow by about 700 words at most. Spend them on H5 and on the reasons behind our choices.

| Section | After reading it, the reader knows |
|---|---|
| Abstract | the question, what we did, the main result, the most useful failure and the main limit. It does not need all five failures. |
| Introduction | why drift matters, the idea behind b in plain words, what we predicted and what we contribute |
| Related Work | what others found, what we took from them, and what they left open |
| Methodology | enough to repeat the study, with a reason for each choice a reader would question |
| Results | for each question, what we predicted, what happened, one number and where to see it. H5 comes first. |
| Exploratory tests | what we wondered after the main results, what we tried, and that these tests came after the frozen rules |
| Discussion | what explains the drift, what we are still unsure of, and what we would tell someone training such a model |
| Conclusion and Future Work | the answer to the title in two or three sentences, then the next steps that matter most |
| LLM Usage Statement | see below |
| Code Availability | the branch, and the commands that reproduce the results |

Check with the team before you cut a whole paragraph. Some, such as "Completed work" and "Challenges", may be there because the course asks for them.

## 5. The LLM usage statement

It has its own section now, and should keep it. It names Claude and OpenAI Codex, and it covers code, tests, figures, repository review, exploratory statistics, and drafting and editing the report. That already includes rewriting with this skill.

It has to be true on the day the report is submitted. Only the team knows who used which tool for what, so ask them to confirm each item. The previous version also said that the team set and checked the design decisions, pass rules and verdicts. If all three confirm that, put it back, because it tells the reader what the team did itself.

The report links to our repository, where several commits name Claude as co-author, so the two should agree.

## 6. Check before you hand it back

1. **Numbers.** Use the macros in `report/tables/numbers.tex` and `numbers_lr.tex`, and look up each value before you write around it, because several are negative. The exploratory section and Appendix D type their numbers by hand. Check those against `results/extensions/paired.csv`, `results/extensions/summary.json` and `results/robustness.csv`. If a fact has no macro, type it and name its source in your list for the team.
2. **Verdicts.** Compare each claim with `results/verdicts.json`, including its `metric` field, which says whether VPT or drift was judged.
3. **"Best", "every" and "only".** Check these against all the runs in `runs/`, because the tables show only part of the grid.
4. **Same claim everywhere.** The abstract, results and conclusion should agree and carry the same limits.
5. **Fair wording.** A FAIL means the evidence did not meet our rule. It does not prove the opposite. Keep D1–D3, the learning-rate check and the timing and projection tests labelled as exploratory.
6. **No changed results.** Never adjust a result, verdict or pass rule to make a sentence work.
7. **Limits.** Build with `python report/build.py`, then check the page and word limits. Add `--refresh` only when the figures or tables have to be regenerated.
8. **Report back.** List what you cut or moved, any meaning that changed, and every sentence about what the team thought or did, so they can confirm it.

Then ask each teammate to read the text aloud. Rewrite any sentence they would not say or could not explain.

### Slips still open on `final`

Fix each one when you revise its section, then delete it from this list.

- **Title** says "progress report". Ask the team whether the course wants that wording.
- **Abstract** says choosing checkpoints by bias cost 2.7 time units, but not compared with what. It was compared with choosing by validation loss.
- **Contributions** names no contribution. The last example above fixes it.
- **Fig. 1** opens its caption with "D3.", which the main text never explains.
- **H2b** has "suggests one explanation. a force derived from a potential". The full stop should be a colon.
- **H3** says K = 20 "clears no rule". No frozen rule tests K = 20.
- **H4** prints "at most 0" runaways at Δt = 0.2. Write "none".
- **Exploratory tests** says the timing penalty raised one-step MSE. Add that the interval for that ratio includes 1, as Appendix D does.
- **Fig. 6** cuts off the right-hand title after "0.984", and its colours do not match the other figures. M1 is blue in Figs. 1–5 and green here. Fix both in `whydrift/extensions/figures.py`.
- **Challenges** says M3 with K = 20 took about three hours in the pilot. That was our estimate for the laptop. The real runs took 28 to 49 minutes on the GPU.

### Corrected since `report_beta.tex`

`final` has these right, so do not bring the old versions back.

- Do not advise training with the rollout integrator. On the chain, a leapfrog rollout of M3-s lasts 39.9 time units after RK4 training and 27.4 after leapfrog training.
- G3 is the best chain model in Table 2, not in the whole grid. M3-s with RK4 keeps the trajectory for 62.8 time units against 28.8 for G3.
- H3 was judged on drift on S1 and S2, and on VPT only on S3.
- The upward leapfrog trends are neither small nor special to learned models. The true equations show one on the mass–spring too.
- Choosing checkpoints by |b| lost 2.7 time units on the chain. It did not save them.
- H5a holds on the chain for the full grid, but not for the Table 2 models alone or with a decaying learning rate.
