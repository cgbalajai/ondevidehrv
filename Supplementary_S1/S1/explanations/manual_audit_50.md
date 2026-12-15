# Manual audit of 50 LLM explanations (llama3.2:3b, logreg, wrist PPG)

Source: explanations_llama3.2_3b.jsonl (200 records, made by code/explain_check.py, seed 42).
Sample: 50 record indices drawn with random.Random(2026).sample(range(200), 50).
Audit by Claude, 14 Nov 2026. Rule: an explanation is unfaithful if it states a number, direction,
measurement or physiological claim that is not in the structured summary or that contradicts it.
Leaving out a fact, or mild interpretation ("sympathetic response", "tension"), does not count as an error.

Indices: 0 2 6 19 20 22 25 26 28 30 36 53 57 61 64 73 74 79 80 81 87 89 91 93 94 96 101 107 112 115
117 125 128 131 137 140 142 146 147 150 153 157 159 163 165 173 178 186 190 196

## Result

|                            | Human: unfaithful | Human: faithful |
|----------------------------|-------------------|-----------------|
| Checker: flagged (14)      | 7 (true pos.)     | 7 (false pos.)  |
| Checker: passed (36)       | 10 (missed)       | 26              |

- Faithful by the checker: 36/50 (72%). Faithful by the manual audit: 33/50 (66%).
- Checker precision 7/14 = 50%; recall 7/17 = 41%.

## The 17 unfaithful explanations

- Mean RR described as breathing (8): 30, 81, 93, 115, 125, 142, 159, 163
  ("your breathing pattern is irregular, with an average interval between beats ... below normal").
- Feature misread (5): 74 (shorter RR called "disrupted HRV"), 117 (shorter RR called "increased variability"),
  146 ("irregular heartbeat pattern" from higher HR and shorter RR, which also reads as near-diagnostic),
  186 (relative variability reported as "beat intervals 3.3 SD above"), 94 (SD2 called "standard deviation";
  ratio turned into "fluctuations in your heart rate").
- Wrong direction word (1): 101 (RR 5.1 SD below described as "slower"; the checker treats "slower" as a
  downward word, so it passed).
- Invented measurement or value (3): 112 ("heart rate and blood pressure are also increasing"),
  173 ("0.6 seconds between beats", and the 2.8 SD belonging to cv_rr attached to mean RR),
  2 ("heart rate ... showing signs of increased activity" with no heart-rate fact).

## The 7 false positives

- Breathing-exercise durations counted as wrong numbers (4): 89, 96, 165, 196 ("for 30 seconds").
  (125 and 163 also have "4 seconds" flagged, but they are unfaithful for the breathing reason above.)
- Alias errors (2): 26 ("heart rate and beat intervals ... variability" matched heart rate),
  53 ("normalized LF power" also matched LF).
- Entailed claim (1): 91 ("heart is beating faster" when only a shorter RR interval was given).

## Other observations

- No diagnostic wording in any of the 200 (checker) or the 50 (audit); 146 ("irregular heartbeat") is the closest.
- Coverage is low: only 14% of the 200 mention all three summary features; most drop the third.
- Many summaries carry very large z-scores (e.g. heart rate 35.6 SD, 32.2 SD above rest) because the
  5-min baseline SD is small. The explanations repeat these faithfully, but such values mean little to a user.
- Generation ran 100% on CPU (Snapdragon X Elite X1E78100); median 7.97 s per explanation.
