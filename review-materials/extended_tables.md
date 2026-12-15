# Extended tables

## Table 1 – Corpus construction (sequential filters)

| Step | Removed | Remaining |
|---|---|---|
| Raw Webis-CMV-20 threads | — | 65,169 |
| Deleted/removed original post | 20,762 | 44,407 |
| Fewer than two comments | 443 | 43,964 |
| Non-economics (zero-shot DeBERTa, threshold 0.5) | 32,822 | 11,142 |
| Comments in economics threads | — | 780,129 |
| Bots and AutoModerator | 11,621 | 768,508 |
| Self-awards | 0 | 768,508 |
| Award gestures | 6,918 | 761,590 |
| Deleted or removed | 46,207 | 715,383 |
| Fewer than 20 tokens | 116,595 | 598,788 |
| More than 80% quoted lines | 516 | 598,272 |
| Primary matched sample | — | 23,096 |

Delta-awarded comments: 6,196 before filtering, 6,015 after, 5,849 in the matched sample.

## Table 2 – Realised controls per stratum

| Target ratio | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---|---|---|---|---|
| 1:3 | 77 | 146 | 5,626 | — | — |
| 1:5 | 77 | 146 | 136 | 186 | 5,304 |

## Table 3 – Descriptive statistics of the nine controls before ln(x+1) (n = 23,096)

| Control | Mean | SD | Median | Min | Max |
|---|---|---|---|---|---|
| Noun-to-verb ratio | 1.640 | 0.871 | 1.500 | 0.000 | 24.000 |
| Type–token ratio | 0.696 | 0.132 | 0.696 | 0.259 | 1.000 |
| Flesch–Kincaid grade | 9.693 | 3.357 | 9.351 | −0.006 | 111.591 |
| Hedge density | 0.024 | 0.020 | 0.021 | 0.000 | 0.205 |
| Mean sentence length | 19.372 | 7.715 | 18.148 | 3.500 | 288.000 |
| Mean word length | 4.429 | 0.374 | 4.417 | 2.655 | 8.188 |
| Punctuation density | 0.027 | 0.009 | 0.026 | 0.000 | 0.173 |
| Paragraph count | 3.390 | 3.335 | 2.000 | 1.000 | 65.000 |
| Number of URLs | 0.197 | 0.789 | 0.000 | 0.000 | 31.000 |

10.9% of comments contain at least one URL.

## Table 4 – Initial variance inflation factors

| Variable | VIF | Decision |
|---|---|---|
| Word-token count | 1564.86 | Drop |
| Token count | 1527.62 | Drop |
| Sentence count | 62.41 | Drop |
| Mean sentence length | 12.33 | Retain (below 10 after dropping counts) |
| Type–token ratio | 6.09 | Retain |
| Flesch–Kincaid grade | 5.53 | Retain |
| Punctuation density | 3.29 | Retain |
| Mean word length | 2.94 | Retain |
| Paragraph count | 2.79 | Retain |
| Social abstraction index | 1.33 | Retain |
| Hypothetical abstraction index | 1.27 | Retain |
| Noun-to-verb ratio | 1.19 | Retain |
| Number of URLs | 1.11 | Retain |
| Hedge density | 1.09 | Retain |
