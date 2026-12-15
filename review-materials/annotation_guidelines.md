# Annotator guidelines

These guidelines were given to all annotators. In Round 1 calibration, agreement was lowest on the Temporal dimension and moderate on Social. The systematic confusion that rules could fix was concentrated on the Temporal and Hypothetical dimensions. For Round 2, the operational boundaries for those two dimensions were tightened, both in these guidelines and in the GPT-5-nano annotation-assist prompt (see `annotation_prompts.md`). The text below reproduces the guidelines as they were presented to annotators.

## Project objective

We are analysing how users on ChangeMyView (CMV) use different levels of mental abstraction to persuade others. Instead of labelling whole posts, we use *salient sentence annotation*. This allows us to map the "flow" of an argument between abstract principles and concrete evidence.

## The two-step annotation process

Annotators (and the language-model assistant) follow this logic for every sentence in a post.

**Step 1: Salience filter.** Identify whether the sentence is a salient sentence. A sentence is salient if it contains:

- **The claim:** the main point or opinion being argued.
- **The evidence:** facts, statistics, or personal anecdotes used to support a claim.
- **The reasoning:** the logical "because" connecting a claim to evidence.

If a sentence is classified by the annotator as non-salient, give it the label `n/a` (so that the model later learns to identify salient sentences within their context window).

**Step 2: Multi-dimensional vector classification.** If a sentence is salient, do not pick a single category. Instead, evaluate the sentence against all four dimensions of psychological distance simultaneously to create a distance vector [Temporal, Spatial, Social, Hypothetical].

## Dimension and distance matrix (operational boundaries)

For every salient sentence, assign a value for each dimension:

- **Value 0 (Near):** concrete, low-level cues present.
- **Value 1 (Far):** abstract, high-level cues present.
- **Value −1 (N/A):** no cues or information for this specific dimension.

| Dimension | 0: Near (low-level / concrete) | 1: Far (high-level / abstract) |
|---|---|---|
| Temporal (When) | Current cycle: events within 1 month (e.g., "today", "last night"). | Generation / era: events >1 month or indefinite (e.g., "in the 90s", "always"). |
| Spatial (Where) | Travelable: local city, state, or buildings (e.g., "my house", "this office"). | Map: national, global, or universal scale (e.g., "overseas", "the EU", "global"). |
| Social (Who) | Individual: specific, identifiable singular people (e.g., "I", "the OP", "Elon Musk"). | Categorical: groups, demographics, or institutions (e.g., "the police", "society", "the government"). |
| Hypothetical | Facticity: objective reality, physical laws, history (e.g., "it is a fact", "data shows"). | Thought experiment: possibilities or "what-ifs" (e.g., "suppose", "imagine", "ideally"). |

For Hypothetical, we annotate with −1 when a comment mentions a direct personal experience or observation (e.g., "I saw X", "I did Y", "I personally experienced Z"). These are not hypothetical.

## The "split" rules (resolving borderline cases)

To ensure high inter-annotator agreement, two tests are applied.

- **The "nouns vs. adjectives" test.** Near distance relies on proper nouns (names, specific dates). Far distance relies on adjectives and adverbs (mostly, global, idealistic).
- **The "why vs. how" test.** Near distance focuses on mechanics (*how* it happened). Far distance focuses on purpose (*why* it matters).

## Handling non-dimensional arguments

Each dimension is coded independently as {−1, 0, 1}; there is no combined "mixed" value. A sentence that carries cues at different levels on different dimensions simply receives the corresponding value on each (for example, a near social reference inside a far hypothetical clause is coded social = 0, hypothetical = 1). The N/A value (−1) is used per dimension for any dimension on which a salient sentence carries no distance cue. For instance, a pure logical connector ("therefore, the logic follows that…") is N/A on all four.

## Salient sentence examples (vectorised)

"—" denotes N/A on that dimension. Examples are drawn from the annotated set.

| Sentence | T | S | Soc | H |
|---|---|---|---|---|
| "When we exist 24/7 with these machines and internet, we lose regular humanity." | Near | — | Far | Near |
| "Lightning will strike me if I stay out in the rain." | — | Near | — | Far |
| "Will AI govern the world?" | — | Far | Far | Far |
| "It also might integrate with us very subtly over time, for example most people have mobile phones, wearables are coming out […]" | Far | — | Far | Far |
| "I'm not worried about robots attacking humans, just like Vancouver Island Marmots don't generally need to be worried about humans […]" | — | Near | Far | Near |

## Workflow in Label Studio

1. **Contextual reading.** Read the entire post first to understand the overarching argument.
2. **Salience filtering.** Identify sentences that function as a claim, evidence, or reasoning. For any sentence that is meta-talk or context, assign the label `n/a`.
3. **Vector verification.** For salient sentences, review the language-model-generated vector [T, S, Soc, H].
4. **Boundary audit.** Check the specific values against the operational boundaries (e.g., verify the 1-month rule for any T:0 or T:1 values).
5. **Finalise.** Confirm the final vector. If a dimension has no relevant cues, ensure it is set to −1.
