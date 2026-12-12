# Error categories for manual analysis

Use these values in the `error_category` column of `results/annotation_sheet.csv`.
Pick the one category that best explains why the wrong prediction happened. Use `notes` for
anything else, such as a second category or a short quote from the sentence.

| Category | Use when |
|---|---|
| `negation` | The sentence negates or denies the interaction ("did not alter", "no interaction was observed"). |
| `long_distance` | The two drugs are far apart, or in different clauses, so the link between them is hard to see. |
| `multiple_drugs` | The sentence lists many drugs, and the model attaches the interaction to the wrong pair. |
| `implicit` | The interaction is implied but not stated, for example through a shared enzyme or a class name. |
| `label_confusion` | The model finds an interaction but picks the wrong type (for example `effect` instead of `mechanism`). |
| `hedging` | The sentence is uncertain or conditional ("may increase", "should be considered"). |
| `coordination` | The drugs are joined by "and" / "or", or are in a list, and the interaction holds for only some of them. |
| `annotation_doubt` | The gold label looks wrong or debatable. Explain why in `notes`. |
| `other` | None of the above. Describe the error in `notes`. |

The `int` class (an interaction stated with no further detail) is the rarest. Every gold `int` error is in the sheet, so note which type each `int` pair was confused with.
