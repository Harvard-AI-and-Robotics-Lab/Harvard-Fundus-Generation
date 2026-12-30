# Example synthetic photographs

50 synthetic colour fundus photographs produced by HFG, with the prompt and the finding statuses given to the generator. **Every image is synthetic; no photograph of a patient is included.** The full set of 300,000 synthetic photographs is not released.

| File | Content |
|---|---|
| `images/example_01.jpg` ... `example_50.jpg` | 256 x 256 px JPEG |
| `examples.csv` | `id`, `file`, `prompt`, `camera`, and one column per finding (`unknown`, `absent`, `present`) |

Selection rules and their consequences are described in the main `README.md` and in `release/build_examples.py`. File names and order are new and do not refer to a source record.
