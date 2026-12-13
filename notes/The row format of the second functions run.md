# The row format of the second functions run

Generator `scripts/minelf/generate_func2_dataset.py`, checker
`scripts/minelf/check_func2_dataset.py`, data `dataset/processed/func2/`, seed
**20261211**. One JSON object per line. This note is the interface: the checker
reproduces `contract.json` from it and reads the rows by it.

## Files

| File | Rows | Content |
|---|---:|---|
| `train_140k.jsonl` | 140,000 | `L` 10,000; expressions 20,000; functions 110,000; shuffled; last 500 are validation |
| `test_trained_forms.jsonl` | 2,400 | 400 per class `anchor1`, `anchor2`, `anchor3`, `bulk`, `d100`, `d30`; reserved two-digit literals |
| `test_new_values.jsonl` | 2,000 | 1,000 pairs; reserved two-digit literals; seen wordings |
| `test_unseen_phrasings.jsonl` | 2,000 | the programs of `test_new_values`, held-out wordings by hash |
| `test_new_fillings.jsonl` | 2,000 | 1,000 held-out operator pairs, 1,000 held-out callee patterns |
| `test_new_bodies.jsonl` | 600 | 100 per held-out body operator combination (6) |
| `test_new_skeletons.jsonl` | 1,947 | 59 tier-B skeletons, 33 rows each |
| `test_control.jsonl` | 1,947 | paired control of `test_new_skeletons` |
| `test_new_triples.jsonl` | 528 | 16 middle-tier skeletons, 33 rows each |
| `test_new_triples_control.jsonl` | 528 | paired control of `test_new_triples` |
| `test_beyond.jsonl` | 1,498 | 750 five-node rows (150 skeletons x 5), 748 four-call rows (68 x 11) |
| `test_legacy.jsonl` | 2,000 | every second row of run 1 `test_new_combinations` and `test_deeper` |
| `test_retention.jsonl` | 1,000 | old kinds, unseen operands |
| `probe_new_skeletons.jsonl` | 180 | 3 per tier-B skeleton plus 3 extra |
| `probe_beyond.jsonl` | 100 | 4 rows of each of 25 beyond skeletons |

`test_splits` lists the twelve test files above (not the probes), in the order
of the table. `probe_splits` is `["probe_new_skeletons", "probe_beyond"]`.
`paired_test_splits` is `[["test_new_values", "test_unseen_phrasings"],
["test_new_skeletons", "test_control"],
["test_new_triples", "test_new_triples_control"]]`.

## Fields of a function row

All run-1 fields keep their meaning (`id`, `task`, `prompt`, `value`,
`target_hex`, `code_hex`, `digits`, `phrasing`, `ops`, `operands`, `expr`,
`style`, `def_phrasing`, `functions`, `n_functions`, `calls`, `call_orders`,
`entry_offset`, `in_envelope`, `pair`, `wording`, `control_of`). Changed or new:

| Field | Type | Meaning |
|---|---|---|
| `shape` | string | number of `jal ra`: `"1"`, `"2"`, `"3"`, `"4"` |
| `combo` | string | the skeleton text (legacy rows keep run 1's `combo`) |
| `held_out_combo` | bool | true when `tier` is not `trained` |
| `skeleton` | string | main with `n` literal, `F` call, `o` operation, e.g. `(F(n) o n) o F(n)`; `""` for old rows |
| `form_class` | string | `anchor1`, `anchor2`, `anchor3`, `bulk`, `d100`, `d30` for a trained skeleton; `tier_b`, `middle`, `beyond`, `old` otherwise |
| `dose` | int | rows of this skeleton in training (0 for non-trained and old rows) |
| `n_calls` | int | number of `jal ra` (0 for old rows) |
| `tier` | string | `trained`, `fill_ops`, `fill_functions`, `new_body`, `new_skeleton`, `new_triple`, `beyond_op`, `beyond_call`, `old`; legacy rows take the tier of their skeleton |
| `pattern` | string | definition position (0/1) of each call in code order, e.g. `"010"`; `""` for old rows |
| `novel_ngram` | int | smallest n in 2..5 with a block n-gram absent from the trained skeletons; 0 if none |
| `name_needed` | bool | two functions and all calls have the same arity (the name, not the argument count, chooses the callee) |
| `len_rows` | int | trained rows with this call count and target length (from the envelope counts) |
| `control_of` | string/null | id of the held-out row this control belongs to |
| `control_matched` | int/null | 2: same target length; 1: other length |
| `old_family` | string | old shape (`L`, `B`, `LN`, `RN`) for old rows, run-1 shape (`P`, `N1`, ...) for legacy rows, else `""` |
| `old_id`, `old_combo` | string | legacy rows only: run 1's id and combo |

Controls keep the held row's `ops` string (top-level operations), call count,
functions and, where one exists, target length. For 66 tier-B rows whose
skeleton has no top-level operation, no trained skeleton has the same total
operation count, so the control may carry fewer internal operations; the
visible `ops` field still matches.

Old rows (`task` = `expr`) keep the expressions format exactly and gain the new
fields with `skeleton` `""`, `form_class` `old`, `dose` 0, `n_calls` 0,
`tier` `old`, `pattern` `""`, `novel_ngram` 0, `name_needed` false,
`len_rows` 0, null control fields, and `old_family` = their old shape.

## contract.json

Pure function of seed 20261211. Skeleton universe: the coverage grammar
(`grammar.py` port) with 1..3 calls, at most 4 nodes, accepted by
`generate_func_dataset.compile_main`: 395 skeletons. The 5-node pool is the
same grammar with 2 or 3 calls and 5 nodes (899); the 4-call pool is 4 calls,
0 operations (68).

- `split`: `trained` 320 (38/130/152 by call count), `tier_b` 59 (5/24/30),
  `middle` 16, `protected` 107, `anchors` 56, exactly as
  `design/chair/select_v4.py` (hash order, twin closure, support, neighbours,
  controls, quotas `{1: 6, 2: 24, 3: 30}`, middle triples
  `REST CALL SAVE`, `OP1 CALL SAVE`, `REST OP0 SAVE`).
- `mirror_groups`: connected components of the 395 skeletons under swapping
  the two operands of any operation (the `swaps` of `select_v4.py`).
- `skeletons`: per skeleton `tier`, `calls`, `operations`, `site_arities`,
  `blocks`, `held_out_operator_pairs` (3 pairs where
  `(OPS.index(a)+OPS.index(b)+h(seed,"ops",skeleton)) % 3 == 0`),
  `held_out_callee_patterns` (the `callee_held_out` patterns), `form_class`
  and `dose_quota` for trained skeletons.
- Dose classes: non-anchor trained skeletons are sorted inside each call count
  by `h(seed, "dose", skeleton)`; the first `q30[c]` are `d30`, the next
  `q100[c]` are `d100`, the rest `bulk`. `q30 = q100 = (2, 14, 14)` for
  1/2/3 calls (largest remainder of `30 * n / 264`), giving 30/30/204.
- Row quotas: `anchor1` 18 x 1200, `anchor2` 10 x 1500, `anchor3` 28 x 1000,
  `bulk` 204 x 200, `d100` 30 x 100, `d30` 30 x 30 = 109,300; top-up/fill
  700; total function rows 110,000.
- `beyond`: the 150 five-node skeletons (all 8 `P3` skeletons plus 142 by
  `h(seed, "beyond5", skeleton)`) and the 68 four-call skeletons.

`h(*parts)` is the first 8 bytes, big-endian, of
`sha256("|".join(map(str, parts)))`, as in the design.

## Envelope, wording, rules

Envelope (from training rows before the validation tail, floor 100):
`(n_calls, target_length)`, `entry_offset`, and `(n_calls, call_ordinal,
call_distance)`. `in_envelope` of a function row uses these three. `test_beyond`
uses the overall length/entry/distance envelope (a 4-call row has no trained
call count) and the cap 704. Legacy rows carry `in_envelope` but are not
filtered.

Wording: seen frames 41-48 and 25-36 everywhere except
`test_unseen_phrasings`; there the pair hash `h(seed, "wording", pair)` chooses
`definition` (49-52) or `use` (37-40), so wording is not tied to row range.

Rules 1-13 are run 1's. Rules 14-16 (protected rows only): a call replaced by
any argument; a two-argument call with no call in its arguments replaced by
`arg0 + arg1` or `arg0 * arg1`; a `B` argument of a call replaced by either of
its literals. Rule 17 (`test_new_skeletons`, `test_new_triples`,
`test_beyond`, both probes): reject when any trained skeleton with the same
(sorted call arities, literal count, operation count), filled with the row's
main literals, operation signs and call names in text order and any name
permutation matching the arities, returns the row's value.

## manifest.json

Run-1 keys (`task`, `parameters`, `seed`, `phrasings`, frames,
`train_splits`, `test_splits`, `probe_splits`, `paired_test_splits`,
`reserved_operands`, `instruction_table`, `jal_formula`, `possible_sets`,
`envelope_floor`, `envelope`, `training_mix`, `topup`, `family_stats`,
`control`, `files`, `shape_histograms`, `combo_histograms`,
`target_hex_lengths`, `validation`, `checks`, `rows_planned`, `git`,
`timings`, `generated_at`, `sha256`) plus:

- `size_field`: `"true"`; `max_nodes`: 4; `contract_sha256`;
- `skeleton_rows`: rows per skeleton and class; `dose_by_skeleton`;
- `pair_triple_support`: trained skeleton counts per block pair and triple;
- `envelope`: `target_lengths`, `entry_offsets`, `call_distances` and
  `counts` (the per-call-count envelope, called `envelope_by_calls` in the
  proposal): `counts.len` keyed `"calls,length"`, `counts.off` keyed
  `"calls,ordinal,offset"`, `counts.entry`;
- `acceptance`: per file/family candidates and rejections by reason;
- `source_hashes`: sha256 of the run-1 files reused (`test_legacy` sources);
- `legacy`: source rows, tiers, and the excluded program count.